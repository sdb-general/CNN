#include "AlexNet.h"
#include "ImageNetLoader.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

/*
  Trains AlexNet on ImageNet: SGD with momentum 0.9 and weight decay 5e-4, learning rate
  `lr` divided by 10 every `lr-step` epochs, softmax cross-entropy. After every epoch it runs
  the validation set and writes a checkpoint.

  Data: run scripts/preprocess_imagenet.py first.

      ./examples/train_imagenet --data data/imagenet --epochs 90
      ./examples/train_imagenet --resume checkpoints/alexnet_epoch_10.bin --start-epoch 10

  While the GPU runs a step, a background task builds the next batch into the other of two
  pinned host buffers, so data loading is hidden behind compute.
*/

struct Args {
  std::string data      = "data/imagenet";
  std::string ckpt_dir  = "checkpoints";
  std::string resume;                 // checkpoint to load instead of Initialise()
  unsigned    batch     = 128;
  int         epochs    = 90;
  int         start_epoch = 0;        // with --resume: the epoch the checkpoint finished
  float       lr        = 0.01f;
  int         lr_step   = 30;         // epochs between /10
  int         log_every = 100;        // steps
  unsigned    threads   = 12;         // loader threads
  uint64_t    seed      = 0;
};

Args Parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; i++) {
    const std::string key = argv[i];
    if (i + 1 >= argc) { std::cerr << "missing value for " << key << "\n"; std::exit(1); }
    const std::string v = argv[++i];
    if      (key == "--data")        a.data        = v;
    else if (key == "--ckpt-dir")    a.ckpt_dir    = v;
    else if (key == "--resume")      a.resume      = v;
    else if (key == "--batch")       a.batch       = std::stoul(v);
    else if (key == "--epochs")      a.epochs      = std::stoi(v);
    else if (key == "--start-epoch") a.start_epoch = std::stoi(v);
    else if (key == "--lr")          a.lr          = std::stof(v);
    else if (key == "--lr-step")     a.lr_step     = std::stoi(v);
    else if (key == "--log-every")   a.log_every   = std::stoi(v);
    else if (key == "--threads")     a.threads     = std::stoul(v);
    else if (key == "--seed")        a.seed        = std::stoull(v);
    else { std::cerr << "unknown option " << key << "\n"; std::exit(1); }
  }
  return a;
}

float LearningRate(const Args& a, int epoch) {
  return a.lr * std::pow(0.1f, (float)(epoch / a.lr_step));
}

double Seconds() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// One host batch: pinned, so the upload in SetInput runs at full PCIe speed
struct HostBatch {
  float*           images = nullptr;
  std::vector<int> labels;

  HostBatch(size_t floats, unsigned batch) : labels(batch) {
    cudaMallocHost(&images, floats * sizeof(float));
  }
  ~HostBatch() { cudaFreeHost(images); }
  HostBatch(const HostBatch&) = delete;
  HostBatch& operator=(const HostBatch&) = delete;
};

// mean loss and top-1 accuracy over the whole validation set (minus the partial last batch)
void Validate(AlexNet& net, ImageNetLoader& val, HostBatch& buf, double& loss, double& top1) {
  double   loss_sum = 0.0;
  long     correct  = 0, seen = 0, batches = 0;
  while (val.NextBatch(buf.images, buf.labels.data())) {
    net.SetInput(buf.images);
    net.Forward();
    loss_sum += net.Loss(buf.labels.data());
    correct  += net.Correct(buf.labels.data());
    seen     += buf.labels.size();
    batches++;
  }
  loss = loss_sum / batches;
  top1 = (double)correct / seen;
}

int main(int argc, char** argv) {
  const Args a = Parse(argc, argv);
  std::filesystem::create_directories(a.ckpt_dir);

  ImageNetLoader train(a.data, "train", a.batch, true,  a.threads, a.seed);
  ImageNetLoader val  (a.data, "val",   a.batch, false, a.threads);
  std::cout << "train: " << train.NumImages() << " images, " << train.BatchesPerEpoch() << " steps/epoch\n"
            << "val:   " << val.NumImages()   << " images\n";

  AlexNet net(a.batch);
  if (a.resume.empty()) net.Initialise(a.seed);
  else {
    net.Load(a.resume);
    std::cout << "resumed from " << a.resume << " at epoch " << a.start_epoch << "\n";
  }

  // the loader fills one while the GPU trains on the other
  HostBatch bufs[2] = { HostBatch(train.BatchFloats(), a.batch), HostBatch(train.BatchFloats(), a.batch) };

  for (int epoch = a.start_epoch; epoch < a.epochs; epoch++) {
    const float lr = LearningRate(a, epoch);
    std::cout << "---- epoch " << epoch + 1 << "/" << a.epochs << ", lr " << lr << " ----\n";

    int  cur  = 0;
    bool have = train.NextBatch(bufs[cur].images, bufs[cur].labels.data());

    long   step = 0;
    double window_loss = 0.0, window_start = Seconds();
    long   window_correct = 0, window_steps = 0;

    while (have) {
      HostBatch& b = bufs[cur];
      HostBatch& n = bufs[1 - cur];

      // build the next batch in the background. It only touches the other buffer, and
      // SetInput below has finished copying this one before Forward starts
      auto next = std::async(std::launch::async,
                             [&] { return train.NextBatch(n.images, n.labels.data()); });

      net.ZeroGrad();
      net.SetInput(b.images);
      net.Forward();
      const float loss = net.Loss(b.labels.data());
      if (!std::isfinite(loss)) {
        std::cerr << "loss is " << loss << " at epoch " << epoch + 1 << " step " << step
                  << ": stopping (try a lower --lr)\n";
        next.wait();
        return 1;
      }
      window_correct += net.Correct(b.labels.data());   // reads _y8, which Backward leaves alone
      net.Backward();
      net.Step(lr);

      window_loss += loss;
      window_steps++;
      step++;

      if (step % a.log_every == 0) {
        const double now = Seconds();
        std::cout << "  step " << std::setw(6) << step << "/" << train.BatchesPerEpoch()
                  << "  loss " << std::fixed << std::setprecision(4) << window_loss / window_steps
                  << "  top1 " << std::setprecision(3) << (double)window_correct / (window_steps * a.batch)
                  << "  " << std::setprecision(0) << window_steps * a.batch / (now - window_start) << " img/s\n"
                  << std::defaultfloat;
        window_loss = 0.0; window_correct = 0; window_steps = 0; window_start = now;
      }

      have = next.get();
      cur  = 1 - cur;
    }

    double val_loss = 0.0, val_top1 = 0.0;
    Validate(net, val, bufs[0], val_loss, val_top1);
    std::cout << "  val loss " << val_loss << "  val top1 " << val_top1 << "\n";

    const std::string path = a.ckpt_dir + "/alexnet_epoch_" + std::to_string(epoch + 1) + ".bin";
    net.Save(path);
    std::cout << "  saved " << path << "\n";
  }
  return 0;
}
