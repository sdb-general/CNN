#include "AlexNet.h"
#include "ImageNetLoader.h"

#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include <signal.h>   // sigaction
#include <unistd.h>   // write

/*
  Trains AlexNet on ImageNet: SGD with momentum 0.9 and weight decay 5e-4, learning rate
  `lr` divided by 10 every `lr-step` epochs, softmax cross-entropy. After every epoch it runs
  the validation set and overwrites checkpoints/alexnet_latest.bin.

  Data: run scripts/preprocess_imagenet.py first.

      ./examples/train_imagenet --data data/imagenet --epochs 90
      ./examples/train_imagenet --resume checkpoints/alexnet_latest.bin --start-epoch 10

  While the GPU runs a step, a background task builds the next batch into the other of two
  pinned host buffers, so data loading is hidden behind compute.

  Ctrl+C (or SIGTERM) finishes the current step, saves checkpoints/alexnet_interrupted.bin and
  prints the command to resume. A second Ctrl+C kills the process immediately.
*/

// set by the signal handler, polled once per step. sig_atomic_t is the only type a handler
// may portably write
static volatile std::sig_atomic_t g_stop = 0;

static void OnSignal(int) {
  g_stop = 1;
  // iostream isn't async-signal-safe; write() is
  const char msg[] = "\nstopping after this step (Ctrl+C again to kill)\n";
  (void)!write(STDERR_FILENO, msg, sizeof(msg) - 1);
}

static void InstallSignalHandlers() {
  struct sigaction sa{};
  sa.sa_handler = OnSignal;
  sigemptyset(&sa.sa_mask);
  // SA_RESETHAND: the handler fires once, then the default action is back, so a second
  // Ctrl+C kills. SA_RESTART: syscalls interrupted by the signal resume instead of failing
  sa.sa_flags = SA_RESTART | SA_RESETHAND;
  sigaction(SIGINT,  &sa, nullptr);
  sigaction(SIGTERM, &sa, nullptr);
}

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

// Defaults come from a default-constructed Args, so the help text can't drift from the code
void PrintUsage(std::ostream& os, const char* prog) {
  const Args d;
  os << "Usage: " << prog << " [options]\n"
     << "\n"
     << "Trains AlexNet on ImageNet: SGD with momentum 0.9 and weight decay 5e-4, softmax\n"
     << "cross-entropy. After every epoch it runs validation and saves <ckpt-dir>/alexnet_latest.bin.\n"
     << "Ctrl+C finishes the current step, saves <ckpt-dir>/alexnet_interrupted.bin and prints the\n"
     << "command to resume; a second Ctrl+C kills immediately.\n"
     << "\n"
     << "Data:\n"
     << "  --data DIR         output of scripts/preprocess_imagenet.py [" << d.data << "]\n"
     << "  --threads N        data loader threads [" << d.threads << "]\n"
     << "\n"
     << "Training:\n"
     << "  --epochs N         train until N epochs are complete, counting any finished\n"
     << "                     before a --resume [" << d.epochs << "]\n"
     << "  --batch N          images per step [" << d.batch << "]\n"
     << "  --lr X             initial learning rate [" << d.lr << "]\n"
     << "  --lr-step N        divide the learning rate by 10 every N epochs [" << d.lr_step << "]\n"
     << "  --seed N           weight init, shuffle order and crop/flip augmentation [" << d.seed << "]\n"
     << "\n"
     << "Checkpoints:\n"
     << "  --ckpt-dir DIR     where checkpoints are written [" << d.ckpt_dir << "]\n"
     << "  --resume FILE      start from FILE's weights and momentum instead of a fresh init\n"
     << "  --start-epoch N    with --resume: the number of epochs FILE has completed. Sets the\n"
     << "                     learning rate schedule and epoch numbering; the checkpoint does\n"
     << "                     not store it [" << d.start_epoch << "]\n"
     << "\n"
     << "Other:\n"
     << "  --log-every N      steps between progress lines [" << d.log_every << "]\n"
     << "  -h, --help         show this message\n"
     << "\n"
     << "Examples:\n"
     << "  fresh run:\n"
     << "    " << prog << " --data data/imagenet --epochs 90\n"
     << "  resume after epoch E finished (each epoch's 'saved' line prints the E to use):\n"
     << "    " << prog << " --resume checkpoints/alexnet_latest.bin --start-epoch E\n"
     << "  resume after Ctrl+C: run the command it printed. The interrupted epoch restarts from\n"
     << "  its first step.\n"
     << "\n"
     << "When resuming, pass the same --lr, --lr-step, --epochs and --batch as the original run.\n";
}

Args Parse(int argc, char** argv) {
  // no arguments: show the options instead of silently starting a 90-epoch run on the defaults
  if (argc == 1) { PrintUsage(std::cerr, argv[0]); std::exit(1); }

  Args a;
  for (int i = 1; i < argc; i++) {
    const std::string key = argv[i];
    if (key == "-h" || key == "--help") { PrintUsage(std::cout, argv[0]); std::exit(0); }
    if (i + 1 >= argc) { std::cerr << "missing value for " << key << " (see --help)\n"; std::exit(1); }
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
    else { std::cerr << "unknown option " << key << " (see --help)\n"; std::exit(1); }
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

// write to path.tmp, then rename over path: rename is atomic, so a kill mid-save leaves the
// previous checkpoint intact
void SaveAtomic(AlexNet& net, const std::string& path) {
  const std::string tmp = path + ".tmp";
  net.Save(tmp);
  std::filesystem::rename(tmp, path);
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

// mean loss and top-1 accuracy over the whole validation set (minus the partial last batch).
// Returns false, with loss and top1 untouched, if a stop was requested part way through
bool Validate(AlexNet& net, ImageNetLoader& val, HostBatch& buf, double& loss, double& top1) {
  double   loss_sum = 0.0;
  long     correct  = 0, seen = 0, batches = 0;
  while (!g_stop && val.NextBatch(buf.images, buf.labels.data())) {
    net.SetInput(buf.images);
    net.Forward();
    loss_sum += net.Loss(buf.labels.data());
    correct  += net.Correct(buf.labels.data());
    seen     += buf.labels.size();
    batches++;
  }
  if (g_stop) return false;
  loss = loss_sum / batches;
  top1 = (double)correct / seen;
  return true;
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

  // only from here on: Ctrl+C during setup just kills, there's nothing to save yet
  InstallSignalHandlers();

  for (int epoch = a.start_epoch; epoch < a.epochs; epoch++) {
    const float lr = LearningRate(a, epoch);
    std::cout << "---- epoch " << epoch + 1 << "/" << a.epochs << ", lr " << lr << " ----\n";

    int  cur  = 0;
    bool have = train.NextBatch(bufs[cur].images, bufs[cur].labels.data());

    long   step = 0;
    double window_loss = 0.0, window_start = Seconds();
    long   window_correct = 0, window_steps = 0;

    // checked between steps only, so a stop never lands between Backward and Step. Every
    // iteration waits on its prefetch, so no background task is left running at the exit
    while (have && !g_stop) {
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

    // `have` still true: we left the loop on g_stop, part way through the epoch. Saved apart
    // from alexnet_latest.bin, so the last complete epoch's checkpoint survives
    if (have) {
      const std::string path = a.ckpt_dir + "/alexnet_interrupted.bin";
      SaveAtomic(net, path);
      std::cout << "interrupted at epoch " << epoch + 1 << " step " << step << "/" << train.BatchesPerEpoch()
                << "; saved " << path << "\n"
                << "resume with: --resume " << path << " --start-epoch " << epoch
                << "   (reruns epoch " << epoch + 1 << " from its start)\n";
      return 130;   // 128 + SIGINT, what a shell reports for a Ctrl+C'd process
    }

    double val_loss = 0.0, val_top1 = 0.0;
    if (Validate(net, val, bufs[0], val_loss, val_top1))
      std::cout << "  val loss " << val_loss << "  val top1 " << val_top1 << "\n";
    else
      std::cout << "  validation skipped (interrupted)\n";

    // training for this epoch is complete even if validation was cut short, so this is a
    // normal end-of-epoch checkpoint
    const std::string path = a.ckpt_dir + "/alexnet_latest.bin";
    SaveAtomic(net, path);
    std::cout << "  saved " << path << " (epoch " << epoch + 1 << " done; resume with --start-epoch "
              << epoch + 1 << ")\n";

    if (g_stop) return 130;
  }
  return 0;
}
