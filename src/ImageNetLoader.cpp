#include "ImageNetLoader.h"

#include <algorithm>
#include <fcntl.h>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace {

// ImageNet statistics on [0, 1] RGB, as used by torchvision
constexpr float kMean[3] = { 0.485f, 0.456f, 0.406f };
constexpr float kStd [3] = { 0.229f, 0.224f, 0.225f };

// cheap, well-mixed 64-bit hash: one call per image gives its crop and flip
uint64_t SplitMix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

} // namespace

ImageNetLoader::ImageNetLoader(const std::string& dir, const std::string& split, unsigned batch_size,
                               bool train, unsigned num_threads, uint64_t seed)
: _batch_size(batch_size), _train(train), _num_threads(std::max(1u, num_threads)), _seed(seed)
{
  const std::string prefix = dir + "/" + split;

  // ---- meta: image count and stored size ----
  std::ifstream meta(prefix + "_meta.txt");
  int stored = 0;
  if (!(meta >> _num_images >> stored))
    throw std::runtime_error(prefix + "_meta.txt missing or unreadable (run scripts/preprocess_imagenet.py)");
  if (stored != kStored)
    throw std::runtime_error(prefix + ": images stored at " + std::to_string(stored) + ", expected " + std::to_string(kStored));
  if (_num_images < batch_size)
    throw std::runtime_error(prefix + ": fewer images than one batch");

  // ---- labels ----
  _labels.resize(_num_images);
  std::ifstream lf(prefix + "_labels.i32", std::ios::binary);
  lf.read(reinterpret_cast<char*>(_labels.data()), _num_images * sizeof(int32_t));
  if (!lf) throw std::runtime_error(prefix + "_labels.i32 missing or too short");

  // ---- images: mmapped, the OS pages them in on demand ----
  const std::string path = prefix + "_images.u8";
  const int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("can't open " + path);
  struct stat st;
  fstat(fd, &st);
  _map_bytes = (size_t)_num_images * kStored * kStored * kChannels;
  if ((size_t)st.st_size != _map_bytes) {
    close(fd);
    throw std::runtime_error(path + ": size doesn't match " + prefix + "_meta.txt");
  }
  void* p = mmap(nullptr, _map_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);   // the mapping keeps the file open
  if (p == MAP_FAILED) throw std::runtime_error("mmap failed for " + path);
  _images = static_cast<const uint8_t*>(p);
  madvise(p, _map_bytes, _train ? MADV_RANDOM : MADV_SEQUENTIAL);

  _order.resize(_num_images);
  std::iota(_order.begin(), _order.end(), 0u);
  if (_train) Shuffle();
}

ImageNetLoader::~ImageNetLoader() {
  if (_images) munmap(const_cast<uint8_t*>(_images), _map_bytes);
}

void ImageNetLoader::Shuffle() {
  std::mt19937_64 rng(SplitMix64(_seed ^ (_epoch << 32)));
  std::shuffle(_order.begin(), _order.end(), rng);
}

bool ImageNetLoader::NextBatch(float* images, int* labels) {
  if (_cursor + _batch_size > _num_images) {   // end of epoch: drop the partial batch
    _cursor = 0;
    _epoch++;
    if (_train) Shuffle();
    return false;
  }

  // split the batch's images across threads; each writes disjoint slots of `images`
  const unsigned per_thread = (_batch_size + _num_threads - 1) / _num_threads;
  std::vector<std::thread> workers;
  for (unsigned first = 0; first < _batch_size; first += per_thread)
    workers.emplace_back(&ImageNetLoader::Fill, this, images, labels, first,
                         std::min(first + per_thread, _batch_size));
  for (std::thread& t : workers) t.join();

  _cursor += _batch_size;
  return true;
}

void ImageNetLoader::Fill(float* images, int* labels, unsigned first, unsigned last) const {
  constexpr size_t kPixels = (size_t)kCrop * kCrop;
  const size_t ld = (size_t)kSlot * _batch_size;   // distance between channel rows

  for (unsigned b = first; b < last; b++) {
    const size_t   pos = _cursor + b;
    const uint32_t idx = _order[pos];
    labels[b] = _labels[idx];

    // crop offset and flip: random for train (from seed, epoch, position), centred for val
    int ox = (kStored - kCrop) / 2, oy = (kStored - kCrop) / 2;
    bool flip = false;
    if (_train) {
      const uint64_t r = SplitMix64(_seed ^ (_epoch << 40) ^ pos);
      ox   = (int)( r        % (kStored - kCrop + 1));
      oy   = (int)((r >> 16) % (kStored - kCrop + 1));
      flip = (r >> 32) & 1;
    }

    const uint8_t* img = _images + (size_t)idx * kStored * kStored * kChannels;

    for (int c = 0; c < kChannels; c++) {
      float* dst = images + c * ld + (size_t)b * kSlot;
      const float scale = 1.0f / (255.0f * kStd[c]);
      const float shift = kMean[c] / kStd[c];

      for (int y = 0; y < kCrop; y++) {
        const uint8_t* row = img + ((size_t)(oy + y) * kStored + ox) * kChannels + c;   // HWC
        float*         out = dst + (size_t)y * kCrop;
        for (int x = 0; x < kCrop; x++) {
          const int sx = flip ? kCrop - 1 - x : x;
          out[x] = row[sx * kChannels] * scale - shift;   // (v/255 - mean) / std
        }
      }
      for (size_t p = kPixels; p < (size_t)kSlot; p++) dst[p] = 0.0f;   // TensorGEMM padding
    }
  }
}
