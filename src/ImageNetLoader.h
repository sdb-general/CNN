#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

/*
  Reads the binary ImageNet written by scripts/preprocess_imagenet.py (N x 256 x 256 x 3
  uint8, HWC) and builds batches directly in AlexNet's input layout: a TensorGEMM with 3
  channel rows, each holding every image's 227 x 227 pixels back to back, each image padded
  to pad4(227^2) = 51532 floats with zeros. The result goes straight to AlexNet::SetInput.

    train: reshuffled every epoch, random 227 crop, random horizontal flip
    val:   in file order, centre crop, no flip

  Pixels are scaled to [0, 1] and normalised with the ImageNet mean / std, as torchvision does.
  The last partial batch of an epoch is dropped: AlexNet's batch size is fixed.

  The crop and flip of each image depend only on (seed, epoch, position in the epoch), so a
  run is reproducible whatever the thread count.
*/
class ImageNetLoader {
public:
  ImageNetLoader(const std::string& dir, const std::string& split, unsigned batch_size,
                 bool train, unsigned num_threads = 8, uint64_t seed = 0);
  ~ImageNetLoader();

  ImageNetLoader(const ImageNetLoader&)            = delete;   // owns a mapping
  ImageNetLoader& operator=(const ImageNetLoader&) = delete;

  size_t NumImages()       const { return _num_images; }
  size_t BatchesPerEpoch() const { return _num_images / _batch_size; }
  size_t BatchFloats()     const { return (size_t)kChannels * kSlot * _batch_size; }

  // Fills `images` (BatchFloats() floats) and `labels` (batch_size ints) with the next batch.
  // Returns false, without writing anything, at the end of an epoch; the next call starts
  // the next epoch (reshuffled, for train)
  bool NextBatch(float* images, int* labels);

  static constexpr int kStored   = 256;                              // stored image width
  static constexpr int kCrop     = 227;                              // AlexNet input width
  static constexpr int kChannels = 3;
  static constexpr int kSlot     = (kCrop * kCrop + 3) / 4 * 4;      // 51532: TensorGEMM slot

private:
  // images [first, last) of the current batch, by position within the batch
  void Fill(float* images, int* labels, unsigned first, unsigned last) const;
  void Shuffle();

  const unsigned _batch_size;
  const bool     _train;
  const unsigned _num_threads;
  const uint64_t _seed;

  size_t         _num_images = 0;
  const uint8_t* _images     = nullptr;   // mmapped _images.u8
  size_t         _map_bytes  = 0;
  std::vector<int32_t>  _labels;

  std::vector<uint32_t> _order;           // this epoch's image order
  size_t   _cursor = 0;                   // next position in _order
  uint64_t _epoch  = 0;
};
