#pragma once
#include "Utils.h"
#include <cassert>

/*
  TODO:
    - Method to convert TensorGEMM to Tensor and vice versa

Note we don't bother with height and width here. Strictly square images only#


The main difference with this one is the data layout. It should look something like this:

| all pixels of image 0, channel 0 | all pixels of image 1 channel 0 | all pixels of image 2 channel 0 | ...
| all pixels of image 0, channel 1 | all pixels of image 1 channel 1 | all pixels of image 2 channel 1 | ...
| all pixels of image 0, channel 2 | all pixels of image 1 channel 2 | all pixels of image 2 channel 2 | ...

Some things we learned from before:
  - Each image must be 4-padded, so that we can use float4 loads if necessary.
  - Since the number of columns must be 128-padded, that means the number of images must be divisible by 32
  - We cannot set the number of rows of the matrix of this layer yet. We need to know how large the next convolution is.

*/

// forward delcarations
struct Tensor;

struct TensorGEMM
{
  int _num_images;
  int _width;
  int _channels;
  int _image_size;
  
  // this member variable is a compromise. If we are convoluting, we need the number of
  // rows (channels) to be padded to 128. otherwise, it should just be 1 row, since
  // we are doing linear layers
  int _row_pad;

  float* _host_data = nullptr;
  float* _dev_data = nullptr;

  // Constructors
  TensorGEMM() = delete;
  TensorGEMM(int num_images, int width, int channels, int row_pad=128);
  __host__ __device__ ~TensorGEMM() {} // this is to keep nvcc happy
  TensorGEMM(TensorGEMM&&) = default;
  TensorGEMM& operator=(TensorGEMM&& other);
  TensorGEMM& operator=(const TensorGEMM& other) = delete;

  static TensorGEMM FromTensor(Tensor&);
  Tensor ToTensor();

  // the number of rows we actually allocated
  inline int rows() const { return PadToBoundary(_channels, _row_pad); }

  void Clear();
  void CopyToHost();
  void CopyToDevice();
  void RandomFill();

  inline size_t totalSize() const {
    return (size_t)_image_size * rows() * _num_images;
  }

  // same shape and same row padding
  inline TensorGEMM Like() const { return TensorGEMM(_num_images, _width, _channels, _row_pad); }

  inline int imageSize() const { return _image_size; }
};

// put the constructors here
inline TensorGEMM::TensorGEMM(int num_images, int width, int channels, int row_pad) :
  _num_images(num_images), _width(width), _channels(channels), _row_pad(row_pad)
{
  assert(_num_images % 32 == 0);

  _image_size = PadToBoundary(_width*_width, 4);

  // allocate
  _dev_data = Utils::GetDeviceArray<float>( totalSize() );
}

inline void TensorGEMM::Clear() {
  if(_dev_data) {
    cudaFree(_dev_data);
    _dev_data = nullptr;
  }
  if(_host_data) {
    delete[] _host_data;
    _host_data = nullptr;
  }
}
