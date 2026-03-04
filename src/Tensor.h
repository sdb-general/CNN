#pragma once
#include <stdint.h>
#include <cassert>
#include <iostream>

#include "Utils.h"

/*
  TODO the padding strategy is stupid. We want to get rid of all of it, apart from the padding at
   the end of the image.
*/

// helper function to calculate the amount of extra padding that we need
// to add to an image to make sure that each image lies on its own
// cache line
static int CalculateImagePadding(int padded_width, int height) {
  if (padded_width*height % 32 == 0) return 0;
  else return 32-(padded_width*height % 32);
}

template <typename dtype>
class Tensor {
public:
  // number of images
  int _num_images;
  int _width;
  int _height;
  int _channels;
  int _batch_size = -1;
  bool _pad;
  const int _width_padding;
  const int _image_padding;
  const int _pad_size;

  bool _fast_matvec;
  
  // Bool to indicate that we are in strange format. See note (1) above
  bool _post_gemm;

  dtype* _host_data = nullptr;
  dtype* _dev_data = nullptr;
  dtype* _im2col = nullptr;

  Tensor() = delete;
  Tensor(const Tensor<dtype>& other) = default;

  // pad_size is the size of boundary we want the rows to be padded to, typically 8, 16, 32 or something...
  Tensor(int num_images, int width, int height, int channels, bool alloc, bool pad, int pad_size=32);
  __host__ __device__ ~Tensor() {}
  Tensor(Tensor<dtype>&&) = default;
  Tensor<dtype>& operator=(Tensor<dtype>&& other);
  Tensor<dtype>& operator=(const Tensor<dtype>& other) = delete;

  bool operator==(const Tensor<dtype>& other);
  
  void Clear();
  void CopyToDevice(dtype* data);
  void CopyToHost();
  void Pad();
  void Unpad();
  void Zero();
  void RandomFill();
  void AllocIm2ColMatrix(size_t);
  void ConvertFromIm2Col();

  template <typename TargetType>
  Tensor<TargetType> ConvertType();

  void Print() const;

  Tensor<dtype> GetMiniBatch(int batch_id);
  int GetNumMiniBatches() const { return (_num_images) / _batch_size; }

  Tensor<dtype> Like(bool pad=false) const;
  void Resize(int rows, int cols, int channels);

  // helper functions
  inline size_t __host__ __device__ imageSize()   const { return (_pad) ?( _width_padding*_height+_image_padding) : _width * _height; }
  inline size_t __host__ __device__ channelSize() const { return _channels * imageSize(); }

  // TODO: merge these together
  inline size_t __host__ __device__ totalSize()   const { return _num_images * _width * _height * _channels; }
  inline size_t __host__ __device__ totalSizePadded()   const { return _num_images * (_width_padding * _height + _image_padding) * _channels; }

  inline dtype* __host__ __device__
    imageStart(size_t index) const { return (_pad) ? _dev_data + index * channelSize() : _dev_data + index * _channels * _width * _height; }

  inline dtype* __host__ __device__
    channelStart(size_t image_index, size_t channel_index) const
    { return imageStart(image_index) + imageSize() * channel_index; }
};

template <typename dtype>
inline Tensor<dtype>::Tensor(int num_images, int width, int height, int channels, bool alloc, bool pad, int pad_size)
  : _num_images(num_images), _width(width), _height(height), _channels(channels), _pad(pad),
    _width_padding(PadToBoundary(width, pad_size)), _image_padding( CalculateImagePadding(_width_padding, _height) ),
    _pad_size(pad_size)
{
  assert(_num_images>=1 and _width>=1 and _height>=1 and _channels>=1);
  #ifdef Debug
  std::cout << "Constructing Tensor at " << std::hex << (void*)this << std::dec << "\n";
  #endif

  if (alloc and pad) {
    _dev_data = Utils::GetDeviceArray<dtype>( totalSizePadded() );
    return; // make sure we only allocate once
  }
  
  // allocate enough space for all of them
  if (alloc) {
    _dev_data = Utils::GetDeviceArray<dtype>( totalSize() );
  }
}

// TODO: add the clear call to a queue for later
template <typename dtype>
inline Tensor<dtype>& Tensor<dtype>::operator=(Tensor<dtype>&& other) {
  std::cout << "Calling move assignment\n";
  assert(this!=&other);
  Clear(); // empty out the data we hold if necessary
  _num_images = other._num_images;
  _width      = other._width;
  _height     = other._height;
  _channels   = other._channels;
  _host_data  = other._host_data;
  _dev_data   = other._dev_data;
  return *this;
}


template <typename dtype>
inline void Tensor<dtype>::Clear() {
  if(_dev_data) {
    cudaFree(_dev_data);
    _dev_data = nullptr;
  }
  if(_host_data) {
    delete[] _host_data;
    _host_data = nullptr;
  }
  if(_im2col) {
    cudaFree(_im2col);
    _im2col = nullptr;
  }
}


template <typename dtype>
// TODO: this blindly fetches the next lot of data with no bounds checking
inline void Tensor<dtype>::CopyToDevice(dtype* src_data) {
  assert(!_pad);
  cudaMemcpy((void*)_dev_data, (void*)src_data, totalSize()*sizeof(dtype), cudaMemcpyHostToDevice);
}

template <typename dtype>
inline void Tensor<dtype>::CopyToHost() {
  // device data should be the single point of truth
  if (_host_data) delete[] _host_data;
  if (_pad) {
    _host_data = new dtype[totalSizePadded()];
    cudaMemcpy((void*)_host_data, (void*)_dev_data, totalSizePadded()*sizeof(dtype), cudaMemcpyDeviceToHost);
  }
  else {
    _host_data = new dtype[totalSize()];
    cudaMemcpy((void*)_host_data, (void*)_dev_data, totalSize()*sizeof(dtype), cudaMemcpyDeviceToHost);
  }
}

// we can't store activations from the entire dataset in its forward pass,
// so we need a method to divide up the inputs into mini-batches. This
// one does it on the fly very slowly. Later work out how to make them persist

/*
  TODO: RIGHT AFTER WRITING THIS, I REALISE, WE CAN JUST CREATE THESE TENSORS
    ON THE FLY WITH A BIT OF POINTER ARITHMETIC

    BUT WE NEED TO MAKE SURE THE IMAGES ARE CACHE-LINE ALIGNED AT THE VERY LEAST
    AND WE NEED TO ACCESS THEIR DATA WITHIN THE KERNELS BY THE OPERATOR[]

*/
template <typename dtype>
inline Tensor<dtype> Tensor<dtype>::GetMiniBatch(int batch_id) {
  // second assert is wrong
  assert(_batch_size>0 and ((int)_num_images) / _batch_size > batch_id);
  // no sub-batching
  Tensor<dtype> output(_batch_size, _width, _height, _channels, false);
  // output.CopyToDevice( _dev_data + batch_id*channelSize() );
  output._dev_data = _dev_data + batch_id*channelSize();
  return output;
}

// Should just pass the pad argument to the constructor
template <typename dtype>
inline Tensor<dtype> Tensor<dtype>::Like(bool pad) const {
  if (pad)
    return Tensor<dtype>(_num_images, _width, _height, _channels, true, true, _pad_size);
  else
    return Tensor<dtype>(_num_images, _width, _height, _channels, true, false, _pad_size);
}

template <typename dtype>
inline void Tensor<dtype>::Resize(int width, int height, int channels) {
  assert(width*height*channels == channelSize());
  _width    = width;
  _height   = height;
  _channels = channels;
}

template <typename dtype>
inline void Tensor<dtype>::AllocIm2ColMatrix(size_t size) {
  if (_im2col) {
    // just deallocate if there's something there already
    cudaFree(_im2col);
  }
  size_t normal_size = totalSizePadded();
  _im2col = Utils::GetDeviceArray<dtype>(size);
}


/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
/*                       Alternate Tensor, channels first!!!                                      */
/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/

// let's just make it inherit from the Tensor<float>, since I don't plan to implement the other kind
// anyway
// We need to take an existing tensor and re-jig it so that each pixel for each channel is stored
// sequentially. Maybe this will be faster.
class TensorSoA : public Tensor<float> {

};
