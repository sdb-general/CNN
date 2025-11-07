#pragma once
#include <stdint.h>
#include <cassert>
#include <iostream>

#include "Utils.h"

enum class PadStrategy {Zeros};

// For now, minimal templating
template <typename dtype>
class Tensor {
public:
  // number of images
  uint32_t _num_images;
  uint32_t _width;
  uint32_t _height;
  uint32_t _channels;
  int      _batch_size = -1;

  dtype* _host_data = nullptr;
  dtype* _dev_data = nullptr;

public:
  Tensor() = delete;
  Tensor(const Tensor<dtype>& other) = default;
  Tensor(uint32_t num_images, uint32_t width, uint32_t height, uint32_t channels, bool alloc=true);
  ~Tensor();
  Tensor(Tensor<dtype>&&) = default;
  Tensor<dtype>& operator=(Tensor<dtype>&& other);
  Tensor<dtype>& operator=(const Tensor<dtype>& other) = delete;

  bool operator==(const Tensor<dtype>& other);
  
  void Clear();
  void CopyToChannel(dtype* data);
  void CopyToHost();

  template <typename TargetType>
  Tensor<TargetType> ConvertType();

  void Print() const;

  Tensor<dtype> GetMiniBatch(uint32_t batch_id);

  // helper functions
  inline size_t __host__ __device__ imageSize()   const { return _width * _height; }
  inline size_t __host__ __device__ channelSize() const { return _channels * imageSize(); }
  inline size_t __host__ __device__ totalSize()   const { return _num_images * _width * _height * _channels; }

  inline dtype* __host__ __device__
    imageStart(size_t index) const { return _dev_data + index * _channels * _width * _height; }

  inline dtype* __host__ __device__
    channelStart(size_t image_index, size_t channel_index) const
    { return imageStart(image_index) + imageSize() * channel_index; }
};

template <typename dtype>
inline Tensor<dtype>::Tensor(uint32_t num_images, uint32_t width, uint32_t height, uint32_t channels, bool alloc)
  : _num_images(num_images), _width(width), _height(height), _channels(channels)
{
  assert(_num_images>=1 and _width>=1 and _height>=1 and _channels>=1);
  std::cout << "Constructing Tensor at " << std::hex << (void*)this << "\n";
  // allocate enough space for all of them
  if (alloc)
    cudaErrorCheck( cudaMalloc((void**)&_dev_data, totalSize() * sizeof(dtype)) );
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
inline Tensor<dtype>::~Tensor()
{
  // std::cout << "Destroying Tensor at " << std::hex << (void*)this << "\n";
  // cudaFree(_dev_data);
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
}


template <typename dtype>
// TODO: this blindly fetches the next lot of data with no bounds checking
inline void Tensor<dtype>::CopyToChannel(dtype* src_data) {
  cudaMemcpy((void*)_dev_data, (void*)src_data, totalSize()*sizeof(dtype), cudaMemcpyHostToDevice);
}

template <typename dtype>
inline void Tensor<dtype>::CopyToHost() {
  if (!_host_data) _host_data = new dtype[totalSize()];
  cudaMemcpy((void*)_host_data, (void*)_dev_data, totalSize()*sizeof(dtype), cudaMemcpyDeviceToHost);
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
inline Tensor<dtype> Tensor<dtype>::GetMiniBatch(uint32_t batch_id) {
  // second assert is wrong
  assert(_batch_size>0 and ((int)_num_images) / _batch_size > batch_id);
  // no sub-batching
  Tensor<dtype> output(_batch_size, _width, _height, _channels, false);
  // output.CopyToChannel( _dev_data + batch_id*channelSize() );
  output._dev_data = _dev_data + batch_id*channelSize();
  return output;
}
