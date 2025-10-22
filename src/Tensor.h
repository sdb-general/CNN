#pragma once
#include <stdint.h>
#include <cassert>
#include <iostream>

#include "Utils.h"

namespace Kernels{
  template <typename dtype>
  __global__ void Pad(dtype* dst, dtype* src, uint32_t width, uint32_t height, uint32_t pad_size, uint32_t num_images, uint32_t old_image_size, uint32_t new_image_size);
}; // namespace Kernels

enum class PadStrategy {Zeros};

// For now, minimal templating
template <typename dtype>
class Tensor {
public:
  // number of images
  uint32_t _input_size;
  uint32_t _width;
  uint32_t _height;
  uint32_t _channels;

  dtype* _host_data = nullptr;
  dtype* _dev_data = nullptr;

public:
  Tensor() = delete;
  Tensor(uint32_t input_size, uint32_t width, uint32_t height, uint32_t channels);
  ~Tensor();
  void Pad(uint32_t pad_size, PadStrategy strat=PadStrategy::Zeros);
  void CopyToChannel(dtype* data);

  bool operator==(const Tensor<dtype>& other);

  template <typename TargetType>
  Tensor<TargetType> ConvertType();

  Tensor<dtype> Convolute(); // can mark that one const
  Tensor<dtype> ConvoluteSingleChannel(); // can mark that one const
  Tensor<dtype> Pool(); // can mark that one const

  void Clear();

  // helper functions
  inline uint32_t imageSize()   const { return _width * _height; }
  inline uint32_t channelSize() const { return _input_size * imageSize(); }
  inline uint32_t totalSize() const { return _input_size * _width * _height * _channels; }
};

template <typename dtype>
inline Tensor<dtype>::Tensor(uint32_t input_size, uint32_t width, uint32_t height, uint32_t channels)
  : _input_size(input_size), _width(width), _height(height), _channels(channels)
{
  std::cout << "Constructing Tensor at " << std::hex << (void*)this << "\n";
  // allocate enough space for all of them
  cudaErrorCheck( cudaMalloc((void**)&_dev_data, _input_size * _width * _height * _channels * sizeof(dtype)) );
}

template <typename dtype>
inline Tensor<dtype>::~Tensor()
{
  // std::cout << "Destroying Tensor at " << std::hex << (void*)this << "\n";
  // cudaFree(_dev_data);
}

template <typename dtype>
inline void Tensor<dtype>::Clear() {
  if(_dev_data) cudaFree(_dev_data);
  if(_host_data) delete[] _host_data;
}


template <typename dtype>
// TODO: this blindly fetches the next lot of data with no bounds checking
inline void Tensor<dtype>::CopyToChannel(dtype* src_data) {
  cudaMemcpy((void*)_dev_data, (void*)src_data, _channels*channelSize()*sizeof(dtype), cudaMemcpyHostToDevice);
}

