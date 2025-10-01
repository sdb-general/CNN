#pragma once

#include "Tensor.h"

namespace Kernels{
  template <typename SourceType, typename TargetType>
  __global__ void ConvertType( TargetType* dst, SourceType* src, uint32_t width, uint32_t height, uint32_t num_images, uint32_t channels) {
    uint32_t array_length = width * height * num_images * channels;

    int tid_x = blockIdx.x * blockDim.x + threadIdx.x; // int bid_x = blockIdx.x;

    // TODO: do we want to normalise here?
    if (tid_x < array_length)
      dst[ tid_x ] = static_cast<TargetType>( src[  tid_x ] );
  }
}


template <typename SourceType>
template <typename TargetType>
inline Tensor<TargetType> Tensor<SourceType>::ConvertType() {
  Tensor<TargetType> output( _input_size, _width, _height, _channels );

  // launch kernel
  dim3 blocks(imageSize() * _input_size * _channels / 1024 + 1, 1, 1);
  dim3 threads(1024,1, 1);

  Kernels::ConvertType<<<blocks, threads>>>( output._dev_data, _dev_data, _width, _height, _input_size, _channels );
  cudaErrorCheck( cudaPeekAtLastError() );
  cudaErrorCheck( cudaDeviceSynchronize() );

  return output;
}
