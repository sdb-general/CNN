#pragma once

#include "Tensor.h"

template <typename dtype>
inline void Tensor<dtype>::Pad(uint32_t pad_size, PadStrategy strat) {
  /*
  need to:
    - update height and width
    - maybe add some leeway so that each image is aligned to 32 byte boundary
    - figure out how template specialisations take precedent
  */
  assert(pad_size <= 12);

  // work out how much space we need for the new array
  dtype* new_dev_data;

  uint32_t new_image_size = _height * _width * sizeof(dtype);
  
  // force to 32 byte boundary
  if (new_image_size % 32 != 0) {
    new_image_size += ( 32 - new_image_size % 32 );
  }

  // allocate new space
  cudaMalloc( (void**)&new_dev_data, _input_size * new_image_size * _channels * sizeof(dtype) );

  // launch kernel
  dim3 blocks(_input_size, _channels, 1);
  dim3 threads(_width, _height);
  uint32_t bytes = imageSize() * sizeof(dtype);

  Kernels::Pad<dtype> <<<blocks, threads, bytes>>>( new_dev_data, _dev_data, _width, _height, pad_size, _input_size );
  cudaDeviceSynchronize();

  // finally, update height and width
  _width  += 2 * pad_size;
  _height += 2 * pad_size;
}


template <typename dtype>
inline __global__ void Pad(dtype* dst, dtype* src, uint32_t width, uint32_t height, uint32_t pad_size, uint32_t num_images) {
  extern __shared__ dtype image_buffer[];

  // the x block is for each subsequent image
  // the y block is for each channel
  dtype* image_base = src + blockIdx.x * width * height + blockIdx.y * num_images;
  int tid_x = threadIdx.x;
  int tid_y = threadIdx.y;

  // load the image, one dtype per thread
  image_buffer[ tid_y * width + tid_x ] = image_base[ tid_y * width + tid_x ];

  __syncthreads();

}
