#include "Kernel.h"
#include "Tensor.h"

// namespace DeviceFunctions {
//   __global__ void Convolution2D(dtype* in_data, dtype* out_data, dtype* kernel, int in_channels, int out_channels, int in_width, int in_height, int out_width, int out_height, int kernel_size);
// } // namespace DeviceFunctions - can't bring myself to call this one kernels as well


__global__ void
Convolution2D(float* in_data, float* out_data, float* kernel, int in_channels, int out_channels, int in_width, int in_height, int out_width, int out_height, int kernel_size) {
  // x blocks for subsequent images
  int bid_x = blockIdx.x; int tid_x = threadIdx.x;
  int bid_y = blockIdx.y; int tid_y = threadIdx.y;

  float* src = in_data  + bid_x * in_channels  * in_width * in_height;  
  float* dst = out_data + bid_x * out_channels * out_width * out_height;

  // for now, assume we're over-subscribed in terms of threads
  if ( tid_x < out_width && tid_y < out_height ) {
    for (int k=0; k<out_channels; k++) {
      float output = 0.0;
      float* kernel_start = kernel + k * in_channels * kernel_size * kernel_size;
      
      for (int ch=0; ch<in_channels; ch++) {
          float* k_channel = kernel_start + ch * kernel_size * kernel_size;

          float* in_channel_start = src + ch * in_width * in_height;
          for (int i=0; i<kernel_size; i++) {
            for (int j=0; j<kernel_size; j++) {
              output += k_channel[i*kernel_size+j] * in_channel_start[(tid_y + i) * in_width + tid_x + j];
            }
          }
        }
      // write
      dst[tid_y*out_width + tid_x + k*out_width * out_height] = output;
    }
  }
}

// change this name to Convolution2D
template<>
Tensor<float> Kernel2D<float>::operator()(const Tensor<float>& input) {
  Tensor<float> output(input._input_size, input._width-(_size-2)-_stride, input._height-(_size-2)-_stride, _out_channels);

  dim3 blocks(input._input_size, 1, 1);
  dim3 threads(32,32,1);
  Convolution2D<<<blocks, threads>>>( input._dev_data, output._dev_data, this->_dev_data, input._channels, output._channels, input._width, input._height, output._width, output._height, _size );
  cudaDeviceSynchronize();

  return output;
}

