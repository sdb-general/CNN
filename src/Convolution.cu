#include "Convolution.h"
#include "Tensor.h"

// namespace DeviceFunctions {
//   __global__ void Convolution2D(dtype* in_data, dtype* out_data, dtype* kernel, int in_channels, int out_channels, int in_width, int in_height, int out_width, int out_height, int kernel_size);
// } // namespace DeviceFunctions - can't bring myself to call this one kernels as well

namespace Kernels {

/*
  TODO: this can't handle the stride
*/
__global__ void
Convolution2D(float* in_data, float* out_data, float* kernel, int in_channels, int out_channels, int in_width, int in_height, int out_width, int out_height, int kernel_size, bool with_relu) {
  // x blocks for subsequent images
  int bid_x = blockIdx.x; int tid_x = threadIdx.x;
  /*int bid_y = blockIdx.y;*/ int tid_y = threadIdx.y;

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
              // output += k_channel[i*kernel_size+j] * in_channel_start[( tid_y*stride + i) * in_width + tid_x*stride + j];
            }
          }
        }
      if (with_relu)
        // write
        dst[tid_y*out_width + tid_x + k*out_width * out_height] = (output>0) ? output : 0;
      else
        // write
        dst[tid_y*out_width + tid_x + k*out_width * out_height] = output;
    }
  }
}

__global__ void
MaxPool2D(float* in_data, float* out_data, int in_width, int in_height, int out_width, int out_height, int num_channels) {
  // x block for each image
  // y blocks for each channel
  /*int bid_x = blockIdx.x;*/ int tid_x = threadIdx.x;
  /*int bid_y = blockIdx.y;*/ int tid_y = threadIdx.y;

  bool even_width = ( in_width % 2 == 0 );

  // start of each image
  float* src = in_data + blockIdx.x * num_channels * in_width * in_height;
  float* dst = out_data + blockIdx.x * num_channels * out_width * out_height;

  // start of each channel
  float* channel_start_src = src + blockIdx.y * in_width * in_height;
  float* channel_start_dst = dst + blockIdx.y * out_width * out_height;

  if (even_width) {
    // proceed as before
    if ( tid_x < out_width && tid_y < out_height ) {
      float lMax = -9e99;
  
      for (int i=0; i<2; i++) {
        for (int j=0; j<2; j++) {
          lMax = max( lMax, channel_start_src[ ( tid_y*2 + i) * in_width + tid_x*2 + j ] );
        }
      }
  
      channel_start_dst[tid_y*out_width + tid_x] = lMax;
    }
  }

  // TODO this is untested
  else {
    float lMax = -9e99;
    if ( tid_x < out_width-1 && tid_y < out_height-1 ) {
      for (int i=0; i<2; i++) {
        for (int j=0; j<2; j++) {
          lMax = max( lMax, channel_start_src[ ( tid_y*2 + i) * in_width + tid_x*2 + j ] );
        }
      }
      channel_start_dst[tid_y*out_width + tid_x] = lMax;
    }
    // only the tid_x is at the end of the array
    else if ( tid_x == out_width-1 and tid_y < out_height ) {
      for (int i=0; i<2; i++) {
        // unroll the inner loop
        lMax = max( lMax, channel_start_src[ ( tid_y*2 + i) * in_width + tid_x*2 + 0 ] );
      }

      // we only need to max with 0.0 once
      lMax = max( lMax, 0.0 );
      channel_start_dst[tid_y*out_width + tid_x] = lMax;
    }

    else if ( tid_x < out_width && tid_y == out_height-1 ) {
      for (int j=0; j<2; j++) {
        lMax = max( lMax, channel_start_src[ ( tid_y*2 + 0) * in_width + tid_x*2 + j ] );
      }

      lMax = max( lMax, 0.0 );
      channel_start_dst[tid_y*out_width + tid_x] = lMax;
    }
  }

}

} // namespace Kernels

template<>
Tensor<float> Convolution2D<float>::operator()(const Tensor<float>& input) {
  Tensor<float> output(input._num_images, input._width-(_size-2)-_stride, input._height-(_size-2)-_stride, _out_channels);

  dim3 blocks(input._num_images, 1, 1);

  // TODO: Make this the smallest multiple of 8 bigger than the input width
  dim3 threads(32,32,1);
  Kernels::Convolution2D<<<blocks, threads>>>( input._dev_data, output._dev_data, this->_dev_data, input._channels, output._channels, input._width, input._height, output._width, output._height, _size, _with_relu );
  cudaDeviceSynchronize();

  return output;
}


template<>
Tensor<float> MaxPool2D(Tensor<float>& input) {
  assert(input._width == input._height);

  int out_width  = (input._width%2==0)  ? input._width/2  : (input._width + 1)/2;
  int out_height = (input._height%2==0) ? input._height/2 : (input._height + 1)/2;
  
  // if it's odd, the last one should just be 0
  // note we hardcode the stride, and fix the size to be exactly half of the one above
  Tensor<float> output(input._num_images, out_width, out_height, input._channels);

  // launch 1 x block per image, 1 y block per channel
  dim3 blocks(input._num_images, input._channels, 1);
  // hardcoding knowledge that the input is 28*28
  dim3 threads(16,16,1);
  Kernels::MaxPool2D<<<blocks, threads>>>(input._dev_data, output._dev_data, input._width, input._height, output._width, output._height, input._channels);

  cudaDeviceSynchronize();
  return output;
}
