#include "Convolution.h"
#include "Tensor.h"
#include <iostream>

namespace Kernels {

/*
  TODO: this can't handle padding
  TODO: this can't handle images wider than 32 pixels

  TODO: I think the convolution strategy has to be adaptive to the image
    size and number channels/number of kernels.
    We should do something like:
      - Find the largest region of the image that could fit in shared memory
      - By that we mean, we wanna find a region of the output image that we could
        store all of the channels in
      - That way we could load the first channel of the input image, apply all of
        the kernels to it, and store each of the channels in shared memory
      - Repeat this for all channels of the input image, and then store this portion
        in main memory
      - Other blocks can handle all other portions of all other images
      - This approach could benefit from a switch to storing channel-first (i.e. not how we
        currently do it).
      - We should handle that way after we've finished correctness
*/
__global__ void
// Convolution2D(float* in_data, float* out_data, float* kernel, int input._channels, int out_channels, int in_width, int in_height, int out_width, int out_height, int kernel_size, bool with_relu) {
Convolution2D(Tensor<float> input, Tensor<float> output, Convolution2D<float> conv) {
  // x blocks for subsequent images
  int bid_x = blockIdx.x; int tid_x = threadIdx.x;
  /*int bid_y = blockIdx.y;*/ int tid_y = threadIdx.y;

  float* src = input.imageStart(bid_x);
  float* dst = output.imageStart(bid_x);

  // for now, assume we're over-subscribed in terms of threads
  if ( tid_x < output._width && tid_y < output._height ) {
    for (int k=0; k<output._channels; k++) {
      float out_val = 0.0;
      // float* kernel_start = kernel + k * input._channels * kernel_size * kernel_size;
      
      for (int ch=0; ch<input._channels; ch++) {
          float* k_channel = conv.filterStart(k, ch);

          float* in_channel_start = input.channelStart(bid_x, ch);
          for (int i=0; i<conv._size; i++) {
            for (int j=0; j<conv._size; j++) {
              int in_x = tid_x*conv._stride + j;
              int in_y = tid_y*conv._stride + i;
              bool valid = ( in_y < input._height and in_x < input._width );
              float val = valid ? in_channel_start[(in_y) * input._width + in_x] : 0.0f;

              out_val += k_channel[i*conv._size+j] * val;
            }
          }
      }
      if (conv._with_relu)
        // write
        dst[tid_y*output._width + tid_x + k*output._width * output._height] = (out_val>0) ? out_val : 0;
      else
        // write
        dst[tid_y*output._width + tid_x + k*output._width * output._height] = out_val;
    }
  }
}

__global__ void
MaxPool2D(Tensor<float> input, Tensor<float> output) {
  // x block for each image
  // y blocks for each channel
  /*int bid_x = blockIdx.x;*/ int tid_x = threadIdx.x;
  /*int bid_y = blockIdx.y;*/ int tid_y = threadIdx.y;

  // start of each channel
  float* channel_start_src = input.channelStart(blockIdx.x, blockIdx.y);
  float* channel_start_dst = output.channelStart(blockIdx.x, blockIdx.y);

  // proceed as before
  if ( tid_x < output._width && tid_y < output._height ) {
    float lMax = -9e99;

    for (int i=0; i<2; i++) {
      for (int j=0; j<2; j++) {
        int in_x = tid_x*2 + j;
        int in_y = tid_y*2 + i;

        // this is actually always true. But it's good to keep
        // it for when we need to pad later
        bool valid = (in_x < input._width and in_y < input._height);
        float val  = valid ? channel_start_src[ in_y * input._width + in_x ] : 0.0f;
        lMax = max( lMax, val );
      }
    }

    channel_start_dst[tid_y*output._width + tid_x] = lMax;
  }
}
} // namespace Kernels


template<>
Tensor<float>& Convolution2D<float>::operator()( const Tensor<float>& input, Tensor<float>& output ) {
  assert(output._channels == _out_channels);

  dim3 blocks(input._num_images, 1, 1);
  // TODO: Make this the smallest multiple of 8 bigger than the input width
  dim3 threads(32,32,1);

  Kernels::Convolution2D<<<blocks, threads>>>(input, output, *this);
  cudaDeviceSynchronize();

  return output;
}


template<>
Tensor<float> Convolution2D<float>::operator()(const Tensor<float>& input) {
  int out_width  = 1 + ( input._width  - ( _size-1 ) - 1 ) / _stride;
  int out_height = 1 + ( input._height - ( _size-1 ) - 1 ) / _stride;

  Tensor<float> output(input._num_images, out_width, out_height, _out_channels);

  // Call the other overload
  this->operator()(input, output);
  return output;
}


template<>
Tensor<float> MaxPool2D(Tensor<float>& input) {
  assert(input._width == input._height);

  const int stride = 2;
  const int size   = 2;
  int out_width  = 1 + ( input._width  - ( size-1 ) - 1 ) / stride;
  int out_height = 1 + ( input._height - ( size-1 ) - 1 ) / stride;

  Tensor<float> output(input._num_images, out_width, out_height, input._channels);

  // launch 1 x block per image, 1 y block per channel
  dim3 blocks(input._num_images, input._channels, 1);
  // hardcoding knowledge that the input is smaller than this
  dim3 threads(16,16,1);
  Kernels::MaxPool2D<<<blocks, threads>>>(input, output);

  cudaDeviceSynchronize();
  return output;
}
