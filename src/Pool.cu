#include "Pool.h"
#include "Tensor.h"

namespace Kernels {

/*
Should probably try and cache the argmaxes!
*/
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
        // stride is baked in here with the *2 factor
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

// overload, cache the argmaxes. Only should be used for training
__global__ void
MaxPool2D(Tensor<float> input, Tensor<float> output, Tensor<float> argmaxes) {
  // x block for each image
  // y blocks for each channel
  /*int bid_x = blockIdx.x;*/ int tid_x = threadIdx.x;
  /*int bid_y = blockIdx.y;*/ int tid_y = threadIdx.y;

  // start of each channel
  float* channel_start_src = input.channelStart(blockIdx.x, blockIdx.y);
  float* channel_start_dst = output.channelStart(blockIdx.x, blockIdx.y);
  float* argmax_ptr        = argmaxes.channelStart(blockIdx.x, blockIdx.y);

  // proceed as before
  if ( tid_x < output._width && tid_y < output._height ) {
    float lMax = -9e99;
    int in_x_out{0}, in_y_out{0};

    for (int i=0; i<2; i++) {
      for (int j=0; j<2; j++) {
        // stride is baked in here with the *2 factor
        int in_x = tid_x*2 + j;
        int in_y = tid_y*2 + i;

        // this is actually always true. But it's good to keep
        // it for when we need to pad later
        bool valid = (in_x < input._width and in_y < input._height);
        float val  = valid ? channel_start_src[ in_y * input._width + in_x ] : 0.0f;
        if ( val>lMax ) {
          lMax     = max( lMax, val );
          in_x_out = in_x;
          in_y_out = in_y;
        }
      }
    }

    channel_start_dst[tid_y*output._width + tid_x] = lMax;
    argmax_ptr[in_y_out*input._width+in_x_out] = 1.0;
  }
}

__global__ void
MaxPool2DLoss(Tensor<float> original_input, Tensor<float> output_losses, Tensor<float> pass_back, Tensor<float> argmaxes) {
  // x block for each image
  // y blocks for each channel
  /*int bid_x = blockIdx.x;*/ int tid_x = threadIdx.x;
  /*int bid_y = blockIdx.y;*/ int tid_y = threadIdx.y;

  // start of each channel
  float* original_input_ptr = original_input.channelStart(blockIdx.x, blockIdx.y);
  float* output_losses_ptr  = output_losses.channelStart(blockIdx.x, blockIdx.y);
  float* pass_back_ptr      = pass_back.channelStart(blockIdx.x, blockIdx.y);
  float* argmax_ptr         = argmaxes.channelStart(blockIdx.x, blockIdx.y);

  if ( tid_x < output_losses._width && tid_y < output_losses._height ) {
    for (int i=0; i<2; i++) {
      for (int j=0; j<2; j++) {
        int in_x = tid_x*2 + j;
        int in_y = tid_y*2 + i;

        // note we load 1 value from the output_losses ptr, and 4 from argmax pointer
        pass_back_ptr[ in_y*pass_back._width + in_x ] = argmax_ptr[in_y*pass_back._width + in_x] * output_losses_ptr[tid_y*output_losses._width + tid_x];
      }
    }

  }
}
} // namespace Kernels



template<>
Tensor<float> MaxPool2D(Tensor<float>& input) {
  assert(input._width == input._height);
  assert(!input._pad);

  const int stride = 2;
  const int size   = 2;
  int out_width  = 1 + ( input._width  - ( size-1 ) - 1 ) / stride;
  int out_height = 1 + ( input._height - ( size-1 ) - 1 ) / stride;

  Tensor<float> output(input._num_images, out_width, out_height, input._channels, true, input._pad);

  // launch 1 x block per image, 1 y block per channel
  dim3 blocks(input._num_images, input._channels, 1);
  // hardcoding knowledge that the input is smaller than this
  dim3 threads(16,16,1);
  Kernels::MaxPool2D<<<blocks, threads>>>(input, output);

  cudaDeviceSynchronize();
  return output;
}

template<>
Tensor<float> MaxPool2D(Tensor<float>& input, Tensor<float>& argmaxes) {
  assert(input._width == input._height);
  assert(!input._pad);

  const int stride = 2;
  const int size   = 2;
  int out_width  = 1 + ( input._width  - ( size-1 ) - 1 ) / stride;
  int out_height = 1 + ( input._height - ( size-1 ) - 1 ) / stride;

  Tensor<float> output(input._num_images, out_width, out_height, input._channels, true, input._pad);

  // launch 1 x block per image, 1 y block per channel
  dim3 blocks(input._num_images, input._channels, 1);
  // hardcoding knowledge that the input is smaller than this
  dim3 threads(16,16,1);
  Kernels::MaxPool2D<<<blocks, threads>>>(input, output, argmaxes);

  cudaDeviceSynchronize();
  return output;
}

template<>
Tensor<float> MaxPool2DLoss(Tensor<float>& input, Tensor<float>& out_loss, Tensor<float>& argmaxes) {
  Tensor<float> passback = input.Like();

  // call the kernel
  dim3 blocks(input._num_images, input._channels, 1);
  dim3 threads(32,32,1);
  Kernels::MaxPool2DLoss<<<blocks, threads>>>( input, out_loss, passback, argmaxes );
  cudaDeviceSynchronize();

  return passback;
}
