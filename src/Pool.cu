#include "Pool.h"
#include "Tensor.h"
#include "TensorGEMM.h"

namespace Kernels {

// This one does not work for overlapping windows, since the losses
// get overwritten incorrectly
__global__ void
MaxPool2D(Tensor input, Tensor output) {
  // x block for each image
  // y block for each channel
  const float* src = input.channelStart(blockIdx.x, blockIdx.y);
  float*       dst = output.channelStart(blockIdx.x, blockIdx.y);

  const int in_stride  = input._pad  ? input._width_padding  : input._width;
  const int out_stride = output._pad ? output._width_padding : output._width;

  for (int i = threadIdx.x; i < output._width * output._height; i += blockDim.x) {
    const int out_y = i / output._width;
    const int out_x = i % output._width;

    const float* window = src + 2 * out_y * in_stride + 2 * out_x;

    float m = window[0];
    for (int dy = 0; dy < 3; dy++)
      for (int dx = 0; dx < 3; dx++)
        m = max(m, window[dy * in_stride + dx]);

    dst[out_y * out_stride + out_x] = m;
  }
}

// This one does not work for overlapping windows, since the losses
// get overwritten incorrectly
// overload, cache the argmaxes. Only should be used for training
__global__ void
MaxPool2D(Tensor input, Tensor output, Tensor argmaxes) {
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

// This one does not work for overlapping windows, since the losses
// get overwritten incorrectly
__global__ void
MaxPool2DLoss(Tensor original_input, Tensor output_losses, Tensor pass_back, Tensor argmaxes) {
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

// Aim is to write 4*4 pixels to the output
// Launch with 8 warps
// Beware: hardcoded stride of 2 and pool size of 3
__global__ void
MaxPool2DGEMM(const float* __restrict__ in, float* __restrict__ out,
  int in_w, int image_size_in,
  int out_w, int image_size_out, int num_images) {
  const int tile_size = 4; // we want to write 4*4 pixels to the output

  // we use these to get the distance between channels in
  // the input/output tensors
  const int ld_in  = image_size_in  * num_images;
  const int ld_out = image_size_out * num_images;

  // output col. each thread writes 4 pixels to the output, so calculate global
  // x thread and move along 4 pixels per thread.
  const int out_col = ( blockIdx.x * blockDim.x + threadIdx.x ) * tile_size;
  // ditto output row
  const int out_row = ( blockIdx.y * blockDim.y + threadIdx.y ) * tile_size;

  // identify image. divide output row by total output image size
  const int image = out_col / image_size_out;
  // similar for col
  const int pixel = out_col % image_size_out;

  // pre-compute whether we have landed in the padded region of the tensor.
  // note that it is a flat array: the geometry is the same as we move down
  // (i.e.) cover the subsequent channels. Remember: subsequent rows in this
  // tensor store the subsequent channels.
  int offset[tile_size]; bool valid[tile_size];
  // c stands for tile col
  for (int c=0; c<tile_size; c++) {
    // images are padded to have lengths divisible by 4; check we are not
    // within the trailing region
    valid[c] = pixel + c < out_w * out_w;

    const int p = valid[c] ? pixel + c : 0;

    // offset[c] now contains the start of c's 3*3 window.
    // if we are looking at a legit pixel (i.e. not padding)
    // then the value is nonzero
    //
    // The arthimetic is as follows: 2*(p/out_w) gives the
    // row we want to start from (note hardcoded stride of 2).
    // We are dividing because we wanna see how many lots of
    // out_w we've already moved along. Then the row calculation
    // is analagous: we do % beause we want to see where we are
    // within the out_w
    offset[c] = 2*(p / out_w) * in_w + 2 * ( p % out_w );
  }

  // r: loop over each row of the output tile. handle one
  // channel at a time. That's why we move down a whole row
  // each time.
  for (int r=0; r<tile_size; r++) {
    // start of current channel in current image
    const float* src = in + (out_row + r) * ld_in + image * image_size_in;
    float results[tile_size]; // array to store the results for one row
    for (int c=0; c<tile_size; c++) {
      float m = src[offset[c]];

      for (int dy=0; dy<3; dy++)
        for (int dx=0; dx<3; dx++)
          m = max(m, src[offset[c] + dy * in_w + dx]);

      // store result
      results[c] = valid[c] ? m : 0.0f;
      
    }

    // before we move onto next output row, write out results
    // ld_out is the length of a row in the output tensor, i.e.
    // all of the images of one channel. 
    *reinterpret_cast<float4*>( out + (out_row + r) * ld_out + out_col) =
      make_float4(results[0], results[1], results[2], results[3]);
  }
}

} // namespace Kernels

Tensor MaxPool2D(Tensor& input) {
  const int stride = 2;
  const int size   = 3;

  assert(input._width == input._height);
  assert(input._width >= size);

  int out_width  = 1 + ( input._width  - ( size-1 ) - 1 ) / stride;
  int out_height = 1 + ( input._height - ( size-1 ) - 1 ) / stride;

  Tensor output(input._num_images, out_width, out_height, input._channels, true, input._pad, input._pad_size);

  // launch 1 x block per image, 1 y block per channel
  dim3 blocks(input._num_images, input._channels, 1);
  dim3 threads(256,1,1);
  Kernels::MaxPool2D<<<blocks, threads>>>(input, output);

  cudaDeviceSynchronize();
  return output;
}

Tensor MaxPool2D(Tensor& input, Tensor& argmaxes) {
  assert(input._width == input._height);
  assert(!input._pad);

  const int stride = 2;
  const int size   = 2;
  int out_width  = 1 + ( input._width  - ( size-1 ) - 1 ) / stride;
  int out_height = 1 + ( input._height - ( size-1 ) - 1 ) / stride;

  Tensor output(input._num_images, out_width, out_height, input._channels, true, input._pad);

  // launch 1 x block per image, 1 y block per channel
  dim3 blocks(input._num_images, input._channels, 1);
  // hardcoding knowledge that the input is smaller than this
  dim3 threads(16,16,1);
  Kernels::MaxPool2D<<<blocks, threads>>>(input, output, argmaxes);

  cudaDeviceSynchronize();
  return output;
}

Tensor MaxPool2DLoss(Tensor& input, Tensor& out_loss, Tensor& argmaxes) {
  Tensor passback = input.Like();

  // call the kernel
  dim3 blocks(input._num_images, input._channels, 1);
  dim3 threads(32,32,1);
  Kernels::MaxPool2DLoss<<<blocks, threads>>>( input, out_loss, passback, argmaxes );
  cudaDeviceSynchronize();

  return passback;
}


// we only need it to be stride 2 and size 3
void MaxPool2D(TensorGEMM& input, TensorGEMM& output) {
  const int size   = 3;
  const int stride = 2;

  // Buffers exist and are separate (the kernel will use __restrict__)
  assert(input._dev_data && output._dev_data);
  assert(input._dev_data != output._dev_data);

  // Pooling only changes the spatial size
  assert(input._num_images == output._num_images);
  assert(input._channels   == output._channels);

  // The window fits, and the caller sized the output correctly
  assert(input._width >= size);
  assert(output._width == 1 + (input._width - size) / stride);

  // Output is a whole number of 128-column tiles
  assert((output._image_size * output._num_images) % 128 == 0);

  // each thread writes 4*4 pixels to the output. we launch with
  // 32,8,1 as is my style.
  // the width of the tensor is output._image_size * output._num_images,
  // and since each x thread is writing 128 images back, we divide by 128 (32*4=128)
  //
  // The height of the tensor is the number of channels, and this time
  // each of the y threads are writing 8*4 = 32 threads
  dim3 blocks(output._image_size * output._num_images / 128,
    PadToBoundary(output._channels,32)/32,
    1
  );
  dim3 threads(32,8,1);
  Kernels::MaxPool2DGEMM<<<blocks, threads>>>(
    input._dev_data,    // in
    output._dev_data,   // out
    input._width,       // in_w
    input._image_size,  // image_size_in
    output._width,      // out_w
    output._image_size, // image_size_out
    input._num_images   // num_images
  );
  cudaDeviceSynchronize();
}
