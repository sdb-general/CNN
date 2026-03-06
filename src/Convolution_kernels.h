#pragma once
#include <iostream>

namespace Kernels {

/*
  The params should be as follows:
    - tensor_data - self explanatory
    - im2col - the eventual matrix representation of this tensor
    - in_channels - self explanatory
    - in_rowsize - this is the number of columns in the input image
    - in_imagesize - this is the offset between the first pixels of subsequent channels. Takes into account the
        padding that might be present a the end of an image
    - out_rowsize - this is trickier. That should be (out_image_width)^2, since this will be the number of 
        columns present in our im2col matrix
    - out_image_width - this should be the intended width of each channel after it has gone through convolution.

  What about the template params?
    - thread_tile - how many columns of the output image we write
    - kernel_size - self explanatory
    - stride - self explanatory
    - padding - self explanatory

  The duty is on the caller to make sure the ints are all set correctly...

  Remember - we've re-oriented this new array so that each row represents an input channel
    and each column represents subsequent images

    | all pixels of image 0, channel 0 | all pixels of image 1 channel 0 | all pixels of image 2 channel 0 | ...
    | all pixels of image 0, channel 1 | all pixels of image 1 channel 1 | all pixels of image 2 channel 1 | ...
    | all pixels of image 0, channel 2 | all pixels of image 1 channel 2 | all pixels of image 2 channel 2 | ...

  This is pretty wasteful in a lot of cases, especially for stride > 1.
  The reason being, is if we just slightly run over one warp's width (i.e. the output size is 33) then
  we ask for a whole extra block, which sucks.

  Let's say then we are writing 33*33*in_channels values. For in_channels==6 this makes 6534. We can easily handle this
  with one block. Sure, it uses a lot of shared memory, but nowhere near the max.

  General idea: flatten the threads of the block to match all of the output columns. Then write each channel with a loop.
  For the example of 33*33, then we consume only one extra warp, as opposed to a whole extra block.

  Then, when do we switch over to using two blocks in the x direction?
*/
template<unsigned thread_tile, unsigned kernel_size, unsigned stride, int padding>
__global__ void Im2Col(float* __restrict__ tensor_data, float* __restrict__ im2col, const unsigned in_channels, const int in_rowsize, const unsigned in_imagesize, const unsigned out_rowsize, const unsigned out_image_width, const unsigned batch_size) {
  static_assert(kernel_size>1);
  static_assert(padding>=0);
  static_assert(thread_tile==32 or thread_tile==16 or thread_tile==8); // yes this is ugly
  
  const unsigned tile_size = thread_tile*stride + kernel_size - 1;
  const unsigned tid_x     = blockIdx.x*blockDim.x+threadIdx.x;
  const unsigned tid_y     = blockIdx.y*blockDim.y+threadIdx.y;
  static_assert(tile_size*tile_size < 6144); // arbitrary

  __shared__ float prefetch[tile_size*tile_size];
  // For the first try, let's just gather to smem and scatter to gmem immediately
  // Later, we can try gathering a tile into smem and then dumping that at once

  for (int in_ch=0; in_ch<in_channels; in_ch++) {
    // offset should be blockIdx.x*thread_tile*stride + blockIdx.y*tile_size*in_rows
    // float* src = tensor_data + blockIdx.x*thread_tile*stride + blockIdx.y*thread_tile*in_rowsize*stride + in_ch*in_imagesize + blockIdx.z*in_imagesize*in_channels;
    float* src = tensor_data + ((int)(blockIdx.x*thread_tile*stride)) + ((int)(blockIdx.y*thread_tile*stride))*in_rowsize + in_ch*in_imagesize + blockIdx.z*in_imagesize*in_channels;
    float* dst = im2col + blockIdx.z*out_rowsize + in_ch*kernel_size*kernel_size*out_rowsize*batch_size;

    for (int i=threadIdx.y; i<tile_size; i+=blockDim.y) {
      for (int j=threadIdx.x; j<tile_size; j+=blockDim.x) {
        // Different path to suppress annoying warning about comparing uint with zero
        if constexpr(padding==0) {
          prefetch[ i*tile_size + j ] = ( blockIdx.x*thread_tile*stride + j < in_rowsize ) and ( blockIdx.y*thread_tile*stride + i < in_rowsize ) ?
                                        src[i*in_rowsize + j] : 0.0f;
        }
        else {
          // prefetch[ i*tile_size + j ] = ( blockIdx.x*thread_tile + j < in_rowsize ) and ( blockIdx.y*thread_tile + i < in_rowsize ) ?
          prefetch[ i*tile_size + j ] = ( (blockIdx.x*thread_tile*stride + j) >= padding )             and ( (blockIdx.y*thread_tile*stride + i) >= padding )             and
                                        ( (blockIdx.x*thread_tile*stride + j) < in_rowsize + padding ) and ( (blockIdx.y*thread_tile*stride + i) < in_rowsize + padding ) ?
                                        src[(i-padding)*in_rowsize + (j-padding)] : 0.0f;
        }
      }
    }

    __syncthreads();

    // calculate the output memory location. Note, the subsequent y block should be 63 times further
    // I think column should be blockIdx.x*blockDim.x+threadIdx.x + blockIdx.y*blockDim.y+threadIdx.y*out_image_width
    if (tid_y < out_image_width and tid_x < out_image_width) {
      #pragma unroll
      for (int i=0; i<kernel_size; i++) {
        #pragma unroll
        for (int j=0; j<kernel_size; j++) {
          // Firstly, we need to move down (kernel_size)^2 rows per channel
          // Next, we need to move tid_y*out_image_width cols across
          // Finally, an extra tid_x cols across
          // each iteration, we need to move one row down
          // We should move down (kernel_size)^2 rows for in channels, and move across out_image_width^2 rows for each new z block
          (dst + (i*kernel_size + j)*out_rowsize*batch_size)[ tid_y*out_image_width + tid_x ] =
            prefetch[ (threadIdx.y*stride + i)*tile_size + threadIdx.x*stride + j ];
        } // kernel loop
      } // kernel loop
    } // if we should write
    __syncthreads();
  } // channel loop
}

} // namespace kernels
