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

  The duty is on the caller to make sure the ints are all set correctly...

*/
template<unsigned thread_tile, unsigned kernel_size, unsigned stride>
__global__ void Im2Col(float* __restrict__ tensor_data, float* __restrict__ im2col, const unsigned in_channels, const unsigned in_rowsize, const unsigned in_imagesize, const unsigned out_rowsize, const unsigned out_image_width) {
  static_assert(kernel_size>1);
  static_assert(thread_tile==32 or thread_tile==16 or thread_tile==8); // yes this is ugly
  static_assert(stride==1); // not ready for more than this yet
  
  const unsigned tile_size = thread_tile + kernel_size - 1;
  const unsigned tid_x = blockIdx.x*blockDim.x+threadIdx.x;
  const unsigned tid_y = blockIdx.y*blockDim.y+threadIdx.y;

  __shared__ float prefetch[tile_size*tile_size];
  // For the first try, let's just gather to smem and scatter to gmem immediately
  // Later, we can try gathering a tile into smem and then dumping that at once
  // __shared__ float output[tile_size*kernel_size*kernel_size];

  for (int in_ch=0; in_ch<in_channels; in_ch++) {
    // offset should be blockIdx.x*tile_size + blockIdx.y*tile_size*in_rows
    float* src = tensor_data + blockIdx.x*tile_size + blockIdx.y*tile_size*in_rowsize + in_ch*in_imagesize + blockIdx.z*in_imagesize*in_channels;

    for (int i=threadIdx.y; i<tile_size; i+=blockDim.y) {
      for (int j=threadIdx.x; j<tile_size; j+=blockDim.x) {
        // TODO: padding comes here
        prefetch[ i*tile_size + j ] = ( blockIdx.x*tile_size + j < in_rowsize ) and ( blockIdx.y*tile_size + i < in_rowsize ) ?
                                      src[i*in_rowsize + j] :
                                      0.0;
      }
    }

    __syncthreads();

    // calculate the output memory location. Note, the subsequent y block should be 63 times further
    // I think column should be blockIdx.x*blockDim.x+threadIdx.x + blockIdx.y*blockDim.y+threadIdx.y*out_image_width
    // TODO: insert factors of stride into the location calculation

    if (tid_y*out_image_width + tid_x < out_image_width) {
      #pragma unroll
      for (int i=0; i<kernel_size; i++) {
        #pragma unroll
        for (int j=0; j<kernel_size; j++) {
          if (kernel_size*kernel_size*out_rowsize*(in_ch + in_channels*blockIdx.z) + (i*kernel_size + j)*out_rowsize + tid_y*out_image_width + tid_x == 5*3970)
            printf("Printing to output location 5*3970 from thread %d %d %d, block %d %d %d. i=%d, j=%d. We're writing in value %f from position %d in the prefetch array\n", threadIdx.x, threadIdx.y, threadIdx.z, blockIdx.x, blockIdx.y, blockIdx.z, i, j, prefetch[ (threadIdx.y + i)*tile_size + threadIdx.x + j ], (threadIdx.y + i)*tile_size + threadIdx.x + j);
          // Firstly, we need to move down 25 rows per channel
          // Next, we need to move tid_y*out_image_width cols across
          // Finally, an extra tid_x cols across
          // each iteration, we need to move one row down
          //        this part is that so we move 25 rows down for in channels, and we move a whole matrix down for next batch
          (im2col + kernel_size*kernel_size*out_rowsize*(in_ch + in_channels*blockIdx.z) + (i*kernel_size + j)*out_rowsize)[ tid_y*out_image_width + tid_x ] =
            prefetch[ (threadIdx.y + i)*tile_size + threadIdx.x + j ];
        } // kernel loop
      } // kernel loop
    } // if we should write
    __syncthreads();
  } // channel loop


}

} // namespace kernels
