#pragma once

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

  We try this one again. Our tiles should cover the width of the entire image (i.e. we must load an entire row
  every time. This will require some looping.)

  But still, the width of the tile need to be a compile-time constant

  What would be wrong with templating the in_width of the tensor that we feed in? We can deduce the output
  width from there.... I think that will be fine!!

  First: Design a strategy for loading either the whole image or looping over the rows, depending on the size
  Second: Design some templates that trigger wider loads based on that

  I think we should use the x blocks to tile the image vertically. I.e. we always load the whole row, but not all
  of the columns. Subsequent x block should handle the rest.

  But the, what size should the shared memory be??

  TODO:
    - this is superceded by the next version. Schedule for deletion
*/
template<unsigned thread_tile, unsigned kernel_size, unsigned stride, int padding>
__global__ void Im2Col(float* __restrict__ tensor_data, float* __restrict__ im2col, const unsigned in_channels, const int in_rowsize, const unsigned in_imagesize, const unsigned out_rowsize, const unsigned out_image_width, const unsigned batch_size) {
  static_assert(kernel_size>1);
  static_assert(padding>=0);
  static_assert(thread_tile==32 or thread_tile==16 or thread_tile==8); // yes this is ugly
  static_assert(stride==1 or stride==2 or stride==4);
  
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

// new strategy: we just set the smem to be a fixed size, which we will later add the capability to shrink dynamically.
// if the input is so large that we cannot write all of the output pixels in one block, then we just load enough
// floats to compute half of the output values.
//
// x blocks should handle the vertical tiling. Maybe we get the y blocks to handle subsequent channels
//
// This won't work forever. We will need to increase this as we get the largest inputs, so we can write out a few rows at least
//
// For now, we cap each block at 8 warps
//
// We also pre-calculate the number of output rows, and pass that in as a param
//
// We wanna load fast from gmem. So we just blindly load all of the input tensor,
// and perform the logic for padding when we are loading from smem



// This is faster, but does not support padding, and we need to make sure that the shared array size can be 
// configured with templates

// TODO: WIDER LOADS FROM SMEM!!!
// TODO: stride and padding can be passed in!! We don't need to template them!! The only reason we need kernel size is for the loop unrolling, and smem size
// TODO: kick out static smem once it's been debugged!!!
//
template <unsigned kernel_size, unsigned stride, unsigned padding, int smem_size>
__global__ void Im2Col2(float* __restrict__ tensor_data, float* __restrict__ im2col, const unsigned in_channels, const int in_rowsize, const unsigned in_imagesize, const unsigned out_rowsize, const unsigned out_image_width, const unsigned batch_size, const unsigned num_outrows) {
  static_assert(kernel_size>1);
  static_assert(padding==0);
  static_assert(stride==1 or stride==2 or stride==4);


  __shared__ float prefetch[smem_size];

  // ignore the input channels. handle those with the y block
  // move down some rows based on our x block number
  //
  // TODO: the row offset calculation will FAIL if we increase the padding. Should be moved up
  //  by the same number of rows as the padding... 
  //
  float* src = tensor_data + blockIdx.x*in_rowsize*num_outrows*stride + blockIdx.y*in_imagesize + blockIdx.z*in_imagesize*in_channels;
  float* image_end = tensor_data + blockIdx.y*in_imagesize + blockIdx.z*in_imagesize*in_channels + in_imagesize;

  // now, we need to load as many floats as we can get our hands on
  //
  // sequential threads get sequential ids; spills over into next warp
  unsigned block_global_tid = blockDim.x*threadIdx.y + threadIdx.x;

  unsigned num_rows_to_load = num_outrows*stride + kernel_size - 1;

  for (int i=4*block_global_tid; i<num_rows_to_load*in_rowsize and src+i<image_end; i+=4*blockDim.x*blockDim.y) {
    *(reinterpret_cast<float4*>( prefetch + i )) = *( reinterpret_cast<float4*>( src + i ) );
  }

  __syncthreads();

  // block 0 should calculate rows 0->11, block 1 should compute rows 12->23 and block 2 should compute rows 24->35
  //                    next batch               next channel                                                next tile of the image - handled below
  float* dst = im2col + blockIdx.z*out_rowsize + blockIdx.y*kernel_size*kernel_size*out_rowsize*batch_size; // + blockIdx.x*out_image_width*num_outrows;

  const unsigned total_output_pixels = out_image_width * out_image_width;

  for (int t=block_global_tid; t<num_outrows*out_image_width and blockIdx.x*num_outrows*out_image_width + t < total_output_pixels; t+=blockDim.x*blockDim.y) {
    // we need to calculate row and column offset, both in gmem (writing back to the matrix) 
    // and smem (fetching from the tile we already loaded)
    
    // this should be the row we want in smem
    const unsigned lRow = t / out_image_width;
    const unsigned lCol = t % out_image_width;

    // note that we will have to multiply these by stride!! To get the correct row/col
    #pragma unroll
    for (int i=0; i<kernel_size; i++) {
      #pragma unroll
      for (int j=0; j<kernel_size; j++) {
        // output destinations should be consecutive! But should be offset by stride in the prefetching array
        (dst + (i*kernel_size + j)*out_rowsize*batch_size)[ (blockIdx.x*num_outrows + lRow)*out_image_width + (lCol) ] = (prefetch + lRow*in_rowsize*stride + lCol*stride )[ i*in_rowsize + j ];
      }
    }
  }
  
}

} // namespace kernels
