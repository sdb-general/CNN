#pragma once

#include "Kernels.h"

namespace Kernels{

/*
  This is just for converting the weight matrix. Might not always be necessary
*/
__global__ void ConvertConvolutionToGEMM( float* __restrict__ dst, float* __restrict__ src,
  int size, int in_channels,
  int output_row_size
) {
  for (int i=threadIdx.x; i<in_channels*size*size; i+=blockDim.x) {
    ( dst + output_row_size*blockIdx.x )[i] = ( src + in_channels*size*size*blockIdx.x )[i];
  }
}

// This name is a slight misnomer, since this is the kernel that should take in
// a normal tensor and spit out TensorGEMM.
__global__ void Convolution2DGEMM( float* __restrict__ A, float* __restrict__ B, float* __restrict__ C,
  int filter_size, int in_channels,
  int M, // out_channels
  int K, // this is just in_channels * filter_size * filter_size but we need it padded
  int output_image_size,
  int output_image_size_flat, // this is supposed to be pad(output_image_size*output_image_size,4)
  int input_width, // logical input width (square) for the padding bounds check
  int input_row_stride,   // floats between input rows: Tensor -> _width_padding, TensorGEMM -> _width
  int stride,
  int padding,
  int input_image_size_flat,
  int batch_size
) {
  // first thing will be staging into SMEM
  const unsigned BM = 128;
  const unsigned BN = 128;
  const unsigned BK = 8;
  const unsigned TM = 8;
  const unsigned TN = 8;

  // allocate space for the current blocktile in smem
  __shared__ __align__(16) float As[BM * BK];
  __shared__ __align__(16) float Bs[BK * BN];

  // thread local results in registers
  float threadResults[8*8] = {0};

  // we need two threads to per row to each load a float 4 from the A matrix
  // we assume launch bounds of 32,8,1
  // we move down 128 rows for each y block
  // we move down 16 rows per warp
  // finally,we have 2 threads per row
  const unsigned A_row = threadIdx.y * 16 + threadIdx.x / 2; // + blockIdx.y * 128
  const unsigned A_col = threadIdx.x & 1; // this needs to be modified when we move across K blocks

  const unsigned B_row = threadIdx.y;
  const unsigned B_col = 4 * threadIdx.x; // + blockIdx.x * 128

  // each thread is responsible for writing 8*8 tiles back to the output
  // and we aim to write a 128*128 tile using this block, which we turn
  // into 16*16 blocks of these 8*8 tiles. So first, we need to decide
  // what our output_tile_row and output_tile_col are. Let's flatten
  // the block-global threadId and turn it into 16*16
  // promote into block global threadId by taking threadIdx.y * blockDim.x + threadIdx.x
  const unsigned output_col_group = (threadIdx.y * blockDim.x + threadIdx.x) % 16;
  const unsigned output_row_group = (threadIdx.y * blockDim.x + threadIdx.x) / 16;

  const unsigned out_pixels = output_image_size * output_image_size;

  for (unsigned k_idx = 0; k_idx < K; k_idx += 8) {
    LoadATile(As, A, K, k_idx);

    const unsigned global_b_row = B_row + k_idx;
    const bool row_ok = global_b_row < filter_size * filter_size * in_channels;
    const unsigned in_channel = global_b_row / (filter_size * filter_size);
    const unsigned filter_idx = global_b_row % (filter_size * filter_size);
    const unsigned filter_x   = filter_idx % filter_size;
    const unsigned filter_y   = filter_idx / filter_size;

    const unsigned global_b_col = B_col + blockIdx.x * 128;
    const unsigned image_idx    = global_b_col / output_image_size_flat;

    // Tensor layout: images contiguous, channels contiguous within an image
    const float* B_plane = B + (image_idx * in_channels + in_channel) * input_image_size_flat;

    float4 tmp_b;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      const unsigned pixel_idx = (global_b_col + i) % output_image_size_flat;
      const unsigned pixel_x   = pixel_idx % output_image_size;
      const unsigned pixel_y   = pixel_idx / output_image_size;

      // padding = 0, stride = 1 for now
      const int in_x = pixel_x*stride + (int)filter_x - padding;
      const int in_y = pixel_y*stride + (int)filter_y - padding;
      const bool in_ok = in_x >= 0 && in_x < input_width
                      && in_y >= 0 && in_y < input_width;

      reinterpret_cast<float*>(&tmp_b)[i] =
        ( row_ok && pixel_idx < out_pixels && in_ok )
          ? B_plane[ in_y * input_row_stride + in_x ]
          : 0.0f;
    }
    *reinterpret_cast<float4*>(Bs + 128 * B_row + B_col) = tmp_b;
    __syncthreads();

    AccumulateTile(threadResults, As, Bs, output_row_group, output_col_group);
    __syncthreads();
  }

  // write back to C
  const unsigned ld_c = output_image_size_flat * batch_size;
  StoreCTile(threadResults, C, ld_c, output_row_group, output_col_group);
}

// Now we can write the same kernel as above, but with different routine for loading B.
// We are going to use this one for Convolutions of tensorgemm->tensorgemm
__global__ void Convolution2DGEMM_To_GEMM( float* __restrict__ A, float* __restrict__ B, float* __restrict__ C,
  int filter_size, int in_channels,
  int M, // out_channels
  int K, // this is just in_channels * filter_size * filter_size but we need it padded
  int output_image_size,
  int output_image_size_flat, // this is supposed to be pad(output_image_size*output_image_size,4)
  int input_width, // logical input width (square) for the padding bounds check
  int input_row_stride,   // floats between input rows: Tensor -> _width_padding, TensorGEMM -> _width
  int stride,
  int padding,
  int input_image_size_flat,
  int batch_size
) {
  const unsigned BM = 128;
  const unsigned BN = 128;
  const unsigned BK = 8;
  const unsigned TM = 8;
  const unsigned TN = 8;

  // allocate space for the current blocktile in smem
  __shared__ __align__(16) float As[BM * BK];
  __shared__ __align__(16) float Bs[BK * BN];

  // thread local results in registers
  float threadResults[8*8] = {0};

  // we need two threads to per row to each load a float 4 from the A matrix
  // we assume launch bounds of 32,8,1
  // we move down 128 rows for each y block
  // we move down 16 rows per warp
  // finally,we have 2 threads per row
  const unsigned A_row = threadIdx.y * 16 + threadIdx.x / 2; // + blockIdx.y * 128
  const unsigned A_col = threadIdx.x & 1; // this needs to be modified when we move across K blocks

  const unsigned B_row = threadIdx.y;
  const unsigned B_col = 4 * threadIdx.x; // + blockIdx.x * 128

  // each thread is responsible for writing 8*8 tiles back to the output
  // and we aim to write a 128*128 tile using this block, which we turn
  // into 16*16 blocks of these 8*8 tiles. So first, we need to decide
  // what our output_tile_row and output_tile_col are. Let's flatten
  // the block-global threadId and turn it into 16*16
  // promote into block global threadId by taking threadIdx.y * blockDim.x + threadIdx.x
  const unsigned output_col_group = (threadIdx.y * blockDim.x + threadIdx.x) % 16;
  const unsigned output_row_group = (threadIdx.y * blockDim.x + threadIdx.x) / 16;

  // TensorGEMM input: (image n, channel c, y, x) lives at
  //   B[c * ld_b + n * input_image_size_flat + y * input_image_size + x]
  const unsigned ld_b = input_image_size_flat * batch_size; // stride between channels of same image
  const unsigned out_pixels = output_image_size * output_image_size;

  for (unsigned k_idx = 0; k_idx < K; k_idx += 8) {
    LoadATile(As, A, K, k_idx);
    
    // logical B row -> (in_channel, filter_y, filter_x). Depends only on k, not on i.
    const unsigned global_b_row = B_row + k_idx;
    const bool row_ok = global_b_row < filter_size * filter_size * in_channels;
    const unsigned in_channel = global_b_row / (filter_size * filter_size);
    const unsigned filter_idx = global_b_row % (filter_size * filter_size);
    const unsigned filter_x   = filter_idx % filter_size;
    const unsigned filter_y   = filter_idx / filter_size;

    // logical B column -> output pixel. global_b_col and output_image_size_flat are
    // both multiples of 4, so all 4 columns this thread loads are in the same image.
    const unsigned global_b_col = B_col + blockIdx.x * BN;
    const unsigned image_idx    = global_b_col / output_image_size_flat;

    // start of this (channel, image) plane in the TensorGEMM
    const float* B_plane = B + in_channel * ld_b + image_idx * input_image_size_flat;

    float4 tmp_b;

    #pragma unroll
    for (int i = 0; i < 4; i++) {
      const unsigned pixel_idx = (global_b_col + i) % output_image_size_flat;
      const unsigned pixel_x   = pixel_idx % output_image_size;
      const unsigned pixel_y   = pixel_idx / output_image_size;

      // padding = 0, stride = 1 for now
      const int in_x = pixel_x*stride + (int)filter_x - padding;
      const int in_y = pixel_y*stride + (int)filter_y - padding;
      const bool in_ok = in_x >= 0 && in_x < input_width
                      && in_y >= 0 && in_y < input_width;

      reinterpret_cast<float*>(&tmp_b)[i] =
        ( row_ok && pixel_idx < out_pixels && in_ok )
          ? B_plane[ in_y * input_row_stride + in_x ]
          : 0.0f;
    }
    *reinterpret_cast<float4*>(Bs + 128 * B_row + B_col) = tmp_b;
    __syncthreads();

    AccumulateTile(threadResults, As, Bs, output_row_group, output_col_group);
    __syncthreads();
  }

  const unsigned ld_c = output_image_size_flat * batch_size;
  StoreCTile(threadResults, C, ld_c, output_row_group, output_col_group);
}

} // namespace Kernels
