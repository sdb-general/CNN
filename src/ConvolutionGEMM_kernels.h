#pragma once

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

// 128 is hardcoded since that's the size of the blocktile
__device__ __forceinline__ void
LoadATile(
  float (&As)[128*8],
  const float* __restrict__ A,
  unsigned K, unsigned k_idx
) {
  const unsigned A_row = threadIdx.y * 16 + threadIdx.x / 2; // + blockIdx.y * 128
  const unsigned A_col = threadIdx.x & 1; // this needs to be modified when we move across K blocks
  
  // load A. this is more straightforward
  // move down A_row number of rows. We move across 8 per k index, and finally A_col is 0 or 1.
  const float4* tmp = reinterpret_cast<const float4*>(A + K*(A_row + blockIdx.y * 128 ) + k_idx + 4*A_col);
  // now write into As. our smem rows are 128 wide
  As[ A_row + 128*(A_col*4 + 0) ] = tmp->x;
  As[ A_row + 128*(A_col*4 + 1) ] = tmp->y;
  As[ A_row + 128*(A_col*4 + 2) ] = tmp->z;
  As[ A_row + 128*(A_col*4 + 3) ] = tmp->w;
}

__device__ __forceinline__ void
AccumulateTile(
  float (&threadResults)[8*8],
  const float (&As)[128 * 8],
  const float (&Bs)[128 * 8],
  unsigned output_row_group, unsigned output_col_group
) {
  float regA[8] = {0};
  float regB[8] = {0};

  #pragma unroll
  for (unsigned outer_idx=0; outer_idx<8; outer_idx++) {
    #pragma unroll
    for (unsigned idx=0; idx<8; idx++) {
      regA[idx] = As[ 8*output_row_group + 128 * outer_idx + idx ];
      regB[idx] = Bs[ 8*output_col_group + 128 * outer_idx + idx ];
    }

    #pragma unroll
    for (unsigned idy=0; idy<8; idy++) {
      #pragma unroll
      for (unsigned idx=0; idx<8; idx++) {
        threadResults[ 8*idy + idx ] += regA[idy] * regB[idx];
      }
    }

  }
}

__device__ __forceinline__ void
StoreCTile(
  float (&threadResults)[8*8],
  float* __restrict__ C,
  const unsigned ld_c, // row stride - how many floats per row of the C matrix?
  const unsigned output_row_group,
  const unsigned output_col_group
) {
  // Reminder - each block writes 128*128 back to C. So we need
  // to move down blockIdx.y * 128 rows, and move along 
  // blockIdx.x cols. output_row_group pertains to this thread's
  // position within the block, i.e. each thread is writing
  // an 8*8 tile back to C, and we need to move across/down
  // accordingly.
  float* C_thread = C
    + ( blockIdx.y * 128 + output_row_group * 8 ) * ld_c
    +   blockIdx.x * 128 + output_col_group * 8;

  #pragma unroll
  for (unsigned idy = 0; idy < 8; idy++) {
    #pragma unroll
    for (unsigned idx = 0; idx < 8; idx += 4) {
      *reinterpret_cast<float4*>( C_thread + idy * ld_c + idx ) = make_float4(
        threadResults[ 8*idy + idx + 0 ],
        threadResults[ 8*idy + idx + 1 ],
        threadResults[ 8*idy + idx + 2 ],
        threadResults[ 8*idy + idx + 3 ]
      );
    }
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
  int input_image_size,
  int input_image_size_flat,
  int batch_size
) {
  // first thing will be staging into SMEM
  const unsigned BM = 128;
  const unsigned BN = 128;
  const unsigned BK = 8;
  const unsigned TM = 8;
  const unsigned TN = 8;

  const unsigned padding = 0;
  const unsigned stride = 1;

  // allocate space for the current blocktile in smem
  __shared__ __align__(16) float As[BM * BK];
  __shared__ __align__(16) float Bs[BK * BN];

  // thread local results in registers
  float threadResults[8*8] = {0};
  float regA[8] = {0};
  float regB[8] = {0};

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

  // outer loop over K
  for (unsigned k_idx = 0; k_idx < K; k_idx += 8) {
    LoadATile(As, A, K, k_idx);
   
    // next do B
    const unsigned global_b_col = B_col + blockIdx.x * 128; // this is the output pixel (within flattened 2d image)

    // which image do we care about?
    const unsigned image_idx = global_b_col / ( output_image_size_flat );
    float4 tmp_b;

    for (int i=0; i<4; i++) {
      // modulo output_image_size * output_image_size. this makes an idx
      // within the flattened 2d image
      unsigned pixel_idx = (global_b_col + i) % ( output_image_size_flat );

      // now we need an x and a y coord
      unsigned pixel_x = pixel_idx % output_image_size;
      unsigned pixel_y = pixel_idx / output_image_size;

      // so, we have the x,y coords of the output pixel we care about
      // next, we need to manipulate our current row down the K dimension
      // to figure out which part of the convolution we are interested in
      const unsigned global_b_row = threadIdx.y + k_idx;
      const bool row_ok = global_b_row < filter_size * filter_size * in_channels;

      // which input channel do we care about?
      const unsigned in_channel = global_b_row / (filter_size * filter_size);

      // x,y coords of filter
      const unsigned filter_idx = global_b_row % (filter_size * filter_size);
      const unsigned filter_x = filter_idx % filter_size;
      const unsigned filter_y = filter_idx / filter_size;
      const unsigned out_pixels = output_image_size * output_image_size;

      // so, now we have the output pixel we care about, and which part of the
      // convolution we need. with padding fixed to 0, and stride fixed to 1,
      // it's simple to work out where we need to look
      // we will need to subtract padding from these later, so they
      // can't be unsigned
      const int in_x = pixel_x + filter_x;
      const int in_y = pixel_y + filter_y;

      // write into tmp_b
      reinterpret_cast<float*>(&tmp_b)[i] =
        ( row_ok && pixel_idx < out_pixels ) ?
        B[image_idx * input_image_size_flat * in_channels +
          in_channel * input_image_size_flat +
          in_y * input_image_size + in_x
        ]
        : 0.0f;
    }
    // write into Bs
    *reinterpret_cast<float4*>(Bs + 128 * B_row + B_col) = tmp_b;
    __syncthreads();

    AccumulateTile(threadResults, As, Bs, output_row_group, output_col_group);

    __syncthreads();
  }
  // write back to C
  const unsigned ld_c = output_image_size_flat * batch_size;
  StoreCTile(threadResults, C, ld_c, output_row_group, output_col_group);
}

} // namespace Kernels
