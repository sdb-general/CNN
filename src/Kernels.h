#pragma once

namespace Kernels{

// harcoding 128 since we designed this for writing 128*128 tiles per block back to main memory
// This kernel loads a 8*8 block per thread from main memory into shared memeory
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

// template params indicate:
// A_LD - how many rows from logical A matrix to load. Shape is A_LD * 8
// B_LD - ditto for columns. Shape is 8 * B_LD
template <unsigned A_LD, unsigned B_LD, unsigned BK = 8>
__device__ __forceinline__ void
AccumulateTile(
  float (&threadResults)[8*8],
  const float (&As)[A_LD * BK],
  const float (&Bs)[B_LD * BK],
  unsigned output_row_group, unsigned output_col_group
) {
  float regA[8] = {0};
  float regB[8] = {0};

  #pragma unroll
  for (unsigned outer_idx=0; outer_idx<8; outer_idx++) {
    #pragma unroll
    for (unsigned idx=0; idx<8; idx++) {
      regA[idx] = As[ 8*output_row_group + A_LD * outer_idx + idx ];
      regB[idx] = Bs[ 8*output_col_group + B_LD * outer_idx + idx ];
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

// Warning - hardcoded assumptions of writing 128*128 tile per block
// back to the output matrix
template <bool with_relu, bool with_bias=false>
__device__ __forceinline__ void
StoreCTile(
  float (&threadResults)[8*8],
  float* __restrict__ C,
  const unsigned ld_c, // row stride - how many floats per row of the C matrix?
  const unsigned output_row_group,
  const unsigned output_col_group,
  const float* __restrict__ bias = nullptr, // one per row of C, padded to cover every 128-row tile
  const unsigned slot            = 1,       // columns per image, (pad(width^2, 4))
  const unsigned real_pixels     = 1        // real cols per image (width^2)
) {
  // Reminder - each block writes 128*128 back to C. So we need
  // to move down blockIdx.y * 128 rows, and move along 
  // blockIdx.x cols. output_row_group pertains to this thread's
  // position within the block, i.e. each thread is writing
  // an 8*8 tile back to C, and we need to move across/down
  // accordingly.
  const unsigned row0 = blockIdx.y * 128 + output_row_group * 8;
  const unsigned col0 = blockIdx.x * 128 + output_col_group * 8;
  float* C_thread = C + row0 * ld_c + col0;

  if constexpr (with_bias) {
    // this thread's 8 rows start on a multiple of 8, so two aligned float4 loads
    const float4 b_lo = *reinterpret_cast<const float4*>( bias + row0     );
    const float4 b_hi = *reinterpret_cast<const float4*>( bias + row0 + 4 );
    const float  b[8] = { b_lo.x, b_lo.y, b_lo.z, b_lo.w, b_hi.x, b_hi.y, b_hi.z, b_hi.w };

    // only real pixels get the bias, so the padded slots stay exactly zero
    bool real[8];
    #pragma unroll
    for (unsigned idx = 0; idx < 8; idx++)
      real[idx] = ( (col0 + idx) % slot ) < real_pixels;

    #pragma unroll
    for (unsigned idy = 0; idy < 8; idy++) {
      #pragma unroll
      for (unsigned idx = 0; idx < 8; idx++)
        threadResults[ 8*idy + idx ] += real[idx] ? b[idy] : 0.0f;
    }
  }


  if constexpr (with_relu) {
    #pragma unroll
    for (unsigned i=0; i<8*8; i++)
      threadResults[i] = fmaxf( threadResults[i], 0.0f );
  }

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

}
