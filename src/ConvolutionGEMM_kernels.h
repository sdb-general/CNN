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
template <unsigned filter_size, bool with_relu=false>
__global__ void Convolution2DGEMM(
  float* __restrict__ A,
  float* __restrict__ B, 
  float* __restrict__ C,
  const float* __restrict__ bias,   // _M floats, padding zeroed
  int in_channels,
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
  // const unsigned TM = 8;
  // const unsigned TN = 8;

  // allocate space for the current blocktile in smem
  __shared__ __align__(16) float As[BM * BK];
  __shared__ __align__(16) float Bs[BK * BN];

  // thread local results in registers
  float threadResults[8*8] = {0};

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

    AccumulateTile<128, 128>(threadResults, As, Bs, output_row_group, output_col_group);
    __syncthreads();
  }

  // write back to C
  const unsigned ld_c = output_image_size_flat * batch_size;
  StoreCTile<with_relu, true>(threadResults, C, ld_c, output_row_group, output_col_group,
    bias, output_image_size_flat, output_image_size * output_image_size // bias stuff
  );
}

// Now we can write the same kernel as above, but with different routine for loading B.
// We are going to use this one for Convolutions of tensorgemm->tensorgemm
template <unsigned filter_size, bool with_relu=false>
__global__ void Convolution2DGEMM_To_GEMM(
  float* __restrict__ A,
  float* __restrict__ B,
  float* __restrict__ C,
  const float* __restrict__ bias,   // _M floats, padding zeroed
  int in_channels,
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
  // const unsigned TM = 8;
  // const unsigned TN = 8;

  // allocate space for the current blocktile in smem
  __shared__ __align__(16) float As[BM * BK];
  __shared__ __align__(16) float Bs[BK * BN];

  // thread local results in registers
  float threadResults[8*8] = {0};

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

    AccumulateTile<128,128>(threadResults, As, Bs, output_row_group, output_col_group);
    __syncthreads();
  }

  const unsigned ld_c = output_image_size_flat * batch_size;
  StoreCTile<with_relu, true>(threadResults, C, ld_c, output_row_group, output_col_group,
    bias, output_image_size_flat, output_image_size * output_image_size // bias stuff
  );
}

// Weight gradient: dW = dY x im2col(X)^T
// One block per BM x BN tile of dW and per split of the summed dimension (blockIdx.z, split-K);
// each thread owns a TM x TN patch. With gridDim.z > 1 every split atomically adds its partial
// tile into dW, so dW is no longer bitwise deterministic. gridDim.z == 1 keeps the plain add
// The launch bounds should evaluate to 64, with 8*8 patches per thread
// and 64*64 patches per block
//
// Note that the load from dY into As is just a normal GEMM load, no gathering.
// That's because dY tensor already has the correct shape, i.e. 
// out_channels * ( output_image_size^2 * batch_size )
//
//
template <unsigned BM = 64, unsigned BN = 64, unsigned BK = 8,
          unsigned TM = 8,  unsigned TN = 8>
__global__ __launch_bounds__((BM/TM) * (BN/TN)) void
Convolution2DGEMMGradient(
  float* __restrict__ X,  // original input to the convolution
  float* __restrict__ dY, // gradient of the output
  float* __restrict__ dW, // gradient of the convolution,

  // dW geometry
  int out_channels,       // real M
  int N,                  // real in_channels * filter_size^2 (not padded)
  int dW_row_stride,      // width of the dW row (basically N, but padded)

  // filter
  int filter_size,
  int stride,
  int padding,

  // dY geometry (the summed dimension)
  int out_width,          // decode pixel_idx -> (y, x)
  int out_slot,           // pad(out_width^2, 4); real pixels = out_width^2. The number of cols of logical B is out_width^2*batch_size = out_slot * batch_size

  // X geometry (the gathered operand)
  int in_width,
  int in_slot,            // pad(in_width^2, 4)

  int batch_size          // row strides are slot * batch_size for both tensors
) {
  // Shared-memory tiles for one BK-wide step of the summed (pixel) dimension.
  // Both are stored k-major, so each thread's inner product reads contiguous runs.
  __shared__ __align__(16) float As[BK * BM];  // dY tile, transposed:   As[k*BM     + m]
  // TODO; change BN to BN_PAD = BN+4 to reduce bank conflicts
  __shared__ __align__(16) float Bs[BK * BN];  // im2col(X)^T tile:      Bs[k*BN_PAD + n]

  // one thread per row of the dY tile, two float4s per row
  static_assert(BM == (BM/TM) * (BN/TN), "As load assumes one thread per tile row");
  static_assert(BK == 8,                 "As load assumes two float4s per row");

  const unsigned K = out_slot * batch_size; // row stride of dY (TensorGEMM)

  // split-K: blockIdx.z sums one contiguous chunk of K, a whole number of BK-steps.
  // gridDim.z == 1 is the whole of K in one block
  const unsigned k_steps         = K / BK;
  const unsigned steps_per_split = (k_steps + gridDim.z - 1) / gridDim.z;
  const unsigned k_begin         = min(blockIdx.z       * steps_per_split, k_steps) * BK;
  const unsigned k_end           = min((blockIdx.z + 1) * steps_per_split, k_steps) * BK;
  if (k_begin == k_end) return;   // more splits than steps. The whole block returns, so no __syncthreads hangs

  // Here we make use of the term "tap" to mean position in the filter, i.e. an
  // (x,y) pair within the filter
  //
  // Setup before we gather into Bs

  // The Bs tile is BK (8) pixel slots * BN (64) taps = 512 values in total
  // We aim to run with 64 threads, so that's 8 each

  constexpr unsigned num_threads     = (BM/TM) * (BN/TN);  // How many pixels we write per block divided by how many we write per thread. usually evaluates to 64
  constexpr unsigned taps_per_pass   = num_threads / BK;   // How many columns of the smem array do we cover at once? One tap resides in one column, and we aim to write to 8 at once
  constexpr unsigned taps_per_thread = BN / taps_per_pass; // 8
  static_assert( num_threads % BK == 0, "Bs gather assumes whole passes over BK" );

  // To make sure the loads/stores are coalescing (as far as possible), we do some
  // weird loads into shared memory.
  //
  // Each thread writes to exactly one row (i.e. handles the various taps of one pixel)
  // Within each row, this thread writes to every 8th column.
  // So thread 0 writes to row 0, col 0, 8, etc
  // Thread 1    writes to row 1, col 0, 8, etc...

  // pixel position (i.e. which row this thread wants)
  const unsigned b_p  = threadIdx.x % BK;
  // position along n0 axis
  const unsigned b_n0 = threadIdx.x / BK;

  const unsigned ld_x       = in_slot * batch_size;       // row stride of X (TensorGEMM)
  const unsigned out_pixels = out_width * out_width;
  const unsigned F2         = filter_size * filter_size;

  // The taps that a thread owns are the same as we move down K. It's fixed by the global
  // x thread. So, we can decode them once
  int  tap_offset[taps_per_thread]; // should be 8
  int  tap_fy[taps_per_thread];
  int  tap_fx[taps_per_thread];
  bool tap_ok[taps_per_thread];

  #pragma unroll
  for (unsigned j=0; j < taps_per_thread; j++) {
    // BN is block stride across N, 64. calculate how far along logical B matrix
    // this current thread is
    const unsigned n = blockIdx.x * BN + b_n0 + j * taps_per_pass;
    // divide by filter_size^2 to determine input channel
    const unsigned c = n / F2;
    // which filter? take the modulo of filter_size^2 to work it out
    const unsigned f = n % F2;

    tap_ok[j]     = n < N;
    tap_offset[j] = c * ld_x;        // move down c rows of the X tensor based on which channel we want
    // based on our thread, we've worked out which logical column of the B matrix we handle. The columns
    // stride filter_size^2 * in_channels, and we've already calculated f within [0, F2). Now just divide
    // and modulo to determine the x/y position in the filter
    tap_fy[j]     = f / filter_size;
    tap_fx[j]     = f % filter_size;
  }

  // thread local results in registers. Each thread owns an 8*8 patch of dW
  float threadResults[TM*TN] = {0};

  // 64 threads as an 8*8 grid of patches over the 64*64 block tile
  const unsigned output_row_group = threadIdx.x / (BN/TN); // which 8 output channels
  const unsigned output_col_group = threadIdx.x % (BN/TN); // which 8 taps

  for (unsigned k_idx = k_begin; k_idx < k_end; k_idx += BK) {
    // load the dY tile into As, transposed. Thread t reads 8 consecutive
    // summed columns of dY row (blockIdx.y*BM + t) and writes them down
    // column t of As, so As[k*BM + m] holds dY[m][k_idx + k]
    const unsigned m      = blockIdx.y * BM + threadIdx.x;
    const bool     row_ok = m < out_channels;

    const float4* src = reinterpret_cast<const float4*>(dY + m * K + k_idx); // K is the row stride of logical A, i.e. out_slot * batch_size
    const float4  lo  = row_ok ? src[0] : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4  hi  = row_ok ? src[1] : make_float4(0.f, 0.f, 0.f, 0.f);

    As[ 0*BM + threadIdx.x ] = lo.x;
    As[ 1*BM + threadIdx.x ] = lo.y;
    As[ 2*BM + threadIdx.x ] = lo.z;
    As[ 3*BM + threadIdx.x ] = lo.w;
    As[ 4*BM + threadIdx.x ] = hi.x;
    As[ 5*BM + threadIdx.x ] = hi.y;
    As[ 6*BM + threadIdx.x ] = hi.z;
    As[ 7*BM + threadIdx.x ] = hi.w;

    // now the load into Bs
    const unsigned slot  = k_idx + b_p;     // move down b_p rows
    const unsigned image = slot / out_slot; // out_slot is the size of each image flattened
    const unsigned pixel = slot % out_slot;
    const bool    pix_ok = pixel < out_pixels;

    // input position of the top-left corner of the filter window
    const int base_x = (int)(pixel % out_width) * stride - padding;
    const int base_y = (int)(pixel / out_width) * stride - padding;

    const float* X_img = X + image * in_slot; // in_slot is input_image_size^2

    #pragma unroll
    for (unsigned j=0; j<taps_per_thread; j++) {
      const int in_y = base_y + tap_fy[j];
      const int in_x = base_x + tap_fx[j];
      const bool ok  = pix_ok and tap_ok[j]
                   and in_y >=0 and in_y < in_width
                   and in_x >=0 and in_x < in_width;
      Bs[ b_p * BN + b_n0 + j * taps_per_pass ] = ok ?
        X_img[ tap_offset[j] + in_y * in_width + in_x ] : 0.0f;
    }

    __syncthreads();

    AccumulateTile<BM, BN>(threadResults, As, Bs, output_row_group, output_col_group);

    __syncthreads();
  }

  // Accumulate into dW (dW += ..., ZeroGrad() between steps). Same layout as the GEMM
  // weights: M rows, dW_row_stride cols.
  // Rows are padded to 128 in the allocation, so every row in this block exixts.
  // Cols are only padded to 8, so the last block in x may hang off the end
  //
  // Patches are 8 wide and start on multiple of 8, and dW_row_stride is a multiple
  // of 8, so a patch is wither entirely inside dW or entirely outside.
  //
  const unsigned row0 = blockIdx.y * BM + output_row_group * TM;
  const unsigned col0 = blockIdx.x * BN + output_col_group * TN;

  if (gridDim.z > 1) {
    // split-K: every split adds into the same tile, so the adds have to be atomic.
    // Padded rows/cols get += 0, so they stay zero
    if (col0 < dW_row_stride) {
      float* dW_thread = dW + row0 * dW_row_stride + col0;

      #pragma unroll
      for (unsigned idy=0; idy<TM; idy++) {
        #pragma unroll
        for (unsigned idx=0; idx<TN; idx++)
          atomicAdd( dW_thread + idy * dW_row_stride + idx, threadResults[ TN*idy + idx ] );
      }
    }
    return;
  }

  // gridDim.z == 1: this block is the only one that writes this tile
  if (col0 < dW_row_stride) {
    float* dW_thread = dW + row0 * dW_row_stride + col0;

    #pragma unroll
    for (unsigned idy=0; idy<TM; idy++) {
      #pragma unroll
      for (unsigned idx=0; idx<TN; idx+=4) {
        // read-modify-write: every element is owned by exactly one thread, so no atomics.
        // Padded rows/cols get += 0, so they stay zero
        float4& dst = *reinterpret_cast<float4*>( dW_thread + idy * dW_row_stride + idx );
        const float4 acc = dst;
        dst = make_float4(
          acc.x + threadResults[ TN*idy + idx + 0 ],
          acc.y + threadResults[ TN*idy + idx + 1 ],
          acc.z + threadResults[ TN*idy + idx + 2 ],
          acc.w + threadResults[ TN*idy + idx + 3 ]
        );
      }
    }
  }

}

// Small kernel to "tranpose" each F^2 long filter into the format required for backprop GEMM
// launch with 256,1,1, and one y block per out_channel.
//
// The idea here is that each block of F2 is placed sequentially along each row in W. This kernel
// makes it so that subsequent chunks of size F2 are still oriented along a row (pointing to the
// right) but subsequent F2 blocks go on subsequent rows.
__global__ void
ShuffleConvolutionWeights(
  const float* __restrict__ W,
        float* __restrict__ A,
  const unsigned ld_w,       // pass in true padded with of W
  const unsigned ld_a,       // pass in true padded with of A
  const unsigned filter_size,
  const unsigned in_channels
) {
  // we expect in_channels/out_channels to be largely multiples of 128
  const unsigned F2   = filter_size*filter_size;

  // decode position in w
  const unsigned out_ch = blockIdx.y; // row of w
  const unsigned tid_x  = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned in_ch  = tid_x / F2;
  const unsigned tap    = tid_x % F2;

  if (
    // Make sure we haven't reached beyond end of logical row of W
    // We can't check against ld_w here, because we would pick up zeroes
    // intended for cache line padding and dump them in the middle of A
    tid_x < in_channels * F2
  ) {
    // move down in_ch rows, out_ch lots of F2, 
    A[ in_ch * ld_a + out_ch * F2 + tap ] = W[ out_ch * ld_w + tid_x ];
  }

}

// Kernel to pass the gradient backwards through this layer
__global__ void
Convolution2DGEMMBackProp(
  float* __restrict__ A,   // rearranged weights, pad(in_channels,128) x K_padded, padding zeroed
  float* __restrict__ dY,  // TensorGEMM, out_channels rows, row stride out_slot * batch_size
  float* __restrict__ dX,  // TensorGEMM, in_channels rows,  row stride in_slot  * batch_size

  // K geometry (rows of B)
  int K,                   // real out_channels * filter_size^2
  int K_padded,            // K padded to 8: row stride of A, and the K loop bound

  // filter
  int filter_size,
  int stride,
  int padding,

  // dY geometry (the gathered operand)
  int out_width,           // bounds check on (oy, ox)
  int out_slot,            // pad(out_width^2, 4)

  // dX geometry (the output, N dimension)
  int in_width,            // decode column -> (iy, ix)
  int in_slot,             // pad(in_width^2, 4); real pixels = in_width^2

  int batch_size           // row strides are slot * batch_size for both tensors
){
  constexpr unsigned BM = 128;
  constexpr unsigned BN = 128;
  constexpr unsigned BK = 8;

  // allocate space for the current blocktile in smem
  __shared__ __align__(16) float As[BM * BK];
  __shared__ __align__(16) float Bs[BK * BN];

  // thread local results in registers
  float threadResults[8*8] = {0};

  // B tile mapping. It's the same as the forward kernel, i.e. each thread loads
  // 4 consecutive columns (input pixel slots) of one row. Logical B needs to be
  // out_ch * F2 rows and in_image_size^2 * batch_size cols. All we have is dY,
  // which is out_ch rows and in_image_size^2 * batch_size cols.
  //
  // Recall, we need to load 8 rows * 128 cols from logical B in this step
  const unsigned B_row = threadIdx.y;     // 0..7, row within this BK step
  const unsigned B_col = 4 * threadIdx.x; // 0..124, col within the BN tile

  // convert 256 threads into 16*16 tile for writing output
  const unsigned output_col_group = (threadIdx.y * blockDim.x + threadIdx.x) % 16;
  const unsigned output_row_group = (threadIdx.y * blockDim.x + threadIdx.x) / 16;

  const unsigned F2        = filter_size * filter_size;
  const unsigned in_pixels = in_width * in_width;   // basically in_slot without the padding
  const unsigned ld_dy     = out_slot * batch_size; // row stride of dY
  const unsigned ld_c      = in_slot  * batch_size; // row stride of dX (we write back to this)

  // Again, as we walk K, each thread stays on the same column. So we can decode them once
  // global_col and in_slot are both multiples of 4, so all 4 columns are in the same image.
  const unsigned global_col = blockIdx.x * BN + B_col;
  const unsigned image      = global_col / in_slot;
  const float*   dY_image   = dY + image * out_slot;

  int col_iy[4];
  int col_ix[4];
  int col_ok[4];

  #pragma unroll
  for (int i=0; i<4; i++) {
    const unsigned pixel = (global_col + i) % in_slot; // how far into one image are we?
    col_ok[i] = pixel < in_pixels;
    col_iy[i] = pixel / in_width;
    col_ix[i] = pixel % in_width;
  }

  for (unsigned k_idx=0; k_idx < K; k_idx += BK) {
    // plain load from A, assuming the tranposition from W has been done already
    LoadATile(As, A, K_padded, k_idx);

    // decode this thread's row of B -> (out_channel, fy, fx)
    const unsigned k      = k_idx + B_row;
    const bool     row_ok = k < K;
    const unsigned o      = k / F2;
    const unsigned f      = k % F2;
    const int      fy     = f / filter_size;
    const int      fx     = f % filter_size;

    const float* dY_row = dY_image + o * ld_dy; // channel o of this image
    float4 tmp_b;

    #pragma unroll
    for (int i=0; i<4; i++) {
      // where was the top left corner of the filter when tap (fy,fx) was
      // hovering over input pixel (iy, ix)
      const int ny = col_iy[i] + padding - fy; // = oy * stride, if it exists
      const int nx = col_ix[i] + padding - fx; // = ox * stride, if it exists
      const int oy = ny / stride;
      const int ox = nx / stride;

      const bool ok = row_ok and col_ok[i]
        and ny >= 0 and nx >=0                   // filter isn't hanging off the top/left
        and ny % stride ==0 and nx % stride == 0 // this tap wasn't skipped due to stride
        and oy < out_width and ox < out_width;   // filter isn't hanging off the bottom right

      reinterpret_cast<float*>(&tmp_b)[i] = ok ? dY_row[ oy * out_width + ox ] : 0.0f;
    }
    *reinterpret_cast<float4*>( Bs + BN * B_row + B_col ) = tmp_b;
    __syncthreads();

    AccumulateTile<BM, BN>(threadResults, As, Bs, output_row_group, output_col_group);
    __syncthreads();
  }

  StoreCTile<false>(threadResults, dX, ld_c, output_row_group, output_col_group);
}

// Bias gradient: db[m] += sum of dY[m][k] over every real (image, pixel) slot k.
// One block per row of dY (output channel). Rows past out_channels are never written,
// so the padding of db stays zero. Launch with _M blocks of 256 threads.
// 
// Bias is one value per output channel, so we need to sum-reduction over all the images
// and over all the pixels of those images, to get one number per channel
__global__ void
Convolution2DGEMMBiasGradient(
  const float* __restrict__ dY,   // TensorGEMM, out_channels rows, row stride out_slot * batch_size
  float*       __restrict__ db,   // _M floats
  int out_channels,               // real rows
  int out_slot,                   // pad(out_width^2, 4)
  int out_pixels,                 // out_width^2
  int batch_size
) {
  const unsigned m = blockIdx.x;

  // padded rows: nothing to sum, and accumulating zero changes nothing, so leave them
  // alone. m is the same for the whole block, so the early return can't strand anyone
  // at the __syncthreads below
  if (m >= (unsigned)out_channels) return;

  const unsigned ld   = out_slot * batch_size;   // row stride of dY
  const float4*  row  = reinterpret_cast<const float4*>( dY + (size_t)m * ld );

  // each thread sums a strided set of float4s. out_slot and every float4's first column are
  // both multiples of 4, so all 4 values of a float4 belong to the same image
  float sum = 0.0f;
  for (unsigned v = threadIdx.x; v < ld / 4; v += blockDim.x) {
    const float4   d     = row[v];
    const unsigned pixel = (4 * v) % out_slot;
    sum += (pixel + 0 < (unsigned)out_pixels) ? d.x : 0.0f;
    sum += (pixel + 1 < (unsigned)out_pixels) ? d.y : 0.0f;
    sum += (pixel + 2 < (unsigned)out_pixels) ? d.z : 0.0f;
    sum += (pixel + 3 < (unsigned)out_pixels) ? d.w : 0.0f;
  }

  // reduce within each warp...
  #pragma unroll
  for (int offset = 16; offset > 0; offset /= 2)
    sum += __shfl_down_sync(0xffffffff, sum, offset);

  // ...then across the warps
  __shared__ float warp_sums[32];
  const unsigned lane = threadIdx.x % 32;
  const unsigned warp = threadIdx.x / 32;
  if (lane == 0) warp_sums[warp] = sum;
  __syncthreads();

  if (warp == 0) {
    sum = (lane < blockDim.x / 32) ? warp_sums[lane] : 0.0f;
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
      sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (lane == 0) db[m] += sum;   // accumulate, like dW
  }
}

} // namespace Kernels
