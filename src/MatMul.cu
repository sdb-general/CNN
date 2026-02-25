#include "MatMul.h"
#include <cassert>

/*
I think the first thing to do is test this monster out with looping over the batch

Then try and write my own where we don't reload the data from A
*/

__global__ void 
Kernels::siboehm::MatMul( unsigned M, unsigned K, unsigned N, float* __restrict__ A, float* __restrict__ B, float* __restrict__ C ) {
  const unsigned BM = 128;
  const unsigned BN = 128;
  const unsigned BK = 8;
  const unsigned TM = 8;
  const unsigned TN = 8;

  const float alpha = 1.0;
  const float beta  = 0.0;

  const unsigned cRow = blockIdx.y;
  const unsigned cCol = blockIdx.x;

  const unsigned totalResultsBlocktile = BM * BN;
  // A thread is responsible for calculating TM*TN elements in the blocktile
  const unsigned numThreadsBlocktile = totalResultsBlocktile / (TM * TN);
  assert(numThreadsBlocktile == blockDim.x);

  // BN/TN are the number of threads to span a column
  const int threadCol = threadIdx.x % (BN / TN);
  const int threadRow = threadIdx.x / (BN / TN);

  // allocate space for the current blocktile in smem
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  A += cRow * BM * K;
  B += cCol * BN;
  C += cRow * BM * N + cCol * BN;

  // calculating the indices that this thread will load into SMEM
  // we'll load 128bit / 32bit = 4 elements per thread at each step
  const unsigned innerRowA = threadIdx.x / (BK / 4);
  const unsigned innerColA = threadIdx.x % (BK / 4);

  // calculates the number of rows of As that are being loaded in a single step
  // by a single block
  const unsigned rowStrideA = (numThreadsBlocktile * 4) / BK;
  const unsigned innerRowB = threadIdx.x / (BN / 4);
  const unsigned innerColB = threadIdx.x % (BN / 4);
  // for both As and Bs we want each load to span the full column-width, for
  // better GMEM coalescing (as opposed to spanning full row-width and iterating
  // across columns)
  const unsigned rowStrideB = numThreadsBlocktile / (BN / 4);

  // allocate thread-local cache for results in registerfile
  float threadResults[TM * TN] = {0.0};
  float regM[TM] = {0.0};
  float regN[TN] = {0.0};

  // outer-most loop over block tiles
  for (unsigned bkIdx = 0; bkIdx < K; bkIdx += BK) {
    // populate the SMEM caches
    // transpose A while loading it
    float4 tmp =
        reinterpret_cast<float4 *>(&A[innerRowA * K + innerColA * 4])[0];
    As[(innerColA * 4 + 0) * BM + innerRowA] = tmp.x;
    As[(innerColA * 4 + 1) * BM + innerRowA] = tmp.y;
    As[(innerColA * 4 + 2) * BM + innerRowA] = tmp.z;
    As[(innerColA * 4 + 3) * BM + innerRowA] = tmp.w;

    /*
     * Writing it as an unrolled loop has worse performance, because it doesn't
     * guarantee alignment of the loads
     * Bs[innerRowB * BN + innerColB * 4 + 0] =
     *    B[innerRowB * N + innerColB * 4 + 0];
     * Bs[innerRowB * BN + innerColB * 4 + 1] =
     *    B[innerRowB * N + innerColB * 4 + 1];
     * Bs[innerRowB * BN + innerColB * 4 + 2] =
     *    B[innerRowB * N + innerColB * 4 + 2];
     * Bs[innerRowB * BN + innerColB * 4 + 3] =
     *    B[innerRowB * N + innerColB * 4 + 3];
     */

    // unavoidable bank conflict here I guess...
    reinterpret_cast<float4 *>(&Bs[innerRowB * BN + innerColB * 4])[0] =
        reinterpret_cast<float4 *>(&B[innerRowB * N + innerColB * 4])[0];
    __syncthreads();

    // advance blocktile
    A += BK;     // move BK columns to right
    B += BK * N; // move BK rows down

    // calculate per-thread results
    for (unsigned dotIdx = 0; dotIdx < BK; ++dotIdx) {
      // block into registers
      for (unsigned i = 0; i < TM; ++i) {
        regM[i] = As[dotIdx * BM + threadRow * TM + i];
      }
      for (unsigned i = 0; i < TN; ++i) {
        regN[i] = Bs[dotIdx * BN + threadCol * TN + i];
      }
      for (unsigned resIdxM = 0; resIdxM < TM; ++resIdxM) {
        for (unsigned resIdxN = 0; resIdxN < TN; ++resIdxN) {
          threadResults[resIdxM * TN + resIdxN] +=
              regM[resIdxM] * regN[resIdxN];
        }
      }
    }
    __syncthreads();
  }

  // write out the results
  for (uint resIdxM = 0; resIdxM < TM; resIdxM += 1) {
    for (uint resIdxN = 0; resIdxN < TN; resIdxN += 4) {
      // load C vector into registers
      float4 tmp = reinterpret_cast<float4 *>(
          &C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN])[0];
      // perform GEMM update in reg
      tmp.x = alpha * threadResults[resIdxM * TN + resIdxN + 0] + beta * tmp.x;
      tmp.y = alpha * threadResults[resIdxM * TN + resIdxN + 1] + beta * tmp.y;
      tmp.z = alpha * threadResults[resIdxM * TN + resIdxN + 2] + beta * tmp.z;
      tmp.w = alpha * threadResults[resIdxM * TN + resIdxN + 3] + beta * tmp.w;
      // write back
      reinterpret_cast<float4 *>(
          &C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN])[0] =
          tmp;
    }
  }
}

/*
This is gonna be really tricky to write correctly.
  - We'll need to advance the B pointer by blockIdx.z*K*N
  
*/
__global__ void 
Kernels::siboehm::MatMulBatched(unsigned M, unsigned K, unsigned N, float* __restrict__ A, float* __restrict__ B, float* __restrict__ C) {
  const unsigned BM = 128;
  const unsigned BN = 128;
  const unsigned BK = 8;
  const unsigned TM = 8;
  const unsigned TN = 8;

  const float alpha = 1.0;
  const float beta  = 0.0;

  const unsigned cRow = blockIdx.y;
  const unsigned cCol = blockIdx.x;

  const unsigned totalResultsBlocktile = BM * BN;
  // A thread is responsible for calculating TM*TN elements in the blocktile
  const unsigned numThreadsBlocktile = totalResultsBlocktile / (TM * TN);
  assert(numThreadsBlocktile == blockDim.x);

  // BN/TN are the number of threads to span a column
  const int threadCol = threadIdx.x % (BN / TN);
  const int threadRow = threadIdx.x / (BN / TN);

  // allocate space for the current blocktile in smem
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  A += cRow * BM * K;
  B += cCol * BN + blockIdx.z*K*N;
  C += cRow * BM * N + cCol * BN + blockIdx.z*M*N;

  // calculating the indices that this thread will load into SMEM
  // we'll load 128bit / 32bit = 4 elements per thread at each step
  const unsigned innerRowA = threadIdx.x / (BK / 4);
  const unsigned innerColA = threadIdx.x % (BK / 4);

  // calculates the number of rows of As that are being loaded in a single step
  // by a single block
  const unsigned rowStrideA = (numThreadsBlocktile * 4) / BK;
  const unsigned innerRowB = threadIdx.x / (BN / 4);
  const unsigned innerColB = threadIdx.x % (BN / 4);
  // for both As and Bs we want each load to span the full column-width, for
  // better GMEM coalescing (as opposed to spanning full row-width and iterating
  // across columns)
  const unsigned rowStrideB = numThreadsBlocktile / (BN / 4);

  // allocate thread-local cache for results in registerfile
  float threadResults[TM * TN] = {0.0};
  float regM[TM] = {0.0};
  float regN[TN] = {0.0};

  // outer-most loop over block tiles
  for (unsigned bkIdx = 0; bkIdx < K; bkIdx += BK) {
    // populate the SMEM caches
    // transpose A while loading it
    float4 tmp =
        reinterpret_cast<float4 *>(&A[innerRowA * K + innerColA * 4])[0];
    As[(innerColA * 4 + 0) * BM + innerRowA] = tmp.x;
    As[(innerColA * 4 + 1) * BM + innerRowA] = tmp.y;
    As[(innerColA * 4 + 2) * BM + innerRowA] = tmp.z;
    As[(innerColA * 4 + 3) * BM + innerRowA] = tmp.w;

    /*
     * Writing it as an unrolled loop has worse performance, because it doesn't
     * guarantee alignment of the loads
     * Bs[innerRowB * BN + innerColB * 4 + 0] =
     *    B[innerRowB * N + innerColB * 4 + 0];
     * Bs[innerRowB * BN + innerColB * 4 + 1] =
     *    B[innerRowB * N + innerColB * 4 + 1];
     * Bs[innerRowB * BN + innerColB * 4 + 2] =
     *    B[innerRowB * N + innerColB * 4 + 2];
     * Bs[innerRowB * BN + innerColB * 4 + 3] =
     *    B[innerRowB * N + innerColB * 4 + 3];
     */

    // unavoidable bank conflict here I guess...
    reinterpret_cast<float4 *>(&Bs[innerRowB * BN + innerColB * 4])[0] =
        reinterpret_cast<float4 *>(&B[innerRowB * N + innerColB * 4])[0];
    __syncthreads();

    // advance blocktile
    A += BK;     // move BK columns to right
    B += BK * N; // move BK rows down

    // calculate per-thread results
    for (unsigned dotIdx = 0; dotIdx < BK; ++dotIdx) {
      // block into registers
      for (unsigned i = 0; i < TM; ++i) {
        regM[i] = As[dotIdx * BM + threadRow * TM + i];
      }
      for (unsigned i = 0; i < TN; ++i) {
        regN[i] = Bs[dotIdx * BN + threadCol * TN + i];
      }
      for (unsigned resIdxM = 0; resIdxM < TM; ++resIdxM) {
        for (unsigned resIdxN = 0; resIdxN < TN; ++resIdxN) {
          threadResults[resIdxM * TN + resIdxN] +=
              regM[resIdxM] * regN[resIdxN];
        }
      }
    }
    __syncthreads();
  }

  // write out the results
  for (uint resIdxM = 0; resIdxM < TM; resIdxM += 1) {
    for (uint resIdxN = 0; resIdxN < TN; resIdxN += 4) {
      // load C vector into registers
      float4 tmp = reinterpret_cast<float4 *>(
          &C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN])[0];
      // perform GEMM update in reg
      tmp.x = alpha * threadResults[resIdxM * TN + resIdxN + 0] + beta * tmp.x;
      tmp.y = alpha * threadResults[resIdxM * TN + resIdxN + 1] + beta * tmp.y;
      tmp.z = alpha * threadResults[resIdxM * TN + resIdxN + 2] + beta * tmp.z;
      tmp.w = alpha * threadResults[resIdxM * TN + resIdxN + 3] + beta * tmp.w;
      // write back
      reinterpret_cast<float4 *>(
          &C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN])[0] =
          tmp;
    }
  }
}

__global__ void Kernels::Internal::MatMul( unsigned M, unsigned K, unsigned N, float* __restrict__ A, float* __restrict__ B, float* __restrict__ C ) {

}
