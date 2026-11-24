#include "ReLU.h"
#include "Tensor.h"
#include "TensorGEMM.h"
#include <limits>

namespace Kernels{

__global__ void ReLU(float* __restrict__ in_data, const unsigned size) {
  unsigned gid = 4 * (blockIdx.x * blockDim.x + threadIdx.x); // 4 floats per thread
  if ( gid + 3 < size ) {
    float4& tmp = *reinterpret_cast<float4*>( in_data + gid );
    tmp = make_float4(
      fmaxf( 0.0f, tmp.x ),
      fmaxf( 0.0f, tmp.y ),
      fmaxf( 0.0f, tmp.z ),
      fmaxf( 0.0f, tmp.w )
    );
  }
  else {
    // last partial group when size isn't a multiple of 4: at most 3 elements, one thread
    for (unsigned i = gid; i < size; i++)
      in_data[i] = fmaxf( 0.0f, in_data[i] );
  }
}

// dY = (Y > 0) ? dY : 0, in place. Y is the layer's post-ReLU output, same layout as dY
__global__ void ReLUBackward(const float* __restrict__ Y, float* __restrict__ dY, const unsigned size) {
  const unsigned gid = 4 * (blockIdx.x * blockDim.x + threadIdx.x); // 4 floats per thread
  if ( gid + 3 < size ) {
    const float4  y  = *reinterpret_cast<const float4*>( Y  + gid );
    float4&       dy = *reinterpret_cast<float4*>      ( dY + gid );
    dy = make_float4(
      y.x > 0.0f ? dy.x : 0.0f,
      y.y > 0.0f ? dy.y : 0.0f,
      y.z > 0.0f ? dy.z : 0.0f,
      y.w > 0.0f ? dy.w : 0.0f
    );
  }
  else {
    for (unsigned i = gid; i < size; i++)
      dY[i] = Y[i] > 0.0f ? dY[i] : 0.0f;
  }
}

}

void ReLU(Tensor& input) {
  const unsigned threads_per_block = 256;

  // a padded Tensor's real data is spread across the whole padded allocation. The
  // padding is zero, so running ReLU over it is harmless
  const size_t total = input._pad ? input.totalSizePadded() : input.totalSize();
  assert(total > 0 and total < std::numeric_limits<unsigned>::max() - 3);
  const unsigned size = (unsigned)total;

  // one thread per group of 4, rounding up so the tail group gets a thread
  const unsigned num_vec4 = (size + 3) / 4;
  dim3 blocks( (num_vec4 + threads_per_block - 1) / threads_per_block, 1, 1 );
  dim3 threads( threads_per_block, 1, 1 );
  Kernels::ReLU<<<blocks, threads>>>( input._dev_data, size );
  cudaDeviceSynchronize();
}

void ReLU(TensorGEMM& input) {
  const unsigned threads_per_block = 256;
  const unsigned size = (unsigned)input.totalSize();
  assert(size % 4 ==0); // need this for float4 loads

  dim3 blocks( 1 + size / ( 4 * threads_per_block ), 1, 1 );
  dim3 threads(256,1, 1);
  Kernels::ReLU<<<blocks,threads>>>( input._dev_data, size );
  cudaDeviceSynchronize();
}

// Undo a fused ReLU in the backward pass. output is this layer's (post-ReLU) forward
// output, output_deriv is dL/d(output), masked in place before the layer's own backward
void ReLUBackward(const TensorGEMM& output, TensorGEMM& output_deriv) {
  assert(output._num_images == output_deriv._num_images);
  assert(output._width      == output_deriv._width);
  assert(output._channels   == output_deriv._channels);

  // only the real channel rows. The two tensors can have different row padding
  // (e.g. dY from the loss vs Y from a conv), but the real rows come first in both
  const size_t total = (size_t)output._channels * output._image_size * output._num_images;
  assert(total > 0 and total < std::numeric_limits<unsigned>::max() - 3);
  const unsigned size = (unsigned)total;

  const unsigned threads_per_block = 256;
  const unsigned num_vec4 = (size + 3) / 4;
  dim3 blocks( (num_vec4 + threads_per_block - 1) / threads_per_block, 1, 1 );
  dim3 threads( threads_per_block, 1, 1 );
  Kernels::ReLUBackward<<<blocks, threads>>>( output._dev_data, output_deriv._dev_data, size );
  cudaDeviceSynchronize();
}
