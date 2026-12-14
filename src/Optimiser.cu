#include "Optimiser.h"
#include "Utils.h"
#include <cassert>

namespace Kernels {
  
// PyTorch SGD (dampening 0, no nesterov):  v = mu*v + (g + wd*w);  w -= lr*v
// n4 = n / 4: every buffer is a multiple of 4 floats, so this is float4 throughout
__global__ void SGDMomentum(float* __restrict__ w, const float* __restrict__ g, float* __restrict__ v,
                            const unsigned n4, const float lr, const float mu, const float wd) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n4) return;

  float4       W = reinterpret_cast<float4*>(w)[i];
  const float4 G = reinterpret_cast<const float4*>(g)[i];
  float4       V = reinterpret_cast<float4*>(v)[i];

  V.x = mu * V.x + (G.x + wd * W.x);   W.x -= lr * V.x;
  V.y = mu * V.y + (G.y + wd * W.y);   W.y -= lr * V.y;
  V.z = mu * V.z + (G.z + wd * W.z);   W.z -= lr * V.z;
  V.w = mu * V.w + (G.w + wd * W.w);   W.w -= lr * V.w;

  reinterpret_cast<float4*>(v)[i] = V;
  reinterpret_cast<float4*>(w)[i] = W;
}

} // namespace Kernels

void SGDMomentumUpdate(
  float* w,
  const float* g,
  float* v,
  unsigned n,
  float lr,
  float momentum,
  float weight_decay
) {
  assert( n % 4 == 0 );

  const unsigned n4 = (unsigned)(n/4);
  const unsigned threads_per_block = 256;

  dim3 blocks( 1 + ( n4-1 ) / threads_per_block, 1, 1 );
  dim3 threads(256, 1, 1);

  Kernels::SGDMomentum<<<blocks, threads>>>( w, g, v, n4, lr, momentum, weight_decay );
  CUDA_LAUNCH_CHECK();
}
