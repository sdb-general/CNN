#include "Loss.h"
#include "Utils.h"
#include "Tensor.h"
#include "TensorGEMM.h"
#include <limits>

namespace Kernels {

// this is brutally slow. But I promised myself performance comes strictly
// after correctness
__global__ void MSELoss(float* output, float* result, int size, float* sum) {
  __shared__ float array[1024];

  int tid = threadIdx.x;
  int gid = blockIdx.x * blockDim.x + threadIdx.x;

  if (gid < size) {
    array[tid] = ( output[gid] - result[gid] ) * ( output[gid] - result[gid] );
  }

  __syncthreads();

  if (tid==0) {
    float s = 0;
    for (int i=0; i<1024; i++) s += array[i];
    sum[ blockIdx.x ] = s;
  }
}

__global__ void MSELossDeriv(Tensor loss, Tensor output, Tensor truth, float scale_factor) {
  int gid = blockIdx.x * blockDim.x + threadIdx.x;
  const float factor = 2.0 / scale_factor;

  if (gid < output.totalSize()) {
    loss._dev_data[gid] = factor * ( output._dev_data[gid] - truth._dev_data[gid] );
  }
}

// version for tensorGEMM
// params:
// float* output      - output of the network
// float* truth       - tensor we compare against
// float* writeback   - gradient that we propagate back through the network
// float scale_factor - we need to scale by the total pixels (inclusive of batch size)
//
// Run with x blocks and read/write 4 elements per go
// We will erroneously write to the padded regions in some places here,
// but we will just write 0s there
__global__ void MSELossDeriv_GEMM(
  float* __restrict__ output,
  float* __restrict__ truth,
  float* __restrict__ writeback,
  float scale_factor,
  const unsigned total_size
) {
  const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;

  if (4*gid < total_size) {
    // load from both
    float4& output4 = *reinterpret_cast<float4*>( output + 4*gid );
    float4& truth4  = *reinterpret_cast<float4*>( truth  + 4*gid );

    *reinterpret_cast<float4*>( writeback + 4*gid ) =
      make_float4(
        scale_factor * ( output4.x - truth4.x ),
        scale_factor * ( output4.y - truth4.y ),
        scale_factor * ( output4.z - truth4.z ),
        scale_factor * ( output4.w - truth4.w )
      );
  }
}


// One block per image. Row n of Y holds that image's logits: the first C are real, the rest
// (up to ld) are padding. Writes dY = (softmax - onehot) * inv_batch for the real classes and 0
// for the padding, and losses[n] = log(sum exp z) - z[label]
__global__ void SoftmaxCrossEntropy(
  const float* __restrict__ Y,
  const int*   __restrict__ labels,
  float*       __restrict__ dY,
  float*       __restrict__ losses,
  const unsigned ld,                 // image stride
  const unsigned num_classes,
  const float inv_batch
) {
  const unsigned n = blockIdx.x;
  const float *  z = Y  + (size_t)n * ld; // skip forward ld pixels per image
  float *       dz = dY + (size_t)n * ld;

  float m = -INFINITY;
  // find the max value of z[c] in this image
  for (unsigned c=threadIdx.x; c<num_classes; c+=blockDim.x)
    m = fmaxf(m, z[c]);
  m = Utils::BlockReduction( m, Utils::MaxOp{}, -INFINITY );

  float s = 0.0f;
  // We subtract the max value before taking exp so that we don't get
  // overflow
  for (unsigned c = threadIdx.x; c<num_classes; c+= blockDim.x)
    s += expf( z[c] - m );

  s = Utils::BlockReduction(s, Utils::SumOp{}, 0.0f);

  const float inv_s = 1.0f / s;
  const int   label = labels[n];

  // every entry of the row, padding included, so _dy8's padding is always exactly zero
  for (unsigned c = threadIdx.x; c < ld; c += blockDim.x) {
    float g = 0.0f;
    if (c < num_classes)
      g = (expf(z[c] - m) * inv_s -
        (c == (unsigned)label ? 1.0f : 0.0f)) * inv_batch;
    dz[c] = g;
  }

  // here the max-trick gets undone!
  if (threadIdx.x == 0) losses[n] = logf(s) + m - z[label];
}
} // namespace Kernels

// logits / dlogits: 1-channel TensorGEMMs, one image per row of _image_size floats, the first
// num_classes real. dev_labels: num_images ints. dev_losses: num_images floats (per-image loss)
void SoftmaxCrossEntropy(const TensorGEMM& logits, const int* dev_labels, int num_classes,
                         TensorGEMM& dlogits, float* dev_losses) {
  assert(logits._channels == 1 && dlogits._channels == 1);
  assert(logits._num_images  == dlogits._num_images);
  assert(logits._image_size  == dlogits._image_size);
  assert(num_classes <= logits._image_size);

  const unsigned N = logits._num_images;
  Kernels::SoftmaxCrossEntropy<<<N, 256>>>(
    logits._dev_data, dev_labels, dlogits._dev_data, dev_losses,
    logits._image_size,        // ld: row stride, 1024 for fc8
    num_classes,               // real classes, 1000
    1.0f / N                   // mean over the batch
  );
  cudaDeviceSynchronize();
}

// output is what the network outputs. Result is what we really wanted
// We won't use this one too much, since we'll need the derivative in tensor
// form anyhow
float MSELoss(const Tensor& output, const Tensor& result) {
  assert(result.totalSize() == output.totalSize());

  // probably wrong
  const int N = result.totalSize();

  // really naive: one summand per block, copy to host, final sum on host
  int num_blocks = 1 + result.totalSize() / 1024;

  float* h_sum = new float[num_blocks]; std::memset(h_sum, 0, num_blocks*sizeof(float));
  float* d_sum = Utils::GetDeviceArray<float>(num_blocks);

  // launch
  Kernels::MSELoss<<<num_blocks,1024>>>(output._dev_data, result._dev_data, N, d_sum);
  cudaDeviceSynchronize();

  Utils::CopyToHost<float>(h_sum, d_sum, num_blocks);

  float loss = 0;
  for (int i=0; i<num_blocks; i++) loss += h_sum[i];

  delete[] h_sum;
  cudaFree(d_sum);

  return loss / N;
}

Tensor MSELossDeriv(const Tensor& output, const Tensor& truth) {
  assert(truth.totalSize() == output.totalSize());

  Tensor loss = output.Like();

  dim3 blocks( 1 + truth.totalSize() / 1024,1,1);
  dim3 threads(1024,1,1);
  Kernels::MSELossDeriv<<<blocks, threads>>>(loss, output, truth, output.totalSize());
  cudaDeviceSynchronize();

  return loss;
}

// Gradient of the mean squared error w.r.t. the network output, written into writeback.
// The mean is over every real element in the batch (images x pixels x channels),
// which matches what MSELoss divides by. Padded slots are processed too: they get
// 2/N * (output - truth), which is only 0 if both tensors hold 0 in their padding.
void MSELossDeriv(const TensorGEMM& output, const TensorGEMM& truth, TensorGEMM& writeback) {
  // all three must describe the same logical tensor (and therefore the same padded layout)
  assert(output._num_images == truth._num_images     && "MSELossDeriv: batch size mismatch (output vs truth)");
  assert(output._width      == truth._width          && "MSELossDeriv: width mismatch (output vs truth)");
  assert(output._channels   == truth._channels       && "MSELossDeriv: channel mismatch (output vs truth)");
  assert(output._num_images == writeback._num_images && "MSELossDeriv: batch size mismatch (output vs writeback)");
  assert(output._width      == writeback._width      && "MSELossDeriv: width mismatch (output vs writeback)");
  assert(output._channels   == writeback._channels   && "MSELossDeriv: channel mismatch (output vs writeback)");

  // device memory must exist, and the kernel's __restrict__ forbids aliasing
  assert(output._dev_data    != nullptr && "MSELossDeriv: output has no device data");
  assert(truth._dev_data     != nullptr && "MSELossDeriv: truth has no device data");
  assert(writeback._dev_data != nullptr && "MSELossDeriv: writeback has no device data");
  assert(writeback._dev_data != output._dev_data && "MSELossDeriv: writeback aliases output");
  assert(writeback._dev_data != truth._dev_data  && "MSELossDeriv: writeback aliases truth");

  const unsigned threads = 256;

  // padded size drives the launch: float4 access needs a multiple of 4,
  // and the kernel's unsigned 4*gid must not overflow on the last block
  const size_t total_size = output.totalSize();
  assert(total_size % 4 == 0 && "MSELossDeriv: padded size must be a multiple of 4 for float4 access");
  assert(total_size + 4*threads <= std::numeric_limits<unsigned>::max() && "MSELossDeriv: tensor too large for unsigned indexing");

  // the kernel walks output.totalSize() floats of all three. The real rows come first in
  // every layout, so the other two just need at least that many
  assert(truth.totalSize()     >= total_size && "MSELossDeriv: truth allocation too small");
  assert(writeback.totalSize() >= total_size && "MSELossDeriv: writeback allocation too small");

  // real size drives the scale factor
  const size_t real_size = static_cast<size_t>(output._num_images) * output._width * output._width * output._channels;
  assert(real_size > 0           && "MSELossDeriv: empty tensor");
  assert(real_size <= total_size && "MSELossDeriv: real size exceeds padded allocation");

  const float factor = 2.0f / static_cast<float>(real_size);

  const unsigned num_vec4 = total_size / 4;
  dim3 blocks( (num_vec4 + threads - 1) / threads, 1, 1 );
  Kernels::MSELossDeriv_GEMM<<<blocks, threads>>>(
    output._dev_data, truth._dev_data, writeback._dev_data, factor, static_cast<unsigned>(total_size)
  );
  cudaErrorCheck(cudaGetLastError());
  cudaDeviceSynchronize();
}

TensorGEMM MSELossDeriv(const TensorGEMM& output, const TensorGEMM& truth) {
  TensorGEMM writeback = output.Like();
  MSELossDeriv(output, truth, writeback);
  return writeback;
}


/*
On the fly loss calculation for the relu layer. If the input to this
layer was <= 0, then set this gradient to 0.
*/
void ReLULoss(const Tensor& input, Tensor& loss){
  assert(input.totalSize() == loss.totalSize());
  float* input_ptr = input._dev_data;
  float* loss_ptr  = loss._dev_data;
  auto fcn = [input_ptr, loss_ptr] __device__ (int idx) { loss_ptr[idx] = ( input_ptr[idx] <= 0.0f ) ? 0.0f : loss_ptr[idx]; };
  Utils::LambdaKernel1DWrapper(fcn, input.totalSize());
}
