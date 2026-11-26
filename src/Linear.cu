#include "Linear.h"
#include "Tensor.h"
#include "TensorGEMM.h"
#include "Utils.h"
#include <cassert>
#include <cublas_v2.h>
#include "Kernels.h"
#include "ReLU.h"
#include "Loss.h"
#include "Optimiser.h"

namespace Kernels{

// Need some assertions as the call site to make sure that everything is divisble correctly
// TODO: a lot of SMs are idle in this configuration. We could do some crazy stuff to
//   split up the K dimension among z-blocks, but I don't wanna do that.
template<bool with_relu=false>
__global__ void LinearGEMM(
  float* __restrict__ A,
  float* __restrict__ B,
  float* __restrict__ C,
  const float* __restrict__ bias,   // pad4(M) floats, padding zero
  int M, int K, int N,
  int input_image_size,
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
  // thread local results in registes
  float threadResults[8*8] = {0};

  const unsigned B_row = threadIdx.y * 16 + threadIdx.x / 2;   // image within this 128-image tile
  const unsigned B_col = threadIdx.x & 1;                      // first or second float4 of the 8 k's

  // 128 images per block
  const unsigned image_idx = blockIdx.x * 128 + B_row;
  const bool image_ok = image_idx < batch_size;                // batch is a multiple of 32, not 128

  // one TensorGEMM row = one channel, holding every image's padded pixels back to back
  // this is the stride between subsequent channels in one image
  const unsigned ld_b = input_image_size_flat * batch_size;

  // each thread owns an 8x8 tile of the 128x128 block tile: 16x16 groups of them.
  // rows are output features (from As), cols are images (from Bs)
  const unsigned output_col_group = (threadIdx.y * blockDim.x + threadIdx.x) % 16;
  const unsigned output_row_group = (threadIdx.y * blockDim.x + threadIdx.x) / 16;

  // outer loop over K
  for (unsigned k_idx=0; k_idx<K; k_idx+=8) {
    LoadATile(As, A, K, k_idx);

    // padded k -> (channel, pixel). S and k are both multiples of 4,
    // so pixel is a multiple of 4 and the float4 is 16B aligned
    const unsigned k       = k_idx + 4 * B_col;
    const unsigned channel = k / input_image_size_flat;
    const unsigned pixel   = k % input_image_size_flat;

    float4 tmp_b = make_float4(0.f, 0.f, 0.f, 0.f);
    if (image_ok && k < K) {
      tmp_b = *reinterpret_cast<const float4*>(
        B + channel * ld_b + image_idx * input_image_size_flat + pixel);
    }

    // since we want logical B to have one image per column, we need to transpose here
    Bs[ B_row + 128 * (B_col * 4 + 0) ] = tmp_b.x;
    Bs[ B_row + 128 * (B_col * 4 + 1) ] = tmp_b.y;
    Bs[ B_row + 128 * (B_col * 4 + 2) ] = tmp_b.z;
    Bs[ B_row + 128 * (B_col * 4 + 3) ] = tmp_b.w;

    __syncthreads();

    AccumulateTile<128,128>(threadResults, As, Bs, output_row_group, output_col_group);

    __syncthreads();
  }

  // write back to C. We can't reuse the StoreCTile device function right now since
  // we need it to be transposed here
  // C is N x ld_c, one image per row (single-channel TensorGEMM, ld_c = pad4(M))
  const unsigned ld_c = PadToBoundary(M, 4);   // or pass it in as output_image_size_flat

  // first output feature and first image owned by this thread
  const unsigned m0 = blockIdx.y * 128 + output_row_group * 8;
  const unsigned n0 = blockIdx.x * 128 + output_col_group * 8;

  for (unsigned idx = 0; idx < 8; idx++) {          // one image at a time
    const unsigned n = n0 + idx;
    if (n >= batch_size) break;

    float* C_image = C + n * ld_c;

    for (unsigned idy = 0; idy < 8; idy += 4) {     // two float4s along m
      const unsigned m = m0 + idy;
      if (m >= ld_c) break;                         // whole float4 lies past the padded edge

      float4 out = make_float4(
        threadResults[ 8 * (idy + 0) + idx ],
        threadResults[ 8 * (idy + 1) + idx ],
        threadResults[ 8 * (idy + 2) + idx ],
        threadResults[ 8 * (idy + 3) + idx ]
      );

      // bias for features m..m+3, before the relu. m is a multiple of 4 (16B aligned) and
      // m + 3 < ld_c = pad4(M), and the bias padding is zero, so padded features stay zero
      const float4 b = *reinterpret_cast<const float4*>(bias + m);
      out.x += b.x;
      out.y += b.y;
      out.z += b.z;
      out.w += b.w;

      if constexpr (with_relu) {
        out.x = fmaxf(0.0f, out.x);
        out.y = fmaxf(0.0f, out.y);
        out.z = fmaxf(0.0f, out.z);
        out.w = fmaxf(0.0f, out.w);
      }

      *reinterpret_cast<float4*>(C_image + m) = out;
    }
  }
}

// Epilogue for the 1-channel TensorGEMM cuBLAS path: Y[n][m] += bias[m], then the optional
// relu, in place. Y is rows of ld = pad4(out) floats, one image per row, and bias holds ld
// floats. ld % 4 == 0, so a float4 never straddles two images and bias + gid % ld is 16B
// aligned. The padding is zero in both Y and bias, so it stays zero
template<bool with_relu>
__global__ void BiasReLU(float* __restrict__ Y, const float* __restrict__ bias, const unsigned ld, const unsigned size) {
  const unsigned gid = 4 * (blockIdx.x * blockDim.x + threadIdx.x);   // 4 floats per thread
  if (gid >= size) return;                                            // size % 4 == 0, no tail

  float4&      y = *reinterpret_cast<float4*>      ( Y    + gid );
  const float4 b = *reinterpret_cast<const float4*>( bias + gid % ld ); // % ld gets us the pixel id

  float4 out = make_float4( y.x + b.x, y.y + b.y, y.z + b.z, y.w + b.w );
  if constexpr (with_relu) {
    out.x = fmaxf(0.0f, out.x);
    out.y = fmaxf(0.0f, out.y);
    out.z = fmaxf(0.0f, out.z);
    out.w = fmaxf(0.0f, out.w);
  }
  y = out;
}

// db[m] += sum over images of dY[n][m]. dY is a 1-channel TensorGEMM: num_images rows of
// ld = pad4(out) floats. One thread per group of 4 features, looping down the images: in
// each iteration neighbouring threads read neighbouring float4s of the same row, so the
// loads are coalesced, and every thread owns its 4 outputs, so there's no reduction.
// dY's padding is zero, so the padded entries of db get += 0 and stay zero
__global__ void LinearBiasGradient(
  const float* __restrict__ dY,
  float*       __restrict__ db,     // ld floats
  const unsigned ld,
  const unsigned num_images
) {
  const unsigned m = 4 * (blockIdx.x * blockDim.x + threadIdx.x);   // first of this thread's 4 features
  if (m >= ld) return;                                              // ld % 4 == 0, no partial group

  float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (unsigned n = 0; n < num_images; n++) {
    const float4 d = *reinterpret_cast<const float4*>( dY + (size_t)n * ld + m );
    sum.x += d.x;
    sum.y += d.y;
    sum.z += d.z;
    sum.w += d.w;
  }

  // accumulate, like the weight gradient (cuBLAS beta = 1)
  float4& acc = *reinterpret_cast<float4*>( db + m );
  acc.x += sum.x;
  acc.y += sum.y;
  acc.z += sum.z;
  acc.w += sum.w;
}

}

// bias (+ relu) over a 1-channel TensorGEMM written by cuBLAS. Only row 0 holds data, so
// this doesn't depend on the tensor's row padding
static void BiasReLU(TensorGEMM& output, const float* bias, bool with_relu) {
  const unsigned ld   = output.imageSize();
  const unsigned size = ld * output._num_images;
  assert(ld % 4 == 0);

  const unsigned threads_per_block = 256;
  const unsigned num_vec4 = size / 4;
  dim3 blocks( (num_vec4 + threads_per_block - 1) / threads_per_block, 1, 1 );
  dim3 threads( threads_per_block, 1, 1 );

  if (with_relu) Kernels::BiasReLU<true> <<<blocks, threads>>>( output._dev_data, bias, ld, size );
  else           Kernels::BiasReLU<false><<<blocks, threads>>>( output._dev_data, bias, ld, size );
  cudaDeviceSynchronize();
}

Tensor& Linear2D::operator()(const Tensor& input, Tensor& output) {
  assert(!input._pad and !output._pad);
  // a Tensor's features are packed, so the weights may only be padded at the end of each row
  assert((_in_channels == 1 or _in_pixels == _in_stride) && "Linear2D: per-channel padded weights need a TensorGEMM input");

  // TODO: re-introduce the assert!!!

  cublasHandle_t handle; cublasCreate(&handle);

  float alpha(1.0), beta(0.0);

  // images are contiguous, so in column-major terms the batch is an in_size x N matrix
  // (one image per column) and the per-image matvecs collapse into one GEMM: Y = W^T X
  const int input_stride  = input._width*input._height*input._channels;
  const int output_stride = output._width*output._height*output._channels;

  cublasSgemm(
    handle,
    CUBLAS_OP_T, CUBLAS_OP_N,
    _out_size,            // m: rows of Y
    input._num_images,    // n: one column per image
    _in_size,             // k
    &alpha,
    _dev_data,        _ld,            // W, seen as in x out col-major (row stride _ld), transposed
    input._dev_data,  input_stride,   // X: in x N
    &beta,
    output._dev_data, output_stride   // Y: out x N
  );

  cublasDestroy(handle);

  if (_with_relu) ReLU(output);

  return output;
}

Tensor Linear2D::operator()(const Tensor& input) {
  // we need to flatten the input
  assert(!input._pad);
  assert(_in_size == input._width*input._height*input._channels);

  // 1 (wide) column, flattened. 1 channel
  Tensor output(input._num_images, _out_size, 1, 1, true, input._pad);

  // call the other overload
  this->operator()(input, output);

  return output;
}

void Linear2D::RandomFill() {
  Utils::RandomFill(_dev_data, totalSizePadded());
  ZeroPadding(_dev_data);
}

// only the real entries are written, so the padding up to biasSize() stays zero
void Linear2D::CopyBiasToDevice(const float* host_bias) {
  cudaMemcpy( _bias, host_bias, _out_size * sizeof(float), cudaMemcpyHostToDevice );
}

void Linear2D::RandomFillBias() {
  Utils::RandomFill( _bias, _out_size );
}

void Linear2D::ZeroBias() {
  cudaMemset( _bias, 0, biasSize() * sizeof(float) );
}

// zero the padding columns: (_out_size * _in_channels) rows of _in_stride, the last
// _in_stride - _in_pixels of each are padding
void Linear2D::ZeroPadding(float* data) const {
  if (_in_stride == _in_pixels) return;
  cudaMemset2D(
    data + _in_pixels, _in_stride*sizeof(float), 0,
    (_in_stride - _in_pixels)*sizeof(float), (size_t)_out_size*_in_channels);
}

// the packed layer's rows are _in_size long, so they also read as (_out_size * _in_channels)
// rows of _in_pixels. Scatter those into this layer's padded rows of _in_stride
void Linear2D::ConvertFromLinear2D(const Linear2D& packed) {
  assert(packed.isPacked()                && "ConvertFromLinear2D: source must have no padding");
  assert(packed._in_size  == _in_size     && "ConvertFromLinear2D: input size mismatch");
  assert(packed._out_size == _out_size    && "ConvertFromLinear2D: output size mismatch");
  assert(packed._dev_data != nullptr and _dev_data != nullptr);

  cudaMemcpy2D(
    _dev_data,        _in_stride*sizeof(float),
    packed._dev_data, _in_pixels*sizeof(float),
    _in_pixels*sizeof(float), (size_t)_out_size*_in_channels,
    cudaMemcpyDeviceToDevice);
  ZeroPadding(_dev_data);

  // same _out_size, so the bias layouts are identical
  cudaMemcpy( _bias, packed._bias, biasSize() * sizeof(float), cudaMemcpyDeviceToDevice );
}

// The weights describe this input if the padded and real sizes agree, and either the
// channel blocks line up or there is no padding anywhere (then any channel split reads the same)
static bool MatchesInputLayout(const Linear2D& layer, const TensorGEMM& input) {
  const int C = input._channels;
  const int S = input._image_size;
  const int P = input._width * input._width;
  return layer._ld == C*S and layer._in_size == C*P
     and (layer._in_channels == C or layer.isPacked());
}


void Linear2D::Backward(const Tensor& input, const Tensor& output, Tensor& output_deriv, Tensor& backward) {
  assert(output_deriv._width == _out_size);
  assert(input._width == _in_size);
  assert(backward._width  == _in_size);
  assert(backward.totalSize() == input.totalSize());
  assert(!input._pad);
  assert((_in_channels == 1 or _in_pixels == _in_stride) && "Linear2D: per-channel padded weights need a TensorGEMM input");

  // undo the fused ReLU: zero the gradient wherever this layer's output was clamped
  if (_with_relu) ReLULoss(output, output_deriv);

  cublasHandle_t handle; cublasCreate(&handle);

  float alpha(1.0), beta(1.0);

  // NOTE BETA = 1.0 EFFECTIVELY DOES REDUCTION IN-PLACE!

  // weight gradient: sum over images of x_i d_i^T  ==  X D^T  (beta=1 still accumulates)
  cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T,
    _in_size, _out_size, input._num_images,
    &alpha,
    input._dev_data,        _in_size,
    output_deriv._dev_data, _out_size,
    &beta,
    _gradient,     _ld);

  beta = 0.0;

  // next, we need to propagate the gradients backwards
  cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
    _in_size, input._num_images, _out_size,
    &alpha,
    _dev_data,              _ld,
    output_deriv._dev_data, _out_size,
    &beta,
    backward._dev_data,     _in_size);

  cublasDestroy(handle);
}

// Batched forward pass on TensorGEMMs. Output is a 1-channel TensorGEMM: one image per row,
// image n's features contiguous at n * output.imageSize().
//   - 1-channel input (e.g. the output of another Linear2D): already a plain N x K row-major
//     matrix, so hand it to cuBLAS
//   - multi-channel input (e.g. the output of Convolution2DGEMM): gather it with our kernel
TensorGEMM& Linear2D::operator()(TensorGEMM& input, TensorGEMM& output) {
  assert(output._num_images == input._num_images);
  assert(output._channels == 1);
  assert(output.imageSize() == PadToBoundary(_out_size, 4));   // kernel's ld_c, and cuBLAS's ldc
  assert(MatchesInputLayout(*this, input) && "Linear2D: weights don't match the input's channels/padding");

  if (input._channels == 1) {
    cublasHandle_t handle; cublasCreate(&handle);
    const float alpha(1.0), beta(0.0);

    // column-major view: X is in x N (one image per column, ld = imageSize),
    // W is stored out x _ld row-major = _ld x out column-major, so Y = W^T X.
    // k is the real feature count, so the padding at the end of each row is never read
    cublasSgemm(
      handle,
      CUBLAS_OP_T, CUBLAS_OP_N,
      _out_size,            // m: rows of Y
      input._num_images,    // n: one column per image
      _in_size,             // k
      &alpha,
      _dev_data,         _ld,                   // W^T
      input._dev_data,   input.imageSize(),     // X
      &beta,
      output._dev_data,  output.imageSize()     // Y
    );

    cublasDestroy(handle);

    // rows of imageSize() == biasSize() floats, one per image
    BiasReLU( output, _bias, _with_relu );

    return output;
  }

  // K runs over the padded flattened index (channel * image_size + pixel). The weights are
  // padded the same way with zero columns, so the padded pixels contribute nothing
  assert(_ld % 8 == 0);          // whole BK tiles, no k bounds on the A load
  assert(_out_size % 128 == 0);  // A loader has no row bounds check yet
  assert(input._num_images % 32 == 0);

  // x blocks over images, y blocks over output features
  dim3 blocks( (input._num_images + 127) / 128, _out_size / 128, 1 );
  dim3 threads(32, 8, 1);

  if (_with_relu) {
    Kernels::LinearGEMM<true><<<blocks, threads>>>(
      _dev_data,            // A - weights, out x in
      input._dev_data,      // B - TensorGEMM, gathered as one image per row
      output._dev_data,     // C - one image per row
      _bias,                // bias - pad4(M) floats
      _out_size,            // M
      _ld,                  // K (padded)
      input._num_images,    // N
      input._width,         // input_image_size
      input.imageSize(),    // input_image_size_flat
      input._num_images     // batch_size
    );
  }
  else {
    Kernels::LinearGEMM<false><<<blocks, threads>>>(
      _dev_data,            // A - weights, out x in
      input._dev_data,      // B - TensorGEMM, gathered as one image per row
      output._dev_data,     // C - one image per row
      _bias,                // bias - pad4(M) floats
      _out_size,            // M
      _ld,                  // K (padded)
      input._num_images,    // N
      input._width,         // input_image_size
      input.imageSize(),    // input_image_size_flat
      input._num_images     // batch_size
    );
  }

  cudaDeviceSynchronize();

  return output;
}

TensorGEMM Linear2D::operator()(TensorGEMM& input) {
  // TensorGEMM is square-only: store the _out_size features as a 1-channel
  // w x w "image" per row
  const int w = static_cast<int>(std::lround(std::sqrt(static_cast<double>(_out_size))));
  assert(w * w == _out_size);          // _out_size must be a perfect square for now

  // one image per row in a single channel row: no conv kernel writes this, so we don't
  // need row padding
  TensorGEMM output(input._num_images, w, 1, 1);

  // call the other overload
  this->operator()(input, output);

  return output;
}

// Only the real pixels of each channel take part (m = P, not S), so the padding columns of
// _gradient and the padded pixels of backward are never written: they keep whatever they held,
// which is 0 for freshly allocated / ZeroGrad'ed buffers.
void Linear2D::Backward(TensorGEMM& input, const TensorGEMM& output, TensorGEMM& output_deriv, TensorGEMM& backward) {
  const int S = input.imageSize();               // padded pixels per channel
  const int P = input._width * input._width;     // real pixels per channel
  const int N = input._num_images;
  const int C = input._channels;
  const int M = _out_size;

  // dY is a 1-channel TensorGEMM: row-major N x M, row stride pad4(M)
  const int ld_dy = output_deriv._image_size;

  assert(MatchesInputLayout(*this, input) && "Linear2D: weights don't match the input's channels/padding");
  assert(output_deriv._num_images == N);
  assert(output_deriv._channels   == 1);
  assert(ld_dy == PadToBoundary(M, 4));

  // caller must size backward exactly like input
  assert(backward._num_images == N);
  assert(backward._channels   == C);
  assert(backward._width      == input._width);
  assert(backward.imageSize() == S);

  // undo the fused ReLU: zero the gradient wherever this layer's output was clamped
  if (_with_relu) ReLUBackward(output, output_deriv);

  BiasGradient(output_deriv);

  cublasHandle_t handle; cublasCreate(&handle);
  const float alpha = 1.0f, beta_acc = 1.0f, beta_zero = 0.0f;

  const long long ld_b = (long long)S * N;   // distance between channel blocks in a TensorGEMM

  // weight gradient, per channel:  dW_cᵀ (P x M) += X_cᵀ (P x N) · dY (N x M)
  cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_T,
    P, M, N, &alpha,
    input._dev_data,        S,     ld_b,   // X_cᵀ: first P rows of each S-row block
    output_deriv._dev_data, ld_dy, 0,      // dY: shared by every channel
    &beta_acc,
    _gradient,              _ld,   S,      // dW_cᵀ: next channel is the next S-wide window of W
    C);

  // pass backwards, per channel:  dX_cᵀ (P x N) = W_cᵀ (P x M) · dYᵀ (M x N)
  cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N,
    P, N, M, &alpha,
    _dev_data,              _ld,   S,      // W_cᵀ: next S-wide window of W
    output_deriv._dev_data, ld_dy, 0,      // dYᵀ: shared
    &beta_zero,
    backward._dev_data,     S,     ld_b,   // dX_cᵀ: next channel is the next block
    C);

  cublasDestroy(handle);
}

// db += sum over images of dY. output_deriv must already be relu-masked. Accumulates into
// _bias_gradient like _gradient does, so ZeroGrad() between steps
void Linear2D::BiasGradient(const TensorGEMM& output_deriv) {
  const unsigned ld = output_deriv.imageSize();
  assert(output_deriv._channels == 1);
  assert(ld == biasSize());           // pad4(_out_size), so ld % 4 == 0

  const unsigned threads_per_block = 256;
  const unsigned num_vec4 = ld / 4;
  dim3 blocks( (num_vec4 + threads_per_block - 1) / threads_per_block, 1, 1 );
  dim3 threads( threads_per_block, 1, 1 );

  Kernels::LinearBiasGradient<<<blocks, threads>>>(
    output_deriv._dev_data,          // dY - already masked
    _bias_gradient,                  // db - biasSize() floats
    ld,                              // row stride of dY, one image per row
    output_deriv._num_images         // rows to sum
  );
  cudaDeviceSynchronize();
}


void Linear2D::Step(float lr, float momentum, float weight_decay) {
  SGDMomentumUpdate(_dev_data, _gradient,      _velocity,      totalSize(), lr, momentum, weight_decay);
  SGDMomentumUpdate(_bias,     _bias_gradient, _bias_velocity, biasSize(),  lr, momentum, weight_decay);
}

