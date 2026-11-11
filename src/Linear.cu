#include "Linear.h"
#include "Tensor.h"
#include "TensorGEMM.h"
#include "Utils.h"
#include <cassert>
#include <cublas_v2.h>

namespace Kernels{

// Need some assertions as the call site to make sure that everything is divisble correctly
// TODO: a lot of SMs are idle in this configuration. We could do some crazy stuff to
//   split up the K dimension among z-blocks, but I don't wanna do that.
__global__ void LinearGEMM(
  float* __restrict__ A,
  float* __restrict__ B,
  float* __restrict__ C,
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
  float regA[8] = {0};
  float regB[8] = {0};

  const unsigned A_row = threadIdx.y * 16 + threadIdx.x / 2; // + blockIdx.y * 128
  const unsigned A_col = threadIdx.x & 1; // this needs to be modified when we move across K blocks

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
    // load from A
    float4* tmp = reinterpret_cast<float4*>(A + K*(A_row + blockIdx.y * 128 ) + k_idx + 4*A_col);
    // now write into As. our smem rows are 128 wide
    As[ A_row + 128*(A_col*4 + 0) ] = tmp->x;
    As[ A_row + 128*(A_col*4 + 1) ] = tmp->y;
    As[ A_row + 128*(A_col*4 + 2) ] = tmp->z;
    As[ A_row + 128*(A_col*4 + 3) ] = tmp->w;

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

    // compute
    for (unsigned outer_idx=0; outer_idx<8; outer_idx++) {
      for (unsigned idx=0; idx<8; idx++) {
        regA[idx] = As[ 8*output_row_group + 128 * outer_idx + idx ];
        regB[idx] = Bs[ 8*output_col_group + 128 * outer_idx + idx ];
      }

      for (unsigned idy=0; idy<8; idy++) {
        for (unsigned idx=0; idx<8; idx++) {
          threadResults[ 8*idy + idx ] += regA[idy] * regB[idx];
        }
      }

    }
    __syncthreads();
  }

  // write back to C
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

      // epilogue goes here: + bias[m..m+3], then ReLU if _with_relu

      *reinterpret_cast<float4*>(C_image + m) = out;
    }
  }
}

}

Tensor& Linear2D::operator()(const Tensor& input, Tensor& output) {
  assert(!input._pad and !output._pad);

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
    _dev_data,        _in_size,       // W, seen as in x out col-major, transposed
    input._dev_data,  input_stride,   // X: in x N
    &beta,
    output._dev_data, output_stride   // Y: out x N
  );

  cublasDestroy(handle);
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
  Utils::RandomFill(_dev_data, totalSize());
}


void Linear2D::Backward(const Tensor& input, const Tensor& output_deriv, Tensor& backward) {
  assert(output_deriv._width == _out_size);
  assert(input._width == _in_size);
  assert(backward._width  == _in_size);
  assert(backward._height == _out_size);
  assert(!input._pad);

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
    _gradient,     _in_size);

  beta = 0.0;

  // next, we need to propagate the gradients backwards
  cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
    _in_size, input._num_images, _out_size,
    &alpha,
    _dev_data,              _in_size,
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
  assert(_in_size == input._channels * input.imageSize());

  if (input._channels == 1) {
    cublasHandle_t handle; cublasCreate(&handle);
    const float alpha(1.0), beta(0.0);

    // column-major view: X is in x N (one image per column, ld = imageSize),
    // W is stored out x in row-major = in x out column-major, so Y = W^T X
    cublasSgemm(
      handle,
      CUBLAS_OP_T, CUBLAS_OP_N,
      _out_size,            // m: rows of Y
      input._num_images,    // n: one column per image
      _in_size,             // k
      &alpha,
      _dev_data,         _in_size,              // W^T
      input._dev_data,   input.imageSize(),     // X
      &beta,
      output._dev_data,  output.imageSize()     // Y
    );

    cublasDestroy(handle);
    return output;
  }

  // K runs over the padded flattened index (channel * image_size + pixel), and the weights
  // are not padded yet, so each channel's pixel count must already be a multiple of 4
  assert(_in_size % 8 == 0);     // whole BK tiles, no k bounds on the A load
  assert(_out_size % 128 == 0);  // A loader has no row bounds check yet
  assert(input._num_images % 32 == 0);

  // x blocks over images, y blocks over output features
  dim3 blocks( (input._num_images + 127) / 128, _out_size / 128, 1 );
  dim3 threads(32, 8, 1);

  Kernels::LinearGEMM<<<blocks, threads>>>(
    _dev_data,            // A - weights, out x in
    input._dev_data,      // B - TensorGEMM, gathered as one image per row
    output._dev_data,     // C - one image per row
    _out_size,            // M
    _in_size,             // K
    input._num_images,    // N
    input._width,         // input_image_size
    input.imageSize(),    // input_image_size_flat
    input._num_images     // batch_size
  );
  cudaDeviceSynchronize();

  return output;
}

TensorGEMM Linear2D::operator()(TensorGEMM& input) {
  // TensorGEMM is square-only: store the _out_size features as a 1-channel
  // w x w "image" per row
  const int w = static_cast<int>(std::lround(std::sqrt(static_cast<double>(_out_size))));
  assert(w * w == _out_size);          // _out_size must be a perfect square for now

  TensorGEMM output(input._num_images, w, 1);

  // call the other overload
  this->operator()(input, output);

  return output;
}

void Linear2D::Backward(TensorGEMM& input, const TensorGEMM& output_deriv, TensorGEMM& backward) {
  const int S = input.imageSize();   // padded pixels per channel
  const int N = input._num_images;
  const int C = input._channels;
  const int M = _out_size;
  const int K = _in_size;

  // dY is a 1-channel TensorGEMM: row-major N x M, row stride pad4(M)
  const int ld_dy = output_deriv._image_size;

  assert(K == C * S);
  assert(output_deriv._num_images == N);
  assert(output_deriv._channels   == 1);
  assert(ld_dy == PadToBoundary(M, 4));

  // caller must size backward exactly like input
  assert(backward._num_images == N);
  assert(backward._channels   == C);
  assert(backward._width      == input._width);
  assert(backward.imageSize() == S);

  cublasHandle_t handle; cublasCreate(&handle);
  const float alpha = 1.0f, beta_acc = 1.0f, beta_zero = 0.0f;

  if (C > 1) {
    const long long ld_b = (long long)S * N;   // distance between channel blocks in a TensorGEMM

    // weight gradient, per channel:  dW_cᵀ (S x M) += X_cᵀ (S x N) · dY (N x M)
    cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_T,
      S, M, N, &alpha,
      input._dev_data,        S,     ld_b,   // X_cᵀ: next channel is the next stacked block
      output_deriv._dev_data, ld_dy, 0,      // dY: shared by every channel
      &beta_acc,
      _gradient,              K,     S,      // dW_cᵀ: next channel is the next S-wide window of W
      C);

    // pass backwards, per channel:  dX_cᵀ (S x N) = W_cᵀ (S x M) · dYᵀ (M x N)
    cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N,
      S, N, M, &alpha,
      _dev_data,              K,     S,      // W_cᵀ: next S-wide window of W
      output_deriv._dev_data, ld_dy, 0,      // dYᵀ: shared
      &beta_zero,
      backward._dev_data,     S,     ld_b,   // dX_cᵀ: next channel is the next stacked block
      C);
  }
  else {
    // one channel: X and dX are plain row-major N x K matrices (S == K)

    // weight gradient:  dWᵀ (K x M) += Xᵀ (K x N) · dY (N x M)
    cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T,
      K, M, N, &alpha,
      input._dev_data,        K,
      output_deriv._dev_data, ld_dy,
      &beta_acc,
      _gradient,              K);

    // pass backwards:  dXᵀ (K x N) = Wᵀ (K x M) · dYᵀ (M x N)
    cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
      K, N, M, &alpha,
      _dev_data,              K,
      output_deriv._dev_data, ld_dy,
      &beta_zero,
      backward._dev_data,     K);
  }

  cublasDestroy(handle);
}
