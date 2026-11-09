#include "Linear.h"
#include "Tensor.h"
#include "TensorGEMM.h"
#include "Utils.h"
#include <cassert>
#include <cublas_v2.h>

namespace Kernels{

// we have one matrix, but a lot of images. So each x block and y block should load the same "square"
// in the matrix

// i'm hardcoding 32 and 1024 in here for now
__global__ void MatVec(const float* __restrict__ M, const float* __restrict__ v, float* __restrict__ y, int rows, int cols) {
  // bid handles the up-down tile
  int bid_x = blockIdx.x; int tid_x = threadIdx.x;
  // y block handles the image offset
  int bid_y = blockIdx.y; int tid_y = threadIdx.y;

  // two arrays for the shared stuff. We can see if it's faster without
  // __shared__ float v_shared[32];
  __shared__ float y_shared[1024];
  y_shared[tid_y * 32 + tid_x] = 0.0f;
  __syncthreads();

  for (int tile=0; tile<cols/32; tile++) {
    /*
    Rationale. We have tiles of width 32. Each y-block handles a tile
      32 rows below, hence the bid_y offset. Within each block, the subsequent
      y threads handle subsequent rows. And finally, we need to move to the
      right by 32 elements each tile
    */
    const float* M_start = M + bid_x*cols*32 + tid_y*cols + tile*32;
    const float* v_start = v + bid_y*cols + tile*32;

    y_shared[ tid_y*32+tid_x ] += M_start[tid_x] * v_start[tid_x];
  }

  __syncthreads();
  // now perform reduction on each row of the y_shared
  for (unsigned int s=16; s>0; s>>=1) {
    if (tid_x<s) y_shared[tid_y*32+tid_x] += y_shared[tid_y*32+tid_x + s];
    __syncthreads();
  }

  // we have accumulated into the left-most part of the shared memory bank, so
  // these 32 accesses are serialised. Fix that one later

  if (tid_y==0) {
    y[ blockIdx.y*rows + blockIdx.x*32 + tid_x ] = y_shared[ tid_x*32 ];
  }

}

// Need some assertions as the call site to make sure that everything is divisble correctly
__global__ void Linear(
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

Tensor& Linear2D::FastMatVec( const Tensor& input, Tensor& output  ) {

  dim3 blocks(_out_size/32, input._num_images, 1);
  dim3 threads(32,32,1);
  Kernels::MatVec<<<blocks, threads>>>(_dev_data, input._dev_data, output._dev_data, _out_size, _in_size);
  cudaDeviceSynchronize();

  return output;
}

Tensor Linear2D::FastMatVec( const Tensor& input ) {
  assert(!input._pad);
  Tensor output(input._num_images, _out_size, 1, 1, true, input._pad);

  // call the other overload
  this->FastMatVec( input, output );

  return output;
}

Tensor& Linear2D::operator()(const Tensor& input, Tensor& output) {
  assert(!input._pad and !output._pad);

  // TODO: re-introduce the assert!!!

  cublasHandle_t handle; cublasCreate(&handle);

  float alpha(1.0), beta(0.0);

  // loop over each image, doing a matvec on each
  for (int im=0; im<input._num_images; im++) {
    float* input_image  = input._dev_data + im*input._width*input._height*input._channels;
    float* output_image = output._dev_data + im*output._width*output._height*output._channels;
    
    cublasSgemv(
      handle,
      CUBLAS_OP_T,
      _in_size,
      _out_size,
      &alpha,
      _dev_data, _in_size,
      input_image, 1,
      &beta,
      output_image, 1
    );

  }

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


Tensor Linear2D::Backward(const Tensor& input, const Tensor& output_deriv, Tensor& gradient) {
  assert(output_deriv._width == _out_size);
  assert(input._width == _in_size);
  assert(gradient._width  == _in_size);
  assert(gradient._height == _out_size);
  assert(!input._pad);

  cublasHandle_t handle; cublasCreate(&handle);

  float alpha(1.0), beta(1.0);

  // NOTE BETA = 1.0 EFFECTIVELY DOES REDUCTION IN-PLACE!

  // loop over each image, calculate derivative for each
  for (int im=0; im<input._num_images; im++) {
    //                                      we have getters for all of this stuff now!!
    float* input_ptr    = input._dev_data + im*input._width*input._height*input._channels;
    float* deriv_ptr    = output_deriv._dev_data + im*output_deriv._width*output_deriv._height*output_deriv._channels;
    float* gradient_ptr = gradient._dev_data; //+ im*gradient._width*gradient._height*gradient._channels;
    
    cublasSgemm(
      handle,
      CUBLAS_OP_N, CUBLAS_OP_N,
      _in_size,
      _out_size,
      1,
      &alpha,
      input_ptr, _in_size,
      deriv_ptr, 1,
      &beta,
      gradient_ptr, _in_size
    );

  }

  Tensor backward(input._num_images, _in_size, 1, 1, true, input._pad);

  beta = 0.0;

  // next, we need to propagate the gradients backwards
  for (int im=0; im<input._num_images; im++) {
    //                                      we have getters for all of this stuff now!!
    float* deriv_ptr    = output_deriv._dev_data + im*output_deriv._width*output_deriv._height*output_deriv._channels;
    float* backward_ptr = backward._dev_data + im*backward._width*backward._height*backward._channels;

    cublasSgemm(
      handle,
      CUBLAS_OP_N, CUBLAS_OP_N,
      _in_size,
      1,
      _out_size,
      &alpha,
      _dev_data, _in_size,
      deriv_ptr, _out_size,
      &beta,
      backward_ptr, _in_size
    );
  }

  cublasDestroy(handle);

  // now subtract the gradient from the underlying array
  // auto subtraction = [=] __device__ (int idx){ _dev_data[idx] -= gradient._dev_data[idx]; };
  // Utils::LambdaKernel1DWrapper(subtraction, totalSize());

  return backward;
}

// Batched forward pass straight from a TensorGEMM (e.g. the output of Convolution2DGEMM).
// Output is a regular unpadded Tensor, one image per row.
Tensor Linear2D::operator()(TensorGEMM& input) {
  // K runs over the padded flattened index (channel * image_size + pixel), and the weights
  // are not padded yet, so each channel's pixel count must already be a multiple of 4
  assert(_in_size == input._channels * input.imageSize());
  assert(_in_size % 8 == 0);     // whole BK tiles, no k bounds on the A load
  assert(_out_size % 128 == 0);  // A loader has no row bounds check yet
  assert(input._num_images % 32 == 0);

  Tensor output(input._num_images, _out_size, 1, 1, true, false);

  // x blocks over images, y blocks over output features
  dim3 blocks( (input._num_images + 127) / 128, _out_size / 128, 1 );
  dim3 threads(32, 8, 1);

  Kernels::Linear<<<blocks, threads>>>(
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
