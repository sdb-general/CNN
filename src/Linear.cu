#include "Linear.h"
#include "Tensor.h"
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

}

template<>
Tensor<float>& Linear2D<float>::FastMatVec( const Tensor<float>& input, Tensor<float>& output  ) {

  dim3 blocks(_out_size/32, input._num_images, 1);
  dim3 threads(32,32,1);
  Kernels::MatVec<<<blocks, threads>>>(_dev_data, input._dev_data, output._dev_data, _out_size, _in_size);
  cudaDeviceSynchronize();

  return output;
}

template<>
Tensor<float> Linear2D<float>::FastMatVec( const Tensor<float>& input ) {
  assert(!input._pad);
  Tensor<float> output(input._num_images, _out_size, 1, 1, true, input._pad);

  // call the other overload
  this->FastMatVec( input, output );

  return output;
}

template<>
Tensor<float>& Linear2D<float>::operator()(const Tensor<float>& input, Tensor<float>& output) {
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

template<>
Tensor<float> Linear2D<float>::operator()(const Tensor<float>& input) {
  // we need to flatten the input
  assert(!input._pad);
  assert(_in_size == input._width*input._height*input._channels);

  // 1 (wide) column, flattened. 1 channel
  Tensor<float> output(input._num_images, _out_size, 1, 1, true, input._pad);

  // call the other overload
  this->operator()(input, output);

  return output;
}

template<>
void Linear2D<float>::RandomFill() {
  Utils::RandomFill(_dev_data, totalSize());
}


template<>
Tensor<float> Linear2D<float>::Backward(const Tensor<float>& input, const Tensor<float>& output_deriv, Tensor<float>& gradient) {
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

  Tensor<float> backward(input._num_images, _in_size, 1, 1, true, input._pad);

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
