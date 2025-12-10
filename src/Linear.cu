#include "Linear.h"
#include "Tensor.h"
#include "Utils.h"
#include <cassert>
#include <cublas_v2.h>

template<>
Tensor<float> Linear2D<float>::operator()(const Tensor<float>& input) {
  // todo: add in the bit where we relu at the end

  // we need to flatten the input
  assert(_in_size == input._width*input._height*input._channels);

  cublasHandle_t handle; cublasCreate(&handle);

  // 1 (wide) column, flattened. 1 channel
  Tensor<float> output(input._num_images, _out_size, 1, 1);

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
void Linear2D<float>::RandomFill() {
  Utils::RandomFill(_dev_data, totalSize());
}

// this should be dl/gz * input^T
// so we have alpha = -mu
// beta = 1
// but saying that, we need to capture the output
// so we can pass that back through the network

/**
We can't update the weights one at a time. We have to average over the batch!

*/

template<>
Tensor<float> Linear2D<float>::Backward(const Tensor<float>& input, const Tensor<float>& output_deriv) {
  assert(output_deriv._width == _out_size);
  assert(input._width == _in_size);

  cublasHandle_t handle; cublasCreate(&handle);

  float alpha(1.0), beta(1.0);

  // this is a misnomer. We need to average these ones and update the underlying
  // matrix...
  Tensor<float> gradient(1, _in_size, _out_size, 1);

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

  gradient.CopyToHost();
  for (int i=0; i<gradient.totalSize(); i++) std::cout << gradient._host_data[i] << " ";
  std::cout << "\n";

  Tensor<float> backward(input._num_images, _in_size, 1, 1);

  beta = 0.0;

  // next, we need to propagate the gradients backwards
  for (int im=0; im<input._num_images; im++) {
    //                                      we have getters for all of this stuff now!!
    // float* input_ptr    = input._dev_data + im*input._width*input._height*input._channels;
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

  backward.CopyToHost();
  for (int i=0; i<backward.totalSize(); i++) std::cout << backward._host_data[i] << " ";
  std::cout << "\n";

  cublasDestroy(handle);

  // now subtract the gradient from the underlying array
  auto subtraction = [=] __device__ (int idx){ _dev_data[idx] -= gradient._dev_data[idx]; };
  Utils::LambdaKernel1DWrapper(subtraction, totalSize());

  return backward;
}
