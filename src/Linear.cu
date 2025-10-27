#include "Linear.h"
#include "Tensor.h"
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

