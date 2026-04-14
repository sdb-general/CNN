#pragma once

#include "Utils.h"
#include <cassert>

// forward declaration - I think we might have to include the entire header
// here actually...
struct TensorGEMM;
struct Tensor;
struct Convolution2D;

/*
  TODO: I WANNA PIVOT AGAIN!!!
    - No templating the Convolution / Tensor classes
    - The kernels can be templated, and we produce a big LUT for them at compile time
    - Then we write a wrapper which fetches the right thing at runtime.
    - Test first, add to LUT later!!!!!

  This is the way I want to design this struct:
    - I want to store the im2col intermediate pointer in this struct!!
    - We can allocate it ahead of time
    - We just need to populate with the elements of the relevant tensor when they come in

    - We do lock in the size of the input tensor when we call the constructor. This is intentional,
      and means we can do most of the heavy memory allocation early on.
*/

struct Convolution2DGEMM {
  // _M is the number of rows of A, and _K is the number of cols of A (the common dimension).
  // _N is the number of cols of B, and should be set by the size of the tensor.
  int _M, _N, _K;
  const int _in_channels;
  const int _out_channels;

  const int _input_tensor_width;
  const int _output_tensor_width;

  const int _size;
  const int _stride;
  const int _padding;

  float* _dev_data;
  float* _tensor_im2col;
  bool _with_relu;
  bool _owns_data;

  Convolution2DGEMM() = delete;
  Convolution2DGEMM(int kernel_size, int stride, int padding, int input_width, int in_channels, int out_channels, bool alloc_im2col=true, int num_images=64);
  Convolution2DGEMM(TensorGEMM&);
  Convolution2DGEMM(const Convolution2DGEMM&) = default;
  Convolution2DGEMM(Convolution2DGEMM&&) = default;

  Convolution2DGEMM& operator=(const Convolution2DGEMM&) = delete;
  Convolution2DGEMM& operator=(Convolution2DGEMM&&) = default;

  // This one takes a normal tensor, performs im2col conversion on it, and produces a Tensor in GEMM format
  TensorGEMM operator()( Tensor& );
  // Same as above, but we take a reference to a TensorGEMM that has already been allocated
  void operator()( Tensor&, TensorGEMM& );

  // Same as the first one, but we have to use a slightly different im2col kernel
  TensorGEMM operator()( TensorGEMM& );
  // Same as above, but we pre-allocate the TensorGEMM.
  void operator()( TensorGEMM&, TensorGEMM& );

  // Slight red herring.
  inline size_t totalSize() const { return _M*_K; };

  void ConvertFromConvolution2D(Convolution2D&);

  void Clear() { if (_dev_data) cudaFree(_dev_data); }

  void AllocIm2ColMatrix();
};


