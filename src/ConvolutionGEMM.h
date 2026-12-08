#pragma once

#include "Utils.h"
#include <cassert>

// forward declarations
struct TensorGEMM;
struct Tensor;
struct Convolution2D;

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

  const bool _with_relu;

  float* _dev_data;

  // dL/dW, same layout as _dev_data (_M x _K, padding zero). Accumulates: ZeroGrad() between steps
  float* _gradient = nullptr;
  // momentum buffer, same shape as _dev_data. Takes running average of the gradients over previous steps.
  // each step we do v = current_gradient + beta * v, beta < 1.
  float* _velocity = nullptr;

  // one bias per output channel, padded to _M with zeros, so every 128-row tile has an
  // entry for each row it writes, and the padded output rows stay exactly zero
  float* _bias = nullptr;
  float* _bias_gradient = nullptr;
  float* _bias_velocity = nullptr;

  // bias: _out_channels real entries, padded to _M. The padding must stay zero
  inline size_t biasSize() const { return _M; }
  void CopyBiasToDevice(const float* host_bias);   // host_bias holds _out_channels floats
  void RandomFillBias();                           // real entries only, padding stays zero
  void ZeroBias();


  // W block-transposed for the backward pass: _M_backprop x _K_backprop, padding zeroed.
  // Rebuilt from _dev_data by ShuffleWeights().
  float* _backprop_weights = nullptr;
  int    _M_backprop;   // in_channels, padded to 128
  int    _K_backprop;   // out_channels * size^2, padded to 8

  // split-K factor for the weight gradient (its gridDim.z). 0 picks one from the SM count
  // (WeightGradientSplits in ConvolutionGEMM.cu). Set it to tune, or to 1 for deterministic dW
  unsigned _weight_grad_splits = 0;

  Convolution2DGEMM() = delete;
  Convolution2DGEMM(int kernel_size, int stride, int padding, int input_width, int in_channels, int out_channels, bool with_relu=false);
  Convolution2DGEMM(const Convolution2DGEMM&) = default;
  Convolution2DGEMM(Convolution2DGEMM&&) = default;

  Convolution2DGEMM& operator=(const Convolution2DGEMM&) = delete;
  Convolution2DGEMM& operator=(Convolution2DGEMM&&) = default;

  TensorGEMM operator()( Tensor& );
  TensorGEMM operator()( TensorGEMM& );
  void operator()( Tensor&, TensorGEMM& );
  void operator()( TensorGEMM&, TensorGEMM& );

  // _gradient += dY x im2col(X)^T
  void WeightGradient( TensorGEMM& input, TensorGEMM& output_deriv );

  // _bias_gradient += sum of dY over every real (image, pixel). The padding is never
  // written, so it stays zero. output_deriv must already be relu-masked
  void BiasGradient( TensorGEMM& output_deriv );

  // both parameter gradients accumulate, so clear them between steps
  void ZeroGrad() const {
    cudaMemset( _gradient,      0, totalSize() * sizeof(float) );
    cudaMemset( _bias_gradient, 0, biasSize()  * sizeof(float) );
  }

  // rebuild _backprop_weights from the current _dev_data
  void ShuffleWeights();

  // dX = shuffled(W) x gather(dY). input_deriv is shaped like this layer's input
  void       InputGradient( TensorGEMM& output_deriv, TensorGEMM& input_deriv );
  TensorGEMM InputGradient( TensorGEMM& output_deriv );

  // Full backward pass for this layer. output is this layer's (post-ReLU) forward output:
  // when the layer has a fused ReLU, output_deriv is masked in place with it first, so the
  // weight gradient and the passback both see the masked gradient. WeightGradient and
  // InputGradient stay pure GEMMs, so they can still be called (and tested) on their own.
  // The parameter gradients accumulate into _gradient / _bias_gradient; input_deriv is
  // overwritten.
  void Backward( TensorGEMM& input, const TensorGEMM& output, TensorGEMM& output_deriv,
                 TensorGEMM& input_deriv );

  void Step(float lr, float momentum, float weight_decay);

  // Slight red herring.
  inline size_t totalSize() const { return _M*_K; };

  void ConvertFromConvolution2D(Convolution2D&);

  void Clear() {
    if (_dev_data)         cudaFree(_dev_data);
    if (_gradient)         cudaFree(_gradient);
    if (_velocity)         cudaFree(_velocity);
    if (_backprop_weights) cudaFree(_backprop_weights);
    if (_bias)             cudaFree(_bias);
    if (_bias_gradient)    cudaFree(_bias_gradient);
    if (_bias_velocity)    cudaFree(_bias_velocity);
  }
};
