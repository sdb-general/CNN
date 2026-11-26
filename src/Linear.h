#pragma once
#include "Utils.h"

// forward declaration
struct Tensor;
struct TensorGEMM;

/*
  Weights are stored out x _ld, row-major. The input features are grouped into _in_channels
  blocks of _in_stride columns: the first _in_pixels columns of each block are real weights,
  the rest are padding. This matches a TensorGEMM, which pads every channel's pixels up to a
  multiple of 4, so the GEMM kernels can walk the padded K directly and keep their float4 loads.

  The padding columns are kept at exactly 0: they add nothing in the forward pass, and backward
  never writes their gradient, so they stay 0 through any update.
*/
struct Linear2D{
  const int _in_channels;
  const int _in_pixels;   // real features per channel
  const int _in_stride;   // padded features per channel, PadToBoundary(_in_pixels, 4)
  const int _in_size;     // real input features, _in_channels * _in_pixels
  const int _ld;          // row length of the stored weights, _in_channels * _in_stride
  const int _out_size;    // rows
  const bool _with_relu;
  float* _dev_data;

  // scratch space to store the gradient for this layer specifically. Same layout as _dev_data
  float* _gradient;
  float* _velocity      = nullptr;
  
  // one bias per output feature, padded to pad4(_out_size) with zeros: the same padding as a
  // 1-channel TensorGEMM output row, so the padded output features stay exactly zero
  // Regular Tensor path ignores the bias
  float* _bias = nullptr;
  float* _bias_gradient = nullptr;
  float* _bias_velocity = nullptr;

  // flat input of in_size features: a Tensor, or a 1-channel TensorGEMM. Only padding is at the end of the row
  Linear2D(int in_size, int out_size, bool with_relu=true);
  // input is a TensorGEMM of in_channels channels, each in_width x in_width
  Linear2D(int in_channels, int in_width, int out_size, bool with_relu);
  Linear2D() = delete;
  Linear2D(const Linear2D&) = delete;
  Linear2D(Linear2D&&) = delete;

  Linear2D& operator=(const Linear2D&)  = delete;
  Linear2D& operator=(const Linear2D&&) = delete;

  Tensor     operator()( const Tensor& );
  Tensor&    operator()( const Tensor&, Tensor& );
  TensorGEMM& operator()( TensorGEMM&, TensorGEMM& );
  TensorGEMM  operator()( TensorGEMM& );
  void CopyToDevice(float* data);                  // host data, packed out x _in_size

  // bias: _out_size real entries, padded to pad4(_out_size). The padding must stay zero
  inline size_t biasSize() const { return PadToBoundary(_out_size, 4); }
  void CopyBiasToDevice(const float* host_bias);   // host_bias holds _out_size floats
  void RandomFillBias();                           // real entries only, padding stays zero
  void ZeroBias();

  void ConvertFromLinear2D(const Linear2D& packed); // copy weights from an unpadded layer of the same shape
  void Clear();
  void RandomFill();

  Tensor Like(Tensor&) const;

  // output is this layer's (post-ReLU) forward output. When the layer has a fused ReLU,
  // output_deriv is masked in place with it before the gradients are computed
  void Backward(const Tensor& input, const Tensor& output, Tensor& output_deriv, Tensor& backward);
  void Backward(TensorGEMM& input, const TensorGEMM& output, TensorGEMM& output_deriv, TensorGEMM& backward);

  // db += sum over images of dY, into _bias_gradient. output_deriv must already be relu-masked.
  // TensorGEMM only: the Tensor path has no bias
  void BiasGradient(const TensorGEMM& output_deriv);

  // both gradients accumulate, so clear them between steps
  void ZeroGrad() const {
    cudaMemset( _gradient,      0, totalSizePadded() * sizeof(float) );
    cudaMemset( _bias_gradient, 0, biasSize()        * sizeof(float) );
  }

  void Step(float lr, float momentum, float weight_decay);

  // true when no column is padding, i.e. the weights are a plain out x _in_size matrix
  inline bool isPacked() const { return _ld == _in_size; }

  inline size_t totalSize() const { return (size_t)_in_size*_out_size; }   // real parameters
  inline size_t totalSizePadded() const { return (size_t)_ld*_out_size; }  // what's allocated

private:
  void Allocate();
  void ZeroPadding(float* data) const;
};

inline Linear2D::Linear2D(int in_size, int out_size, bool with_relu)
  : _in_channels(1), _in_pixels(in_size), _in_stride(PadToBoundary(in_size, 4)),
    _in_size(in_size), _ld(PadToBoundary(in_size, 4)),
    _out_size(out_size), _with_relu(with_relu)
{
  Allocate();
}

inline Linear2D::Linear2D(int in_channels, int in_width, int out_size, bool with_relu)
  : _in_channels(in_channels), _in_pixels(in_width*in_width), _in_stride(PadToBoundary(in_width*in_width, 4)),
    _in_size(in_channels*in_width*in_width), _ld(in_channels*PadToBoundary(in_width*in_width, 4)),
    _out_size(out_size), _with_relu(with_relu)
{
  Allocate();
}

// GetDeviceArray zeroes the memory, so the padding columns start at 0, and a fresh
// layer has no bias
inline void Linear2D::Allocate() {
  _dev_data      = Utils::GetDeviceArray<float>( totalSizePadded() );
  _gradient      = Utils::GetDeviceArray<float>( totalSizePadded() );
  _velocity      = Utils::GetDeviceArray<float>( totalSizePadded() );
  _bias          = Utils::GetDeviceArray<float>( biasSize() );
  _bias_gradient = Utils::GetDeviceArray<float>( biasSize() );
  _bias_velocity = Utils::GetDeviceArray<float>( biasSize() );
}

inline void Linear2D::Clear() {
  if(_dev_data) {
    cudaFree(_dev_data);
    _dev_data = nullptr;
  }
  if(_gradient) {
    cudaFree(_gradient);
    _gradient = nullptr;

  }
  if(_bias) {
    cudaFree(_bias);
    _bias = nullptr;
  }
  if(_bias_gradient) {
    cudaFree(_bias_gradient);
    _bias_gradient = nullptr;
  }
  if(_velocity) {
    cudaFree(_velocity);
    _velocity = nullptr;
  }
  if(_bias_velocity) {
    cudaFree(_bias_velocity);
    _bias_velocity = nullptr;
  }
}

// viewed as (_out_size * _in_channels) rows of _in_pixels, scattered into rows of _in_stride
inline void Linear2D::CopyToDevice(float* src_data) {
  cudaMemcpy2D(
    _dev_data, _in_stride*sizeof(float),
    src_data,  _in_pixels*sizeof(float),
    _in_pixels*sizeof(float), (size_t)_out_size*_in_channels,
    cudaMemcpyHostToDevice);
}
