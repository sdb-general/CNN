#pragma once
#include "Utils.h"

// forward declaration
struct Tensor;
struct TensorGEMM;

struct Linear2D{
  const int _in_size;  // cols
  const int _out_size; // rows
  const int _in_padding;
  const int _out_padding;
  const bool _with_relu;
  float* _dev_data;

  // scratch space to store the gradient for this layer specifically
  float* _gradient;

  bool _fast_matvec = false;

  // one normal constructor and delete the rest
  Linear2D(int in_size, int out_size, bool with_relu=true);
  Linear2D() = delete;
  Linear2D(const Linear2D&) = delete;
  Linear2D(Linear2D&&) = delete;

  Linear2D& operator=(const Linear2D&)  = delete;
  Linear2D& operator=(const Linear2D&&) = delete;

  Tensor     operator()( const Tensor& );
  Tensor&    operator()( const Tensor&, Tensor& );
  TensorGEMM& operator()( TensorGEMM&, TensorGEMM& );
  TensorGEMM  operator()( TensorGEMM& );
  void CopyToDevice(float* data);
  void Clear();
  void RandomFill();

  Tensor Like(Tensor&) const;

  void Backward(const Tensor& input, const Tensor& output_deriv, Tensor& backward);
  void Backward(TensorGEMM& input, const TensorGEMM& output_deriv, TensorGEMM& backward);
  void ZeroGrad() const { cudaMemset( _gradient, 0, totalSizePadded() * sizeof(float) ); }

  inline size_t totalSize() const { return _in_size*_out_size; }
  inline size_t totalSizePadded() const { return _in_size*_out_size; }
};

inline Linear2D::Linear2D(int in_size, int out_size, bool with_relu)
  : _in_size(in_size), _out_size(out_size), _with_relu(with_relu),
    _in_padding(PadToBoundary(in_size)), _out_padding(PadToBoundary(out_size))
{
  _dev_data = Utils::GetDeviceArray<float>( totalSizePadded() );
  _gradient = Utils::GetDeviceArray<float>( totalSizePadded() );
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
}

inline void Linear2D::CopyToDevice(float* src_data) {
  cudaMemcpy((void*)_dev_data, (void*)src_data, totalSize()*sizeof(float), cudaMemcpyHostToDevice);
}
