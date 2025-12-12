#pragma once
#include "Utils.h"

// forward declaration
template <typename dtype>
struct Tensor;

template <typename dtype>
struct Linear2D{
  const int _in_size;  // cols
  const int _out_size; // rows
  const int _in_padding;
  const int _out_padding;
  const bool _with_relu;
  dtype* _dev_data;

  bool _fast_matvec = false;

  // one normal constructor and delete the rest
  Linear2D(int in_size, int out_size, bool with_relu=true);
  Linear2D() = delete;
  Linear2D(const Linear2D&) = delete;
  Linear2D(Linear2D&&) = delete;

  Linear2D& operator=(const Linear2D&)  = delete;
  Linear2D& operator=(const Linear2D&&) = delete;

  Tensor<dtype>  operator()( const Tensor<dtype>& );
  Tensor<dtype>& operator()( const Tensor<dtype>&, Tensor<dtype>& );
  Tensor<dtype> FastMatVec( const Tensor<dtype>& );
  Tensor<dtype>& FastMatVec( const Tensor<dtype>&, Tensor<dtype>& );
  void CopyToDevice(dtype* data);
  void Clear();
  void RandomFill();

  Tensor<dtype> Like(Tensor<dtype>&) const;

  Tensor<dtype> Backward(const Tensor<dtype>& input, const Tensor<dtype>& output_deriv, Tensor<dtype>& gradient);

  inline size_t totalSize() const { return _in_size*_out_size; }
  inline size_t totalSizePadded() const { return _in_size*_out_size; }
};

template <typename dtype>
inline Linear2D<dtype>::Linear2D(int in_size, int out_size, bool with_relu)
  : _in_size(in_size), _out_size(out_size), _with_relu(with_relu),
    _in_padding(PadToBoundary(in_size)), _out_padding(PadToBoundary(out_size))
{
  _dev_data = Utils::GetDeviceArray<dtype>( totalSizePadded() );
}

template <typename dtype>
inline void Linear2D<dtype>::Clear() {
  if(_dev_data) {
    cudaFree(_dev_data);
    _dev_data = nullptr;
  }
}

template <typename dtype>
inline void Linear2D<dtype>::CopyToDevice(dtype* src_data) {
  cudaMemcpy((void*)_dev_data, (void*)src_data, totalSize()*sizeof(dtype), cudaMemcpyHostToDevice);
}

template <typename dtype>
inline Tensor<dtype> Linear2D<dtype>::Like(Tensor<dtype>& input) const {
  assert(input._height == 1);

  return Tensor<dtype>(input._num_images, _out_size, 1, input._channels);
}

