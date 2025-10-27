#pragma once

// forward declaration
template <typename dtype>
struct Tensor;

template <typename dtype>
struct Linear2D{
  const int _in_size;  // cols
  const int _out_size; // rows
  const bool _with_relu;
  dtype* _dev_data;

  // one normal constructor and delete the rest
  Linear2D(int in_size, int out_size, bool with_relu=true);
  Linear2D() = delete;
  Linear2D(const Linear2D&) = delete;
  Linear2D(Linear2D&&) = delete;

  Linear2D& operator=(const Linear2D&)  = delete;
  Linear2D& operator=(const Linear2D&&) = delete;

  Tensor<dtype> operator()( const Tensor<dtype>& );
  void CopyToChannel(dtype* data);
  void Clear();

  inline size_t total_size() const { return _in_size*_out_size; }
};

template <typename dtype>
inline Linear2D<dtype>::Linear2D(int in_size, int out_size, bool with_relu)
  : _in_size(in_size), _out_size(out_size), _with_relu(with_relu)
{
  cudaMalloc((void**)&_dev_data, total_size() * sizeof(dtype));
}

template <typename dtype>
inline void Linear2D<dtype>::Clear() {
  if(_dev_data) cudaFree(_dev_data);
}

template <typename dtype>
inline void Linear2D<dtype>::CopyToChannel(dtype* src_data) {
  cudaMemcpy((void*)_dev_data, (void*)src_data, total_size()*sizeof(dtype), cudaMemcpyHostToDevice);
}

