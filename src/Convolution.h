#pragma once

#include "Utils.h"

// forward declaration
struct Tensor;

struct Convolution2D {
  const int _in_channels;
  const int _out_channels;
  const int _size;
  const int _stride = 1;
  const int _padding = 0;
  float* _dev_data = nullptr;
  float* _host_data = nullptr;
  float* _im2col_matrix = nullptr;
  bool   _with_relu;
  bool _owns_data;

  unsigned _M, _N, _K;

  Convolution2D(int in_channels, int out_channels, int size, bool with_relu=true, int stride=1, bool alloc=true, int padding=0);
  Convolution2D() = delete;
  Convolution2D(const Convolution2D&) = default;
  Convolution2D(Convolution2D&&) = default;
  
  Convolution2D& operator=(const Convolution2D&) = delete;
  Convolution2D& operator=(Convolution2D&&) = default;

  // Returns reference to the output
  Tensor& operator()( const Tensor& in, Tensor& out );
  // Returns freshly created one
  Tensor  operator()( const Tensor& in );

  // additional version to use the faster smem kernel
  Tensor& FastConv( const Tensor& in, Tensor& out );

  void CopyToDevice(float* data);
  void CopyToDevice();
  void CopyToHost();
  void RandomFill();
  void Clear();

  // Returns empty tensor, same size as the output should be
  Tensor Like(Tensor&) const;

  Convolution2D Flip();

  // Create Im2Col for later use in GEMM. Note this doesn't really do anything special,
  // as the layout is identical. We use it anyway, since it makes sure that each of
  // the filters gets its own cache line, or at least its own sector...
  void CreateIm2ColConvMatrix(Tensor& input);
  void CreateIm2ColTensorMatrix(Tensor& input);

  Tensor Backward(Tensor& input, Tensor& output_deriv, Tensor& gradient);

  inline size_t totalSize() const {return _in_channels * _out_channels * _size * _size;}

  inline float* __host__ __device__ kernelStart(size_t index) const
    { return _dev_data + index * _in_channels * _size * _size; }

  inline float* __host__ __device__ filterStart(size_t kernel_index, size_t channel_index) const
    { return kernelStart(kernel_index) + channel_index*_size*_size; }
};

inline Convolution2D::Convolution2D(int in_channels, int out_channels, int size, bool with_relu, int stride, bool alloc, int padding)
  : _in_channels(in_channels), _out_channels(out_channels), _size(size), _with_relu(with_relu), _stride(stride), _owns_data(alloc), _padding(padding)
{
  if(alloc) {
    _dev_data = Utils::GetDeviceArray<float>( totalSize() );
    _host_data = new float[totalSize()];
  }
}

inline void Convolution2D::Clear() {
  assert(_owns_data);
  if(_dev_data) {
    cudaFree(_dev_data);
    _dev_data = nullptr;
  }
  if(_host_data) {
    delete[] _host_data;
    _host_data = nullptr;
  }
  if(_im2col_matrix) {
    cudaFree(_im2col_matrix);
    _im2col_matrix = nullptr;
  }
}

inline void Convolution2D::CopyToDevice(float* src_data) {
  cudaMemcpy((void*)_dev_data, (void*)src_data, totalSize()*sizeof(float), cudaMemcpyHostToDevice);
}

inline void Convolution2D::CopyToDevice() {
  assert(_host_data);
  cudaMemcpy((void*)_dev_data, (void*)_host_data, totalSize()*sizeof(float), cudaMemcpyHostToDevice);
}

inline void Convolution2D::CopyToHost() {
  assert(_host_data);
  cudaMemcpy((void*)_host_data, (void*)_dev_data, totalSize()*sizeof(float), cudaMemcpyDeviceToHost);
}


