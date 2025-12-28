#pragma once

#include "Utils.h"

#if defined(NDEBUG)
#pragma message "ndebug"
#elif defined(DEBUG)
#pragma message "debug"
#endif

// forward declaration
template <typename dtype>
struct Tensor;

template <typename dtype>
struct Convolution2D {
  const int _in_channels;
  const int _out_channels;
  const int _size;
  const int _stride = 1;
  dtype* _dev_data;
  dtype* _host_data;
  bool   _with_relu;
  bool _owns_data;

  Convolution2D(int in_channels, int out_channels, int size, bool with_relu=true, int stride=1, bool alloc=true);
  Convolution2D() = delete;
  Convolution2D(const Convolution2D&) = default;
  Convolution2D(Convolution2D&&) = default;
  
  Convolution2D& operator=(const Convolution2D&) = delete;
  Convolution2D& operator=(Convolution2D&&) = default;

  // Returns reference to the output
  Tensor<dtype>& operator()( const Tensor<dtype>& in, Tensor<dtype>& out );
  // Returns freshly created one
  Tensor<dtype>  operator()( const Tensor<dtype>& in );
  
  Tensor<dtype>& FullConvolution( const Tensor<dtype>& in, Tensor<dtype>& out );
  Tensor<dtype>  FullConvolution( const Tensor<dtype>& in );

  void CopyToDevice(dtype* data);
  void CopyToDevice();
  void CopyToHost();
  void RandomFill();
  void Clear();

  Convolution2D<dtype> Flip();

  // for now, drop the return stuff. We just need to calculate the gradients first
  Tensor<dtype> Backward(Tensor<float>& input, Tensor<float>& output_deriv);

  inline size_t totalSize() const {return _in_channels * _out_channels * _size * _size;}

  inline dtype* __host__ __device__ kernelStart(size_t index) const
    { return _dev_data + index * _in_channels * _size * _size; }

  inline dtype* __host__ __device__ filterStart(size_t kernel_index, size_t channel_index) const
    { return kernelStart(kernel_index) + channel_index*_size*_size; }
};

template <typename dtype>
inline Convolution2D<dtype>::Convolution2D(int in_channels, int out_channels, int size, bool with_relu, int stride, bool alloc)
  : _in_channels(in_channels), _out_channels(out_channels), _size(size), _with_relu(with_relu), _stride(stride), _owns_data(alloc)
{
  if(alloc) {
    _dev_data = Utils::GetDeviceArray<dtype>( totalSize() );
    _host_data = new dtype[totalSize()];
  }
}

template <typename dtype>
inline void Convolution2D<dtype>::Clear() {
  assert(_owns_data);
  if(_dev_data) cudaFree(_dev_data);
  if(_host_data) delete[] _host_data;
}

template <typename dtype>
inline void Convolution2D<dtype>::CopyToDevice(dtype* src_data) {
  cudaMemcpy((void*)_dev_data, (void*)src_data, totalSize()*sizeof(dtype), cudaMemcpyHostToDevice);
}

template <typename dtype>
inline void Convolution2D<dtype>::CopyToDevice() {
  assert(_host_data);
  cudaMemcpy((void*)_dev_data, (void*)_host_data, totalSize()*sizeof(dtype), cudaMemcpyHostToDevice);
}

template <typename dtype>
inline void Convolution2D<dtype>::CopyToHost() {
  assert(_host_data);
  cudaMemcpy((void*)_host_data, (void*)_dev_data, totalSize()*sizeof(dtype), cudaMemcpyDeviceToHost);
}


/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
/*                                         maxpool                                                */
/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/

template <typename dtype>
Tensor<dtype> MaxPool2D(Tensor<dtype>&);

template <typename dtype>
Tensor<dtype> MaxPool2DLoss(Tensor<dtype>& input, Tensor<dtype>& out_loss);
