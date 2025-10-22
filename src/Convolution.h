#pragma once

// forward declaration
template <typename dtype>
struct Tensor;

template <typename dtype>
struct Convolution2D {
  // hold on the stack, copy the whole thing to device when 
  const int _in_channels;
  const int _out_channels;
  const int _size;
  const int _stride = 1;
  dtype* _dev_data;
  dtype* _host_data;
  bool   _with_relu;

  Convolution2D(int in_channels, int out_channels, int size, bool with_relu=true);
  Convolution2D() = delete;
  Convolution2D(const Convolution2D&);
  Convolution2D(Convolution2D&&) = default;
  
  Convolution2D& operator=(const Convolution2D&) = delete;
  Convolution2D& operator=(Convolution2D&&) = default;

  Tensor<dtype> operator()( const Tensor<dtype>& );

  void CopyToChannel(dtype* data);
  void Clear();

  inline size_t total_size() const {return _in_channels * _out_channels * _size * _size;}
};

template <typename dtype>
inline Convolution2D<dtype>::Convolution2D(int in_channels, int out_channels, int size, bool with_relu)
  : _in_channels(in_channels), _out_channels(out_channels), _size(size), _with_relu(with_relu)
{
  cudaMalloc((void**)&_dev_data, total_size() * sizeof(dtype));
  _host_data = new dtype[total_size()];
}

template <typename dtype>
inline void Convolution2D<dtype>::Clear() {
  if(_dev_data) cudaFree(_dev_data);
  if(_host_data) delete[] _host_data;
}

template <typename dtype>
inline void Convolution2D<dtype>::CopyToChannel(dtype* src_data) {
  cudaMemcpy((void*)_dev_data, (void*)src_data, total_size()*sizeof(dtype), cudaMemcpyHostToDevice);
}


/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
/*                                         maxpool                                                */
/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/

template <typename dtype>
Tensor<dtype> MaxPool2D(Tensor<dtype>&);
