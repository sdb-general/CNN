#pragma once

#include "Utils.h"
#include <cassert>

#include "Convolution.h"
#include "ConvolutionGEMM_kernels.h"

// forward declaration - I think we might have to include the entire header
// here actually...
template< int width > struct TensorGEMM;
struct Tensor;

// Yes it is crazy to template this, but we need this to get the smem
// size for the actual kernel correct.
//
// We don't actually need to inherit, since we don't use any of the methods
//
// My crazy plan is to write this for a kernel with known sizes anyway (i.e. something
// that looks like AlexNet), so we can get away with templating all this stuff...
template <  int kernel_size, int stride, int padding, int tensor_width  >
struct Convolution2DGEMM {
  unsigned _M, _N, _K;
  const int _in_channels;
  const int _out_channels;

  static constexpr int _output_tensor_width = 1 + ( tensor_width  + 2*padding - ( kernel_size-1 ) - 1 ) / stride;

  const int _size    = kernel_size;
  const int _stride  = stride;
  const int _padding = padding;

  // size of a row. Basically the number of columns.
  const int _row_size;
  // size of a column. Basically the number of rows.
  const int _col_size;

  float* _dev_data;
  bool _with_relu;
  bool _owns_data;

  Convolution2DGEMM() = delete;
  Convolution2DGEMM(int in_channels, int out_channels);
  Convolution2DGEMM(const Convolution2DGEMM&) = default;
  Convolution2DGEMM(Convolution2DGEMM&&) = default;

  Convolution2DGEMM& operator=(const Convolution2DGEMM&) = delete;
  Convolution2DGEMM& operator=(Convolution2DGEMM&&) = default;

  TensorGEMM<_output_tensor_width> operator()( Tensor& );
  TensorGEMM<_output_tensor_width> operator()( TensorGEMM<tensor_width>& );

  // Slight red herring
  inline size_t totalSize() const { return _row_size*_col_size; };

  void ConvertFromConvolution2D(Convolution2D&);

  void Clear() { if (_dev_data) cudaFree(_dev_data); }
};


template < int kernel_size, int stride, int padding, int tensor_width >
inline Convolution2DGEMM<kernel_size,stride,padding,tensor_width>::Convolution2DGEMM(int in_channels, int out_channels)
: _in_channels(in_channels), _out_channels(out_channels),
  _row_size( PadToBoundary( kernel_size*kernel_size*_in_channels, 8 ) ),
  _col_size( PadToBoundary( _out_channels, 128 ) )
{
  // we need to populate this. Worry about that later.
  _dev_data = Utils::GetDeviceArray<float>( totalSize() );
}


template < int kernel_size, int stride, int padding, int tensor_width >
inline void Convolution2DGEMM<kernel_size,stride,padding,tensor_width>::ConvertFromConvolution2D(Convolution2D& conv) {
  assert(conv._size == kernel_size);
  assert(conv._stride == stride);
  assert(conv._padding == padding);
  assert(conv._in_channels == _in_channels);
  assert(conv._out_channels == _out_channels);

  // each "row" is size^2 * in_channels wide, padded to 128
  // each col is just the number of out_channels, padded to 8

  if ( conv.totalSize() == this->totalSize()  ) {
    // We can just copy.
    // assert( conv.totalSize() == this->totalSize() );
    Utils::CopyDeviceToDevice( _dev_data, conv._dev_data, totalSize() );
    return;
  }

  // else, we need to pad. Let's keep it simple. One block per row.
  dim3 blocks(_out_channels, 1, 1);
  dim3 threads(128, 1, 1);
  Kernels::ConvertConvolutionToGEMM<<<blocks, threads>>>( _dev_data, conv._dev_data, conv._size, conv._in_channels, _row_size );
}

