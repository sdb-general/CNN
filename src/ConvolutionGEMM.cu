#include "ConvolutionGEMM.h"
#include "Convolution.h"
#include "TensorGEMM.h"
#include "Tensor.h"
#include "ConvolutionGEMM_kernels.h"
#include "MatMul.h"
#include "Convolution_kernels.h"
#include <iostream>

int ceiling_div(int a, int b) {
  return 1 + ( (a-1)/b );
}

// make another one later that takes a Tensor as an argument...
Convolution2DGEMM::Convolution2DGEMM(int kernel_size, int stride, int padding, int input_width, int in_channels, int out_channels, bool alloc_im2col, int num_images)
// : _M( PadToBoundary( _out_channels, 128 ) ),
  // _K( PadToBoundary( kernel_size*kernel_size*_in_channels, 8 ) ),
: _size(kernel_size), _stride(stride), _padding(padding),
  _input_tensor_width(input_width),
  _in_channels(in_channels), _out_channels(out_channels),
  _output_tensor_width( 1 + ( input_width  + 2*padding - ( kernel_size-1 ) - 1 ) / stride )
  // _N( PadToBoundary(_output_tensor_width*_output_tensor_width, 4) )
{
  
  // It won't work in the init list
  _M = PadToBoundary( _out_channels, 128 );
  _K = PadToBoundary( kernel_size*kernel_size*_in_channels, 8 );
  _N = PadToBoundary(_output_tensor_width*_output_tensor_width, 4);

  // we need to populate this. Worry about that later.
  _dev_data = Utils::GetDeviceArray<float>( totalSize() );
  
  if (alloc_im2col) {
    assert(num_images % 64 == 0);
    _tensor_im2col = Utils::GetDeviceArray<float>( _K * _N * num_images );
  }
}

void Convolution2DGEMM::ConvertFromConvolution2D(Convolution2D& conv) {
  assert(conv._size == _size);
  assert(conv._stride == _stride);
  assert(conv._padding == _padding);
  assert(conv._in_channels == _in_channels);
  assert(conv._out_channels == _out_channels);

  // each "row" is size^2 * in_channels wide, padded to 128
  // each col is just the number of out_channels, padded to 8

  if ( conv.totalSize() == this->totalSize()  ) {
    // We can just copy.
    // assert( conv.totalSize() == this->totalSize() );
    Utils::CopyDeviceToDevice<float>( _dev_data, conv._dev_data, totalSize() );
    return;
  }

  // else, we need to pad. Let's keep it simple. One block per row.
  dim3 blocks(_out_channels, 1, 1);
  dim3 threads(128, 1, 1);
  Kernels::ConvertConvolutionToGEMM<<<blocks, threads>>>( _dev_data, conv._dev_data, conv._size, conv._in_channels, _K );
}


// we want to write the operator that produces a tensor gemm... First we need to write
// the tensorgemm struct and give it some basic stuff
TensorGEMM Convolution2DGEMM::operator()(Tensor& input) {
  // allocate the output tensor
  TensorGEMM output( input._num_images, _output_tensor_width, _out_channels );

  // we need to do the im2col
  assert(input._width == 76);
  assert(input._num_images % 32 == 0);
  // run with 3 blocks. each should load <= 28 rows. And should therefore handle 12 output rows
  int out_rows_per_block = 12; // should be ceiling division
  int x_blocks = ceiling_div(input._width_padding, out_rows_per_block);

  dim3 blocks(3, input._channels, input._num_images);
  dim3 threads(32,4,1); // just try it out with 4 warps

  // TODO - remove this hardcoding
  Kernels::Im2Col2<5, 2, 0> <<< blocks, threads >>>(
    input._dev_data, _tensor_im2col, input._channels, input._width_padding, input.imageSize(),
    _N, _output_tensor_width, input._num_images, out_rows_per_block
  );
  cudaDeviceSynchronize();

  // now we can perform the gemm
  const unsigned x_blocks_gemm = _N*input._num_images / 128;
  const unsigned y_blocks_gemm = _M / 128;

  dim3 gemm_blocks(x_blocks_gemm,y_blocks_gemm,1);
  dim3 gemm_threads(256,1,1);
  Kernels::wangzyon::mysgemm_v7<128,128,8,8,8><<<gemm_blocks, gemm_threads>>>(_M, _N*input._num_images, _K, 1.0, _dev_data, _tensor_im2col, 0.0, output._dev_data);
  // Kernels::siboehm::MatMul<<<blocks, threads>>>(k1._M, k1._K, k1._N*64, k1._im2col_matrix, input._im2col, output_matmul._dev_data);
  cudaDeviceSynchronize();


  return output;
}
