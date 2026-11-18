#include "ConvolutionGEMM.h"
#include "Convolution.h"
#include "TensorGEMM.h"
#include "Tensor.h"
#include "MatMul.h"
#include "ConvolutionGEMM_kernels.h"
#include <iostream>

// make another one later that takes a Tensor as an argument...
Convolution2DGEMM::Convolution2DGEMM(int kernel_size, int stride, int padding, int input_width, int in_channels, int out_channels)
: _size(kernel_size), _stride(stride), _padding(padding),
  _input_tensor_width(input_width),
  _in_channels(in_channels), _out_channels(out_channels),
  _output_tensor_width( 1 + ( input_width  + 2*padding - ( kernel_size-1 ) - 1 ) / stride )
{
  
  // It won't work in the init list
  _M = PadToBoundary( _out_channels, 128 );
  _K = PadToBoundary( kernel_size*kernel_size*_in_channels, 8 );
  _N = PadToBoundary(_output_tensor_width*_output_tensor_width, 4);

  // we need to populate this. Worry about that later.
  _dev_data = Utils::GetDeviceArray<float>( totalSize() );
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

// Allocating overloads: build the output TensorGEMM, then call the in-place versions.
TensorGEMM Convolution2DGEMM::operator()(Tensor& input) {
  TensorGEMM output( input._num_images, _output_tensor_width, _out_channels );
  this->operator()(input, output);
  return output;
}

TensorGEMM Convolution2DGEMM::operator()(TensorGEMM& input) {
  TensorGEMM output( input._num_images, _output_tensor_width, _out_channels );
  this->operator()(input, output);
  return output;
}

// Tensor -> TensorGEMM
void Convolution2DGEMM::operator()(Tensor& input, TensorGEMM& output) {
  assert((_N * input._num_images) % 128 == 0);
  assert(input._channels == _in_channels);
  assert(input._width    == _input_tensor_width);

  assert(output._num_images == input._num_images);
  assert(output._channels   == _out_channels);
  assert(output._width      == _output_tensor_width);
  assert(output.imageSize() == _N);

  // each X block consumes 128 cols from the fully constructed B matrix
  // each Y block consumes 128 rows from the fully constructed A matrix
  dim3 blocks((_N * input._num_images) / 128, _M / 128, 1);
  dim3 threads(32,8,1);

  Kernels::Convolution2DGEMM<<<blocks, threads>>>(
    _dev_data,              // A - the weight matrix, M x K
    input._dev_data,        // B - the input tensor (gathered from, not a real matrix)
    output._dev_data,       // C
    _size,                  // filter_size
    _in_channels,           // in_channels
    _M,                     // M - out_channels, padded to 128
    _K,                     // K - filter_size^2 * in_channels, padded to 8
    _output_tensor_width,   // output_image_size      - output WIDTH
    _N,                     // output_image_size_flat - pad(width^2, 4)
    input._width,           // input_width            - logical width, for the padding bounds check
    input._width_padding,   // input_row_stride       - Tensor rows are padded
    _stride,                // stride
    _padding,               // padding
    input.imageSize(),      // input_image_size_flat  - channel stride
    input._num_images       // batch_size
  );
  cudaDeviceSynchronize();
}

// TensorGEMM -> TensorGEMM
void Convolution2DGEMM::operator()(TensorGEMM& input, TensorGEMM& output) {
  assert((_N * input._num_images) % 128 == 0);
  assert(input._channels == _in_channels);
  assert(input._width    == _input_tensor_width);

  assert(output._num_images == input._num_images);
  assert(output._channels   == _out_channels);
  assert(output._width      == _output_tensor_width);
  assert(output.imageSize() == _N);

  dim3 blocks((_N * input._num_images) / 128, _M / 128, 1);
  dim3 threads(32,8,1);

  Kernels::Convolution2DGEMM_To_GEMM<<<blocks, threads>>>(
    _dev_data,              // A - the weight matrix, M x K
    input._dev_data,        // B - input TensorGEMM (gathered from, not a real matrix)
    output._dev_data,       // C
    _size,                  // filter_size
    _in_channels,           // in_channels
    _M,                     // M - out_channels, padded to 128
    _K,                     // K - filter_size^2 * in_channels, padded to 8
    _output_tensor_width,   // output_image_size      - output WIDTH
    _N,                     // output_image_size_flat - pad(width^2, 4)
    input._width,           // input_width            - logical width, for the padding bounds check
    input._width,           // input_row_stride       - TensorGEMM rows aren't padded
    _stride,                // stride
    _padding,               // padding
    input.imageSize(),      // input_image_size_flat  - pad(width^2, 4), stride between images
    input._num_images       // batch_size
  );
  cudaDeviceSynchronize();
}

// Weight gradient. input is the TensorGEMM that went into the forward pass,
// output_deriv is dL/dY in the same layout as the forward output.
// Writes every element of gradient, including the padded rows/cols, so it
// doesn't need clearing beforehand.
//
// Careful with naming: in this class _K is the padded tap count and _N is the
// output slot size. In the gradient GEMM those swap roles: taps are N (cols of dW)
// and output slots * batch are K (the summed dimension).
//
// And yeah, claude wrote the comment
void Convolution2DGEMM::WeightGradient(TensorGEMM& input, TensorGEMM& output_deriv, float* gradient) {
  constexpr unsigned BM = 64;
  constexpr unsigned BN = 64;
  constexpr unsigned BK = 8;

  assert(input._channels == _in_channels);
  assert(input._width    == _input_tensor_width);

  assert(output_deriv._num_images == input._num_images);
  assert(output_deriv._channels   == _out_channels);
  assert(output_deriv._width      == _output_tensor_width);
  assert(output_deriv.imageSize() == _N);

  assert(_M % BM == 0);                              // every block row of dW exists
  assert(_K % 8  == 0);                              // patches are wholly in or out, float4 aligned
  assert((_N * input._num_images) % BK == 0);        // no partial step along K

  // x blocks walk the taps (cols of dW), y blocks walk the out channels (rows of dW)
  dim3 blocks( (_K + BN - 1) / BN, _M / BM, 1 );
  dim3 threads( (BM/8) * (BN/8), 1, 1 );             // 64, flat

  Kernels::Convolution2DGEMMGradient<BM, BN, BK><<<blocks, threads>>>(
    input._dev_data,                  // X  - forward input (gathered from)
    output_deriv._dev_data,           // dY - plain load, already M x K
    gradient,                         // dW - same layout as the weights
    _out_channels,                    // out_channels  - real M
    _size * _size * _in_channels,     // N             - real tap count
    _K,                               // dW_row_stride - padded tap count
    _size,                            // filter_size
    _stride,                          // stride
    _padding,                         // padding
    _output_tensor_width,             // out_width
    _N,                               // out_slot      - pad(out_width^2, 4)
    input._width,                     // in_width
    input.imageSize(),                // in_slot       - pad(in_width^2, 4)
    input._num_images                 // batch_size
  );
  cudaDeviceSynchronize();
}
