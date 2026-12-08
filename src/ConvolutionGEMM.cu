#include "ConvolutionGEMM.h"
#include "Convolution.h"
#include "TensorGEMM.h"
#include "Tensor.h"
#include "MatMul.h"
#include "ConvolutionGEMM_kernels.h"
#include "ReLU.h"
#include "Optimiser.h"
#include <iostream>
#include <algorithm>

// make another one later that takes a Tensor as an argument...
Convolution2DGEMM::Convolution2DGEMM(int kernel_size, int stride, int padding, int input_width, int in_channels, int out_channels, bool with_relu)
: _size(kernel_size), _stride(stride), _padding(padding),
  _input_tensor_width(input_width),
  _in_channels(in_channels), _out_channels(out_channels),
  _output_tensor_width( 1 + ( input_width  + 2*padding - ( kernel_size-1 ) - 1 ) / stride ),
  _with_relu(with_relu)
{
  
  // It won't work in the init list
  _M = PadToBoundary( _out_channels, 128 );
  _K = PadToBoundary( kernel_size*kernel_size*_in_channels, 8 );
  _N = PadToBoundary(_output_tensor_width*_output_tensor_width, 4);

  // we need to populate this. Worry about that later.
  _dev_data = Utils::GetDeviceArray<float>( totalSize() );

  // zeroed by GetDeviceArray: a fresh layer has no bias, the gradients start cleared,
  // and all the padding starts at zero
  _gradient      = Utils::GetDeviceArray<float>( totalSize() );
  _velocity      = Utils::GetDeviceArray<float>( totalSize() );
  _bias          = Utils::GetDeviceArray<float>( biasSize() );
  _bias_gradient = Utils::GetDeviceArray<float>( biasSize() );
  _bias_velocity = Utils::GetDeviceArray<float>( biasSize() );


  _M_backprop = PadToBoundary( _in_channels, 128 );
  _K_backprop = PadToBoundary( kernel_size*kernel_size*_out_channels, 8 );

  // zeroed by GetDeviceArray. The shuffle never writes the padding, so it stays zero
  _backprop_weights = Utils::GetDeviceArray<float>( _M_backprop * _K_backprop );
}

void Convolution2DGEMM::ConvertFromConvolution2D(Convolution2D& conv) {
  assert(conv._size == _size);
  assert(conv._stride == _stride);
  assert(conv._padding == _padding);
  assert(conv._in_channels == _in_channels);
  assert(conv._out_channels == _out_channels);

  if ( conv.totalSize() == this->totalSize() ) {
    // no padding: just copy
    Utils::CopyDeviceToDevice<float>( _dev_data, conv._dev_data, totalSize() );
  }
  else {
    // pad: one block per row
    dim3 blocks(_out_channels, 1, 1);
    dim3 threads(128, 1, 1);
    Kernels::ConvertConvolutionToGEMM<<<blocks, threads>>>( _dev_data, conv._dev_data, conv._size, conv._in_channels, _K );
  }

  // new weights: rebuild the block-transposed copy InputGradient reads
  ShuffleWeights();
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
  assert(output.rows() >= _M);   // StoreCTile writes _M rows

  // each X block consumes 128 cols from the fully constructed B matrix
  // each Y block consumes 128 rows from the fully constructed A matrix
  dim3 blocks((_N * input._num_images) / 128, _M / 128, 1);
  dim3 threads(32,8,1);

  if (_with_relu) {
    Kernels::Convolution2DGEMM<true><<<blocks, threads>>>(
      _dev_data,              // A - the weight matrix, M x K
      input._dev_data,        // B - the input tensor (gathered from, not a real matrix)
      output._dev_data,       // C
      _bias,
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
  }
  else {
    Kernels::Convolution2DGEMM<false><<<blocks, threads>>>(
      _dev_data,              // A - the weight matrix, M x K
      input._dev_data,        // B - the input tensor (gathered from, not a real matrix)
      output._dev_data,       // C
      _bias,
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
  }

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
  assert(output.rows() >= _M);   // StoreCTile writes _M rows

  dim3 blocks((_N * input._num_images) / 128, _M / 128, 1);
  dim3 threads(32,8,1);

  if (_with_relu) {
    Kernels::Convolution2DGEMM_To_GEMM<true><<<blocks, threads>>>(
      _dev_data,              // A - the weight matrix, M x K
      input._dev_data,        // B - input TensorGEMM (gathered from, not a real matrix)
      output._dev_data,       // C
      _bias,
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
  }
  else {
    Kernels::Convolution2DGEMM_To_GEMM<false><<<blocks, threads>>>(
      _dev_data,              // A - the weight matrix, M x K
      input._dev_data,        // B - input TensorGEMM (gathered from, not a real matrix)
      output._dev_data,       // C
      _bias,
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
  }
  cudaDeviceSynchronize();
}

namespace {

// Split-K factor for Convolution2DGEMMGradient. The dW tile grid is small (12 blocks for
// conv1), so split the summed dimension until there are about kBlocksPerSM blocks per SM,
// but keep at least kMinStepsPerSplit BK-steps in each split, so the atomic adds at the
// end stay cheap next to the summing
unsigned WeightGradientSplits(unsigned tiles, unsigned k_steps) {
  constexpr unsigned kBlocksPerSM      = 8;
  constexpr unsigned kMinStepsPerSplit = 64;

  static const unsigned num_sms = [] {     // looked up once (assumes one device)
    int device = 0, sms = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    return sms > 0 ? (unsigned)sms : 1u;
  }();

  const unsigned want      = (num_sms * kBlocksPerSM + tiles - 1) / tiles;
  const unsigned max_split = std::max(1u, k_steps / kMinStepsPerSplit);
  return std::max(1u, std::min(want, max_split));
}

} // namespace

// Weight gradient. input is the TensorGEMM that went into the forward pass,
// output_deriv is dL/dY in the same layout as the forward output.
// Accumulates into _gradient (dW += ...), so ZeroGrad() between steps. The padded
// rows/cols get += 0, so they stay zero.
//
// Careful with naming: in this class _K is the padded tap count and _N is the
// output slot size. In the gradient GEMM those swap roles: taps are N (cols of dW)
// and output slots * batch are K (the summed dimension).
//
// And yeah, claude wrote the comment
void Convolution2DGEMM::WeightGradient(TensorGEMM& input, TensorGEMM& output_deriv) {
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

  // x blocks walk the taps (cols of dW), y blocks walk the out channels (rows of dW), z blocks
  // split the summed dimension (split-K): the tile grid alone is far too small to fill the GPU
  const unsigned tiles   = ((_K + BN - 1) / BN) * (_M / BM);
  const unsigned k_steps = (_N * input._num_images) / BK;
  const unsigned splits  = _weight_grad_splits ? _weight_grad_splits : WeightGradientSplits(tiles, k_steps);
  dim3 blocks( (_K + BN - 1) / BN, _M / BM, splits );
  dim3 threads( (BM/8) * (BN/8), 1, 1 );             // 64, flat

  Kernels::Convolution2DGEMMGradient<BM, BN, BK><<<blocks, threads>>>(
    input._dev_data,                  // X  - forward input (gathered from)
    output_deriv._dev_data,           // dY - plain load, already M x K
    _gradient,                        // dW - same layout as the weights, accumulated into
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

void Convolution2DGEMM::ShuffleWeights() {
  // one thread per real element of a W row. y must be exactly _out_channels:
  // the kernel doesn't check it, and W's padded rows would land past A's real columns
  const int row_width = _in_channels * _size * _size;

  dim3 blocks( (row_width + 255) / 256, _out_channels, 1 );
  dim3 threads( 256, 1, 1 );

  Kernels::ShuffleConvolutionWeights<<<blocks, threads>>>(
    _dev_data,          // W
    _backprop_weights,  // A
    _K,                 // ld_w - padded row stride of W
    _K_backprop,        // ld_a - padded row stride of A
    _size,              // filter_size
    _in_channels        // in_channels
  );
  cudaDeviceSynchronize();
}

// Allocating overload: build dX, then call the in-place version
TensorGEMM Convolution2DGEMM::InputGradient(TensorGEMM& output_deriv) {
  TensorGEMM input_deriv( output_deriv._num_images, _input_tensor_width, _in_channels );
  this->InputGradient(output_deriv, input_deriv);
  return input_deriv;
}

// Input gradient. output_deriv is dL/dY (same layout as the forward output),
// input_deriv is dL/dX (same layout as the forward input).
// Writes every element of input_deriv, including padded rows and pixel slots
// (as zeros), so it doesn't need clearing beforehand.
// Warning - ShuffleWeights() happens in Step()!
void Convolution2DGEMM::InputGradient(TensorGEMM& output_deriv, TensorGEMM& input_deriv) {
  assert(output_deriv._channels   == _out_channels);
  assert(output_deriv._width      == _output_tensor_width);
  assert(output_deriv.imageSize() == _N);

  assert(input_deriv._num_images == output_deriv._num_images);
  assert(input_deriv._channels   == _in_channels);
  assert(input_deriv._width      == _input_tensor_width);

  assert(input_deriv.rows() >= _M_backprop);   // StoreCTile writes _M_backprop rows

  const int num_images = input_deriv._num_images;
  assert((input_deriv.imageSize() * num_images) % 128 == 0);   // no partial tiles along N

  // x blocks walk the input pixel slots (cols of dX), y blocks walk the in channels (rows of dX)
  dim3 blocks( (input_deriv.imageSize() * num_images) / 128, _M_backprop / 128, 1 );
  dim3 threads( 32, 8, 1 );

  Kernels::Convolution2DGEMMBackProp<<<blocks, threads>>>(
    _backprop_weights,                 // A  - shuffled weights, plain load
    output_deriv._dev_data,            // dY - gathered from
    input_deriv._dev_data,             // dX - C
    _out_channels * _size * _size,     // K        - real rows of B
    _K_backprop,                       // K_padded - row stride of A, K loop bound
    _size,                             // filter_size
    _stride,                           // stride
    _padding,                          // padding
    _output_tensor_width,              // out_width
    _N,                                // out_slot  - pad(out_width^2, 4)
    _input_tensor_width,               // in_width
    input_deriv.imageSize(),           // in_slot   - pad(in_width^2, 4)
    num_images                         // batch_size
  );
  cudaDeviceSynchronize();
}

void Convolution2DGEMM::Backward(TensorGEMM& input, const TensorGEMM& output, TensorGEMM& output_deriv,
                                 TensorGEMM& input_deriv) {
  if (_with_relu) ReLUBackward(output, output_deriv);

  WeightGradient(input, output_deriv);
  BiasGradient  (output_deriv);
  InputGradient (output_deriv, input_deriv);
}

// only the real entries are written, so the padding up to _M stays zero
void Convolution2DGEMM::CopyBiasToDevice(const float* host_bias) {
  cudaMemcpy( _bias, host_bias, _out_channels * sizeof(float), cudaMemcpyHostToDevice );
}

void Convolution2DGEMM::RandomFillBias() {
  Utils::RandomFill( _bias, _out_channels );
}

void Convolution2DGEMM::ZeroBias() {
  cudaMemset( _bias, 0, biasSize() * sizeof(float) );
}

// Bias gradient. output_deriv is dL/dY (relu-masked if the layer has one).
// Accumulates into _bias_gradient, so ZeroGrad() between steps. The padding is never written
void Convolution2DGEMM::BiasGradient(TensorGEMM& output_deriv) {
  assert(output_deriv._channels   == _out_channels);
  assert(output_deriv._width      == _output_tensor_width);
  assert(output_deriv.imageSize() == _N);

  // one block per entry of _bias_gradient (padded rows return straight away). The kernel's
  // final reduction assumes at most 32 warps, i.e. blockDim.x <= 1024
  dim3 blocks( _M, 1, 1 );
  dim3 threads( 256, 1, 1 );

  Kernels::Convolution2DGEMMBiasGradient<<<blocks, threads>>>(
    output_deriv._dev_data,                         // dY - already masked
    _bias_gradient,                                 // db - _M floats
    _out_channels,                                  // out_channels - real rows
    _N,                                             // out_slot     - pad(out_width^2, 4)
    _output_tensor_width * _output_tensor_width,    // out_pixels
    output_deriv._num_images                        // batch_size
  );
  cudaDeviceSynchronize();
}

void Convolution2DGEMM::Step(float lr, float momentum, float weight_decay) {
  SGDMomentumUpdate(_dev_data, _gradient,      _velocity,      totalSize(), lr, momentum, weight_decay);
  SGDMomentumUpdate(_bias,     _bias_gradient, _bias_velocity, biasSize(),  lr, momentum, weight_decay);
  ShuffleWeights();   // _backprop_weights is a copy of W: stale after every update
}

