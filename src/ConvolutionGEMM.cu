#include "ConvolutionGEMM.h"
#include "Convolution.h"
#include "TensorGEMM.h"
#include "Tensor.h"
#include "ConvolutionGEMM_kernels.h"
#include "MatMul.h"
#include "Convolution_kernels.h"
#include <iostream>

// support 3 kernel size, 3, 5 and 11
static const int supported_kernel_sizes = 3;
// support stride of 1, 2, 4
static const int supported_stride_sizes = 3;
// support the sizes 768, 1024, 1536, 2048
static const int supported_smem_sizes   = 4;

// this will be represent our kernel wrapper function
using KernelWrapper = void(*)(float* __restrict__, float* __restrict__, const unsigned, const int, 
  const unsigned, const unsigned, const unsigned, const unsigned
);

// we need a big horrible table of functions that wrap the kernels
template <unsigned kernel_size, unsigned stride, unsigned padding, int smem_size>
static void Im2ColWrapper(float* __restrict__ tensor_data, float* __restrict__ im2col, const unsigned in_channels,
  const int in_rowsize, const unsigned in_imagesize, const unsigned out_rowsize, const unsigned out_image_width,
  const unsigned batch_size
) {
  const int num_rows_in_smem   = smem_size / in_rowsize; // should be 40
  const int x_blocks           = Utils::ceiling_div(smem_size, num_rows_in_smem);
  const int out_rows_per_block = ( num_rows_in_smem - kernel_size ) / stride;

  dim3 blocks(x_blocks, in_channels, batch_size);
  dim3 threads(32,4,1); // just try it out with 4 warps

  std::cout << "Picked Im2ColWrapper<" << kernel_size << ", " << stride << ", " << padding << ", " << smem_size << ">\n";
  std::cout << "num_rows_in_smem=" << num_rows_in_smem << ", x_blocks=" << x_blocks << ", out_rows_per_block=" << out_rows_per_block << "\n";

  Kernels::Im2Col2<kernel_size, stride, padding, smem_size> <<< blocks, threads >>>(
    tensor_data, im2col, in_channels, in_rowsize, in_imagesize,
    out_rowsize, out_image_width, batch_size, out_rows_per_block
  );
  cudaDeviceSynchronize();
}

// THESE COULD GO IN THEIR OWN SOURCE FILES!!

// compile the wrapper functions
static KernelWrapper table[36] = { 
  &Im2ColWrapper<3, 1, 0, 768>, &Im2ColWrapper<3, 1, 0, 1024>, &Im2ColWrapper<3, 1, 0, 1536>, &Im2ColWrapper<3, 1, 0, 2048>,
  &Im2ColWrapper<3, 2, 0, 768>, &Im2ColWrapper<3, 2, 0, 1024>, &Im2ColWrapper<3, 2, 0, 1536>, &Im2ColWrapper<3, 2, 0, 2048>,
  &Im2ColWrapper<3, 4, 0, 768>, &Im2ColWrapper<3, 4, 0, 1024>, &Im2ColWrapper<3, 4, 0, 1536>, &Im2ColWrapper<3, 4, 0, 2048>,

  &Im2ColWrapper<5, 1, 0, 768>, &Im2ColWrapper<5, 1, 0, 1024>, &Im2ColWrapper<5, 1, 0, 1536>, &Im2ColWrapper<5, 1, 0, 2048>,
  &Im2ColWrapper<5, 2, 0, 768>, &Im2ColWrapper<5, 2, 0, 1024>, &Im2ColWrapper<5, 2, 0, 1536>, &Im2ColWrapper<5, 2, 0, 2048>,
  &Im2ColWrapper<5, 4, 0, 768>, &Im2ColWrapper<5, 4, 0, 1024>, &Im2ColWrapper<5, 4, 0, 1536>, &Im2ColWrapper<5, 4, 0, 2048>,

  &Im2ColWrapper<11, 1, 0, 768>, &Im2ColWrapper<11, 1, 0, 1024>, &Im2ColWrapper<11, 1, 0, 1536>, &Im2ColWrapper<11, 1, 0, 2048>,
  &Im2ColWrapper<11, 2, 0, 768>, &Im2ColWrapper<11, 2, 0, 1024>, &Im2ColWrapper<11, 2, 0, 1536>, &Im2ColWrapper<11, 2, 0, 2048>,
  &Im2ColWrapper<11, 4, 0, 768>, &Im2ColWrapper<11, 4, 0, 1024>, &Im2ColWrapper<11, 4, 0, 1536>, &Im2ColWrapper<11, 4, 0, 2048>,
};

// It's a little weird, but I just checked manually for some numbers that would require the fewest wasted blocks
static int calculateSmemSize(int image_width) {
  if (image_width < 40 or image_width > 78) {
    std::cout << "haven't implemented for " << image_width << " yet\n"; std::abort();
  }
  if (image_width >= 40 and image_width < 46) return 2048;
  if (image_width >= 46 and image_width < 49) return 768;
  if (image_width >= 49 and image_width < 56) return 1536;
  if (image_width >= 57 and image_width < 65) return 2048;
  if (image_width >= 66 and image_width < 68) return 1536;
  if (image_width >= 69 and image_width < 72) return 1024;
  if (image_width >= 69 and image_width < 72) return 1024;
  if (image_width >= 72 and image_width < 79) return 2048;

  return -1;
}

static int getKernelSizeOffset(int kernel_size) {
  switch(kernel_size) {
    case 3:  return 0;
    case 5:  return 1;
    case 11: return 2;
    default: {
      std::cerr << "Got bad kernel size " << kernel_size << "\n"; std::abort();
    }
  } 
}

static int getStrideOffset(int stride_size) {
  switch(stride_size) {
    case 1:  return 0;
    case 2:  return 1;
    case 4: return 2;
    default: {
      std::cerr << "Got bad stride size " << stride_size << "\n"; std::abort();
    }
  } 
}

static int getSmemOffset(int smem_size) {
  switch(smem_size) {
    case 768:  return 0;
    case 1024: return 1;
    case 1536: return 2;
    case 2048: return 3;
    default: {
      std::cerr << "Got bad smem size " << smem_size << "\n"; std::abort();
    }
  }
}


KernelWrapper GetKernelWrapper(int kernel_size, int stride, int smem_size) {
  int kernel_offset = getKernelSizeOffset(kernel_size);
  int stride_offset = getStrideOffset(stride);
  int smem_offset   = getSmemOffset(smem_size);

  return
    (table[
      kernel_offset * supported_stride_sizes * supported_smem_sizes +
      stride_offset * supported_smem_sizes
      + smem_offset
    ]);
}

// make another one later that takes a Tensor as an argument...
Convolution2DGEMM::Convolution2DGEMM(int kernel_size, int stride, int padding, int input_width, int in_channels, int out_channels, bool alloc_im2col, int num_images)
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
  int smem_size = calculateSmemSize(input._width_padding);
  KernelWrapper wrapper = GetKernelWrapper(_size, _stride, smem_size);
  (*wrapper)(
    input._dev_data, _tensor_im2col, input._channels, input._width_padding, input.imageSize(),
    _N, _output_tensor_width, input._num_images
  );

  // now we can perform the gemm
  const unsigned x_blocks_gemm = _N*input._num_images / 128;
  const unsigned y_blocks_gemm = _M / 128;

  dim3 gemm_blocks(x_blocks_gemm,y_blocks_gemm,1);
  dim3 gemm_threads(256,1,1);
  Kernels::wangzyon::mysgemm_v7<128,128,8,8,8><<<gemm_blocks, gemm_threads>>>(_M, _N*input._num_images, _K, 1.0, _dev_data, _tensor_im2col, 0.0, output._dev_data);
  cudaDeviceSynchronize();

  return output;
}
