#include <curand_kernel.h>
#include "Tensor.h"



// The intention here is that we do random fill on a tensor, but make sure
// that the padded regions (ie the "rest" of the rows) are left to be 0
__global__ void RandomFillWithPadding(float* dev_data, int width, int padded_width, int seed, int totalSize, Tensor<float> tensor) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < totalSize) {
    curandStatePhilox4_32_10_t state;
    curand_init(seed, tid, 0, &state);
    float rand = 0.02f * ( curand_uniform(&state) - 0.5f );

    // How far beyond the start of a padded image are we?
    int image_location = tid % ( tensor.imageSize() );

    // Not done yet. Are we in one of the padding columns?
    int row_location = image_location % padded_width;

    // Are we in the padded region? Second bool is to check we aren't in the extra padding at the end of the image
    bool valid = (row_location < width) and (image_location < tensor._width_padding*tensor._height);

    dev_data[tid] = valid ? rand : 0.0f;
  }
}

namespace Kernels{
// I don't need this one to be fast, since it's for performance
__global__ void ConvertFromIm2Col(Tensor<float> tensor, float* new_dev_data, int image_size, int matrix_row_size) {
  // We're doing all float2 loads here
  // TODO: Make sure that we can manage float4 loads. Notably the padding to even boundaries alone is not enough
  // move blockIdx.x cols across to skip images. Move blockIdx.y cols down to skip channels
  float4* src = reinterpret_cast<float4*>( tensor._dev_data + blockIdx.x*image_size + blockIdx.y*matrix_row_size );
  float4* dst = reinterpret_cast<float4*>( new_dev_data + blockIdx.x*tensor._channels*tensor.imageSize() + blockIdx.y*tensor.imageSize() );
  for (int i=threadIdx.x; i<image_size/4; i+=blockDim.x) {
    dst[i] = src[i];
  }
}

} // namespace Kernels

template<>
bool Tensor<float>::operator==(const Tensor<float>& other) {
  if (_width!=other._width or _height!=other._height) {
    std::cerr << "wrong width or height\n";
    return false;
  }
  if (_channels!=other._channels) {
    std::cerr << "wrong channels\n";
    return false;
  }

  if (_pad != other._pad) {
    std::cerr << "Different padding\n";
    return false;
  }

  return Utils::Compare( _dev_data, other._dev_data, totalSize() );
}


__global__ void PrintKernel(float* data) {
  if (true) {}
}

template<>
void Tensor<float>::Print() const {
  PrintKernel<<<1,1>>>(_dev_data);
};

template<>
void Tensor<float>::Zero() {
  float* ptr = _dev_data;
  auto fcn = [ptr] __device__ (int idx) { ptr[idx] = 0.0; };
  Utils::LambdaKernel1DWrapper(fcn, totalSize());
}

template<>
void Tensor<float>::RandomFill() {
  static int static_seed = 0; static_seed++;
  if (_pad) {
    dim3 blocks(totalSizePadded()/64 + 1, 1, 1);
    dim3 threads(64, 1, 1);
    RandomFillWithPadding<<<blocks, threads>>>(_dev_data, _width, _width_padding, static_seed, totalSizePadded(), *this);
    cudaDeviceSynchronize();
  }
  else
    Utils::RandomFill(_dev_data, totalSize());
}

namespace Kernels{
__global__ void PadToCacheLine( float* __restrict__ old_dev_data, float* __restrict__ new_dev_data, Tensor<float> tensor ) {
  // x blocks cover the images. y blocks cover the channels.
  // calculate offset to start
  float* src = old_dev_data
    + blockIdx.x*tensor._channels*tensor._width*tensor._height // image offset
    + blockIdx.y*tensor._width*tensor._height;                 // channel offset

  // Note that imageSize will contain the row padding and the image padding
  float* dst = new_dev_data
    + blockIdx.x*tensor.channelSize()  // image offset
    + blockIdx.y*tensor.imageSize();   // channel offset

  int tid = threadIdx.x;
  for (; tid<tensor._width*tensor._height; tid += blockDim.x) {
    // need to figure out row and column just from the flattened threadIdx
    int row = tid / tensor._width;
    int col = tid % tensor._width;
    dst[ row * tensor._width_padding + col ] = src[ row*tensor._width + col ];
  }
}

__global__ void UnpadFromCacheLine( float* __restrict__ old_dev_data, float* __restrict__ new_dev_data, Tensor<float> tensor ) {
  // x blocks cover the images. y blocks cover the channels.
  // calculate offset to start
  float* src = old_dev_data
    + blockIdx.x*tensor._channels*tensor.imageSize() // image offset
    + blockIdx.y*tensor.imageSize();                 // channel offset

  float* dst = new_dev_data
    + blockIdx.x*tensor._channels*tensor._width*tensor._height // image offset
    + blockIdx.y*tensor._width*tensor._height;                 // channel offset

  int tid = threadIdx.x;
  for (; tid<tensor._width*tensor._height; tid += blockDim.x) {
    // need to figure out row and column just from the flattened threadIdx
    int row = tid / tensor._width;
    int col = tid % tensor._width;
    dst[ row * tensor._width + col ] = src[ row*tensor._width_padding + col ];
  } 
}

} // namespace Kernels

// Pad a non-aligned image to the cache line...
template<>
void Tensor<float>::Pad() {
  assert(!_pad);
  // assert(_width!=_width_padding);

  // set to true
  _pad = true;

  // new device array
  float* new_dev_data = Utils::GetDeviceArray<float>( totalSizePadded() );
  
  // launch the kernel. one x block per image, one y block per channel
  dim3 blocks(_num_images, _channels, 1);
  dim3 threads(1024,1,1);
  Kernels::PadToCacheLine<<<blocks, threads>>>( _dev_data, new_dev_data, *this );
  cudaDeviceSynchronize();

  // clear the current dev data
  Clear();
  _dev_data = new_dev_data;
}


template<>
void Tensor<float>::Unpad() {
  assert(_pad);

  // Commenting this out, because now padding can just mean end-of-image padding
  // 
  // if (_width == _width_padding) {
  //   std::cerr << "Already unpadded!\n";
  //   _pad = false;
  //   return;
  // }

  float* new_dev_data = Utils::GetDeviceArray<float>( totalSize() );
  
  // launch the kernel. one x block per image, one y block per channel
  dim3 blocks(_num_images, _channels, 1);
  dim3 threads(1024,1,1);
  Kernels::UnpadFromCacheLine<<<blocks, threads>>>( _dev_data, new_dev_data, *this );
  cudaDeviceSynchronize();

  // Setting pad to false after the kernel has executed, so we can use the imageSize
  // method correctly
  _pad = false;

  // clear the current dev data
  Clear();
  _dev_data = new_dev_data;

}

/*
This kernel is supposed to convert a massive array that has just come out of
GEMM. I.e. this shouldn't be the usual (all pixels of im0ch0, im0ch1, ..., im1ch0, ..., )
but rather (im0ch0, im1ch0, ...
            im0ch1, im1ch1, ... )
since this is how it comes out of the gemm.

This method expects that we have written into the _dev_data array and will hence need to
assign a new one, and free the old one...

TODO: the name is a misnomer. We are actually converted from CNHW to NCHW format. Maybe should
  WH instead, but point is still there
*/
template<>
void Tensor<float>::ConvertFromIm2Col() {
  assert(_num_images % 64 == 0);
  assert(_pad); // we need the extra padding to make sure that the float4 pointers are aligned
  float* new_dev_data = Utils::GetDeviceArray<float>( totalSizePadded() );

  // for now, assume that the image size is height*width padded to 4-boundary. We will
  // store this in member variable later
  int image_size      = PadToBoundary(_width*_height, 4);
  int matrix_row_size = image_size * _num_images;

  // launch the kernel
  dim3 blocks(_num_images, _channels, 1);

  // TODO next time make this the smallest number of warps we need to
  // get things sorted
  int min_warps = ((image_size / 4) % 32 == 0) ? (image_size/4) / 32 : (image_size/4) / 32 + 1;
  min_warps = std::min(min_warps, 32);
  dim3 threads(min_warps*32,1,1);
  Kernels::ConvertFromIm2Col<<<blocks, threads>>>(*this, new_dev_data, image_size, matrix_row_size);
  cudaDeviceSynchronize();

  cudaFree(_dev_data); _dev_data = new_dev_data;
}
