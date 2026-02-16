#include <curand_kernel.h>
#include "Tensor.h"

static __global__ void Compare(float* a, float* b, bool* output, int total_size) {
  __shared__ bool array[1024];

  int bid_x = blockIdx.x;
  int tid_x = threadIdx.x;
  int global_id = blockDim.x * blockIdx.x + threadIdx.x;

  if ( global_id < total_size ) {
    bool val =  (abs( a[global_id] - b[global_id] ) < 1e-5);

    #ifdef Debug
    if (!val and global_id < 1024) printf("%f, %f, %d\n", a[global_id], b[global_id], global_id);
    #endif

    array[ tid_x ] = val;
  }
  else
    array[ tid_x ] = true; // default to true (this is for threads beyond the end of the array)

  __syncthreads();

  if (tid_x == 0) {
    bool lOutput = true;
    for (int i=0; i<1024; i++)
      lOutput &= array[i];

    output[bid_x] = lOutput;
  }
}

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

  int total_size = (_pad) ? totalSizePadded() : totalSize();

  int num_blocks = total_size / 1024 + 1;

  // host array for it
  bool* h_bool = new bool[num_blocks];

  // device version
  bool* d_bool = Utils::GetDeviceArray<bool>(num_blocks);

  Compare<<<num_blocks,1024>>>( this->_dev_data, other._dev_data, d_bool, total_size );

  cudaErrorCheck( cudaDeviceSynchronize() );

  cudaMemcpy((void*)h_bool, (void*)d_bool, num_blocks*sizeof(bool), cudaMemcpyDeviceToHost);

  bool output = true;
  for (int i=0; i<num_blocks; i++)
    output &= h_bool[i];

  cudaFree(d_bool);

  return output;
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
