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
    if (!val) printf("%f, %f, %d\n", a[global_id], b[global_id], global_id);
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
__global__ void RandomFillWithPadding(float* dev_data, int width, int padded_width, int height, int seed, int totalSize) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < totalSize) {
    curandStatePhilox4_32_10_t state;
    curand_init(seed, tid, 0, &state);
    float rand = 0.02f * ( curand_uniform(&state) - 0.5f );

    // How far beyond the start of a padded image are we?
    int image_location = tid % ( padded_width * height );

    // Not done yet. Are we in one of the padding columns?
    int row_location = image_location % padded_width;

    // Are we in the padded region?
    bool valid = row_location < width;

    dev_data[tid] = valid ? rand : 0.0f;
  }
}

template<>
bool Tensor<float>::operator==(const Tensor<float>& other) {
  if (_width!=other._width or _height!=other._height) {
    std::cout << "wrong width or height\n";
    return false;
  }
  if (_channels!=other._channels) {
    std::cout << "wrong channels\n";
    return false;
  }
  int num_blocks = totalSize() / 1024 + 1;

  // host array for it
  bool* h_bool = new bool[num_blocks];

  // device version
  bool* d_bool = Utils::GetDeviceArray<bool>(num_blocks);

  Compare<<<num_blocks,1024>>>( this->_dev_data, other._dev_data, d_bool, totalSize() );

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
    dim3 blocks(totalSize()/64 + 1, 1, 1);
    dim3 threads(64, 1, 1);
    RandomFillWithPadding<<<blocks, threads>>>(_dev_data, _width, _width_padding, _height, static_seed, totalSizePadded());
    cudaDeviceSynchronize();
  }
  else
    Utils::RandomFill(_dev_data, totalSize());
}

namespace Kernels{
__global__ void Pad( float* __restrict__ old_dev_data, float* __restrict__ new_dev_data, int pad_size, Tensor<float> tensor ) {
  int bid_x = blockIdx.x;  int bid_y = blockIdx.y;
  int tid_x = threadIdx.x; int tid_y = threadIdx.y;

  if (tid_x < tensor._width and tid_y < tensor._height) {
    new_dev_data[
      bid_x*tensor._channels*(2*pad_size+tensor._width)*(2*pad_size+tensor._height) + // image start
      bid_y*(2*pad_size+tensor._width)*(2*pad_size+tensor._height) +                  // channel start
      pad_size*(2*pad_size+tensor._width) +                                           // skip past pad_size rows
      pad_size +                                                                      // skip past pad_size cols
      tid_y*(2*pad_size+tensor._width) + tid_x                                        // finally, offset to the actual pixel
    ] = old_dev_data[
      bid_x*tensor._channels*tensor._width*tensor._height + // image start
      bid_y*tensor._width*tensor._height +                  // channel start
      tid_y*tensor._width + tid_x
    ];

  }

}

}

// This is redundant!!! We shouldn't need to do this. Better instead to just
// "not load" the data when we are performing the convolution...
template<>
void Tensor<float>::Pad( int pad_size ) {
  assert(_width <= 28);

  // new device array
  float* new_dev_data = Utils::GetDeviceArray<float>( _num_images * _channels * ( _width + 2*pad_size ) * ( _height + 2*pad_size ) );
  
  // launch the kernel. one x block per image, one y block per channel
  dim3 blocks(_num_images, _channels, 1);
  dim3 threads(32,32,1);
  Kernels::Pad<<<blocks, threads>>>( _dev_data, new_dev_data, pad_size, *this );
  cudaDeviceSynchronize();

  // update stuff
  _width  += 2*pad_size;
  _height += 2*pad_size;

  // clear the current dev data
  Clear();
  _dev_data = new_dev_data;
}
