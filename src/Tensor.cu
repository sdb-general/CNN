#include "Tensor.h"

static __global__ void Compare(float* a, float* b, bool* output, int total_size) {
  __shared__ bool array[1024];

  int bid_x = blockIdx.x;
  int tid_x = threadIdx.x;
  int global_id = blockDim.x * blockIdx.x + threadIdx.x;

  if ( global_id < total_size )
    array[ tid_x ] = (abs( a[global_id] - b[global_id] ) < 1e-3);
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
  bool* d_bool;

  // standard allocation
  cudaErrorCheck( cudaMalloc((void**)&d_bool, num_blocks*sizeof(bool)) );

  Compare<<<num_blocks,1024>>>( this->_dev_data, other._dev_data, d_bool, totalSize() );

  cudaErrorCheck( cudaDeviceSynchronize() );

  cudaMemcpy((void*)h_bool, (void*)d_bool, num_blocks*sizeof(bool), cudaMemcpyDeviceToHost);

  bool output = true;
  for (int i=0; i<num_blocks; i++)
    output &= h_bool[i];

  return output;
}


__global__ void PrintKernel(float* data) {
  if (true) {}
}

template<>
void Tensor<float>::Print() const {
  PrintKernel<<<1,1>>>(_dev_data);
};
