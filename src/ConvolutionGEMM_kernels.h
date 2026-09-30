#pragma once

namespace Kernels{

/*
  This is just for converting the weight matrix. Might not always be necessary
*/
__global__ void ConvertConvolutionToGEMM( float* __restrict__ dst, float* __restrict__ src,
  int size, int in_channels,
  int output_row_size
) {
  for (int i=threadIdx.x; i<in_channels*size*size; i+=blockDim.x) {
    ( dst + output_row_size*blockIdx.x )[i] = ( src + in_channels*size*size*blockIdx.x )[i];
  }
}

} // namespace Kernels
