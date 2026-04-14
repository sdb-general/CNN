#include "TensorGEMM.h"
#include "Tensor.h"

namespace Kernels {

__global__ void ConvertTensorToTensorGEMM(float* __restrict__ dst, float* __restrict__ src);

__global__ void ConvertTensorGemmToTensor(float* __restrict__ dst, float* __restrict__ src, int dst_image_size, int src_image_size, int num_images, int channels) {
  // first, move along one image_size per y block, and down one row per x block
  src += src_image_size*num_images*blockIdx.x + src_image_size*blockIdx.y;

  // similar with the dst
  dst += dst_image_size*blockIdx.x + dst_image_size*channels*blockIdx.y;

  for (int i=threadIdx.x; i<src_image_size; i+=blockDim.x) {
    dst[i] = src[i];
  }
}

} // namespace Kernels

/*
TensorGEMM TensorGEMM::FromTensor(Tensor& input) {
  assert(input._width_padding == 0);

  // we wanna create a new one with the same attributes as the old one
  TensorGEMM output(input._num_images, input._width, input._channels);

  // no fancy loads. We will consume:
  //    - one x block per channel (256 threads)
  //    - one y block per batch

  return output;
}
*/

Tensor TensorGEMM::ToTensor() {
  Tensor output(_num_images, _width, _width, _channels, true, false, 1);

  // let's do one x block per channel (256 threads)
  // and one y block per batch

  dim3 blocks(_channels, _num_images, 1);
  dim3 threads(256,1,1);

  Kernels::ConvertTensorGemmToTensor<<<blocks, threads>>>( output._dev_data, _dev_data, output.imageSize(), imageSize(), output._num_images, output._channels );
  cudaDeviceSynchronize();

  return output;
}

