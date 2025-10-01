#include "Tensor.h"
#include "Tensor.cuh"

template <>
__global__ void Kernels::Pad<char>(char* dst, char* src, uint32_t width, uint32_t height, uint32_t pad_size, uint32_t num_images, uint32_t old_image_size, uint32_t new_image_size) {
  extern __shared__ char image_buffer[];

  // the x block is for each subsequent image
  // the y block is for each channel
  char* image_base_src = src + blockIdx.x * old_image_size + blockIdx.y * num_images;
  char* image_base_dst = dst + blockIdx.x * new_image_size + blockIdx.y * num_images;
  int tid_x = threadIdx.x; // int bid_x = blockIdx.x;
  int tid_y = threadIdx.y; // int bid_y = blockIdx.y;

  // load the image, one char per thread. Might not actually be necessary
  image_buffer[ tid_y * width + tid_x ] = image_base_src[ tid_y * width + tid_x ];

  // easiest way to make this correct is to write all zeroes into the entire image range,
  // including the region which is padding between the padded images,
  //  then we can check that later.
  
  // warning: hardcoding this since i know the launch is 1024 threads
  // on an image of 1312 bytes.
  
  const int total_threads_per_block = blockDim.x * blockDim.y; // ignore z since we launch with 1 there
  for (int i = 0; i < 2; i++) {
    int offset = tid_y * blockDim.y + tid_x + i * total_threads_per_block;
    if ( offset < new_image_size ) {
      image_base_dst[offset] = 0; // should be zero
    }
  }

  __syncthreads();

  // next, write the image into the middle
  int new_image_width  = width  + 2 * pad_size;
  // int new_image_height = height + 2 * pad_size;

  // skip first couple of rows (i.e. ignore the padding)
  char* first_row = image_base_dst + pad_size * new_image_width;
  first_row[ tid_y * new_image_width + tid_x + pad_size ] = image_buffer[ tid_y * width + tid_x ];
}

template <>
void Tensor<char>::Pad(uint32_t pad_size, PadStrategy strat) {
  /*
  need to:
    - update height and width
    - maybe add some leeway so that each image is aligned to 32 byte boundary
    - figure out how template specialisations take precedent
  */
  assert(pad_size <= 12);

  // work out how much space we need for the new array
  char* new_dev_data;

  uint32_t new_image_size = (_height + 2*pad_size) * (_width + 2*pad_size) * sizeof(char);
  
  // force to 32 byte boundary
  if (new_image_size % 32 != 0) {
    new_image_size += ( 32 - new_image_size % 32 );
  }

  // allocate new space
  cudaErrorCheck(cudaMalloc( (void**)&new_dev_data, _input_size * new_image_size * _channels * sizeof(char) ));

  // launch kernel

  /*
  The intention here is to use the x blocks to index the different images, and the y blocks
  to index each of the channels, but it hasn't worked  
  */
  dim3 blocks( _input_size, _channels, 1);
  dim3 threads(_width, _height, 1);
  uint32_t bytes = imageSize() * sizeof(char);

  Kernels::Pad<char> <<<blocks, threads, bytes>>>( new_dev_data, _dev_data, _width, _height, pad_size, _input_size, imageSize(), new_image_size );
  cudaErrorCheck( cudaPeekAtLastError() );
  cudaErrorCheck( cudaDeviceSynchronize() );

  // finally, update height and width
  _width  += 2 * pad_size;
  _height += 2 * pad_size;

  cudaFree(_dev_data);
  _dev_data = new_dev_data;
}

