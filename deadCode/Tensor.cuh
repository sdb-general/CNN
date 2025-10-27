// #pragma once

// #include "Tensor.h"
// #include "Tensor_kernels.cuh"


// template <typename SourceType>
// template <typename TargetType>
// inline Tensor<TargetType> Tensor<SourceType>::ConvertType() {
//   Tensor<TargetType> output( _num_images, _width, _height, _channels );

//   // launch kernel
//   dim3 blocks(imageSize() * _num_images * _channels / 1024 + 1, 1, 1);
//   dim3 threads(1024,1, 1);

//   Kernels::ConvertType<<<blocks, threads>>>( output._dev_data, _dev_data, _width, _height, _num_images, _channels );
//   cudaErrorCheck( cudaPeekAtLastError() );
//   cudaErrorCheck( cudaDeviceSynchronize() );

//   return output;
// }


// template <typename dtype>
// void Tensor<dtype>::Pad(uint32_t pad_size, PadStrategy strat) {
//   /*
//   need to:
//     - update height and width
//     - maybe add some leeway so that each image is aligned to 32 byte boundary
//     - figure out how template specialisations take precedent
//   */
//   assert(pad_size <= 12);

//   // work out how much space we need for the new array
//   dtype* new_dev_data;

//   uint32_t new_image_size = (_height + 2*pad_size) * (_width + 2*pad_size); // * sizeof(dtype);
  
//   // TODO: reintroduce this stuff, but it must be accounted for in all kernels
//   // force to 32 byte boundary
//   // if (new_image_size % 32 != 0) {
//   //   new_image_size += ( 32 - new_image_size % 32 );
//   // }

//   // allocate new space
//   cudaErrorCheck(cudaMalloc( (void**)&new_dev_data, _num_images * new_image_size * _channels * sizeof(dtype) ));

//   // launch kernel

//   /*
//   The intention here is to use the x blocks to index the different images, and the y blocks
//   to index each of the channels, but it hasn't worked  
//   */
//   dim3 blocks( _num_images, _channels, 1);
//   dim3 threads(_width, _height, 1);
//   uint32_t bytes = imageSize() * sizeof(dtype);

//   Kernels::Pad<dtype> <<<blocks, threads, bytes>>>( new_dev_data, _dev_data, _width, _height, pad_size, _num_images, imageSize(), new_image_size );
//   cudaErrorCheck( cudaPeekAtLastError() );
//   cudaErrorCheck( cudaDeviceSynchronize() );

//   // finally, update height and width
//   _width  += 2 * pad_size;
//   _height += 2 * pad_size;

//   cudaFree(_dev_data);
//   _dev_data = new_dev_data;
// }


// /*
//   Plan for now:
//   Load each of the three channels and write them into shared memory one
//   image at a time

//   For now, set the kernel to be 3x3 and the stride to be 1

// */
// template <typename dtype>
// inline Tensor<dtype> Tensor<dtype>::Convolute() {
//   // put a 1 here since we apply 1 kernel for now
//   Tensor<dtype> output(_num_images, _width-2, _height-2, 1);

//   // kernel
//   int kernel_w = 3; int kernel_h = 3; int kernel_size = kernel_h * kernel_w;
//   dtype* kernel = new dtype[kernel_size];
//   // copy to device
//   dtype* dev_kernel; cudaMalloc((void**)&dev_kernel, kernel_size * sizeof(dtype));
//   cudaMemcpy((void*)dev_kernel, (void*)kernel, kernel_size*sizeof(dtype), cudaMemcpyHostToDevice);



//   delete[] kernel;
//   cudaFree(dev_kernel);
//   return output;
// }

// template <typename dtype>
// inline Tensor<dtype> Tensor<dtype>::ConvoluteSingleChannel() {
//   int kw = 3, kh = 3; // kernel height and width
//   int kernel_size = kw * kh;
//   int stride = 1;
//   int num_kernels = 1;

//   // put a 1 here since we apply 1 kernel for now - and I know what the output
//   Tensor<dtype> output(_num_images, _width-(kw-2)-stride, _height-(kh-2)-stride, num_kernels);

//   // one long array for kernels
//   dtype host_kernel[9] = {0, 1, 0, 1, -4, 1, 0, 1, 0};
//   dtype* dev_kernels; 
//   cudaErrorCheck(cudaMalloc( (void**)&dev_kernels, kernel_size * num_kernels * sizeof(dtype) ));
//   cudaMemcpy((void*)dev_kernels, (void*)host_kernel, kernel_size*sizeof(dtype), cudaMemcpyHostToDevice);
  
//   // harcode the sizes here
//   dim3 blocks(128,1,1);
//   dim3 threads(8,8,1);

//   // launch
//   Kernels::ConvoluteSingleChannel<dtype> <<<blocks, threads>>>(
//     output._dev_data, this->_dev_data, dev_kernels, _width, _height, output._width, output._height, 128, 1, 3, 3
//   );

//   // sync
//   cudaErrorCheck( cudaPeekAtLastError() );
//   cudaErrorCheck( cudaDeviceSynchronize() );

//   cudaFree(dev_kernels);
//   return output;
// }
