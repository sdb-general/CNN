// disabling for now!
#ifdef UNDEFINED_CONDITION

#include "Convolution.h"
#include "Utils.h"
#include "Tensor.h"
#include "MatMul.h"

#include "Convolution_kernels.h"

/*
  This one is identical to test_im2col, but we use a different method
  for performing the im2col. Initial testing implies that it is faster

*/

int ceiling_div(int a, int b) {
  return 1 + ( (a-1)/b );
}

// let's check the first image
__global__ void CheckingKernel(Tensor tensor1, Tensor tensor2) {
  for (int r=0; r<1; r++) {
    for (int c=0; c<1296; c++) {
      if ( tensor1._im2col[ r*1296*64 + c ] != tensor2._im2col[ r*1296*64 + c ] ) {
        printf("First image has mistake at %d, %d. %f != %f\n", r, c, tensor1._im2col[ r*1296*64 + c ] , tensor2._im2col[ r*1296*64 + c ] );
      }
    }
  }
}

void PrepareTensorIm2Col(Convolution2D&, Tensor&);

int main() {
  Convolution2D k1(6,128,5,false,2, true);
  k1.RandomFill();

  Tensor input(64, 76, 76, 6, true, false, 1);
  input.RandomFill();

  // takes around 3ms with 64*6*67*67, as well as stride 1 and no padding accordinb to ncu
  Tensor output = k1(input);

  // we need a tensor to write into
  Tensor output_matmul(output._num_images, output._width, output._height, output._channels, false, true, 4);

  // we meed to prepare the convolution matrix
  k1.CreateIm2ColConvMatrix(input);

  // ditto for the tensor itself
  PrepareTensorIm2Col(k1, input);

  // now we need to do the same thing with the original method
  Tensor input_normal = input.Like(input._pad);

  Utils::CopyDeviceToDevice<float>( input_normal._dev_data, input._dev_data, input.totalSize() );

  // now we need to prepare this matrix for gemm
  k1.CreateIm2ColTensorMatrix(input_normal);


  CheckingKernel<<<1,1>>>(input_normal, input); cudaDeviceSynchronize();


  ////////////////////////////////////////////////////////////////////////////////////////////////////////
  //      TIME TO DO THE MATRIX MULTIPLICATION!!!
  ////////////////////////////////////////////////////////////////////////////////////////////////////////

  // k1._N is the total number of pixels in each image
  const unsigned channels  = output._channels;
  output_matmul._dev_data  = Utils::GetDeviceArray<float>(k1._N*channels*input._num_images);
  output_matmul._post_gemm = true; // will be true in a second

  // assuming M and N are divisible by 128
  const unsigned x_blocks = k1._N*64 / 128;
  const unsigned y_blocks = k1._M / 128;

  dim3 blocks(x_blocks,y_blocks,1);
  dim3 threads(256,1,1);
  Kernels::wangzyon::mysgemm_v7<128,128,8,8,8><<<blocks, threads>>>(k1._M, k1._N*64, k1._K, 1.0, k1._im2col_matrix, input._im2col, 0.0, output_matmul._dev_data);
  // Kernels::siboehm::MatMul<<<blocks, threads>>>(k1._M, k1._K, k1._N*64, k1._im2col_matrix, input._im2col, output_matmul._dev_data);
  cudaDeviceSynchronize();

  output_matmul.ConvertFromIm2Col();
  output_matmul.Unpad();

  assert(output_matmul == output);

  input.Clear();
  input_normal.Clear();
  k1.Clear();
  output_matmul.Clear();
  output.Clear();
}

void PrepareTensorIm2Col(Convolution2D& conv, Tensor& tensor) {
  assert(tensor._channels == conv._in_channels);

  // This is the common dimension, K. Only needs to be padded to 8
  int row_size_A = PadToBoundary(conv._size*conv._size*conv._in_channels, 8);
  int col_size_A = PadToBoundary(conv._out_channels, 128);

  int output_image_width = 1 + ( tensor._width  + 2*conv._padding - ( conv._size-1 ) - 1 ) / conv._stride;
  assert(tensor._num_images % 32 == 0);
  int row_size_matrix  = PadToBoundary(output_image_width*output_image_width, 4);
  int col_size_matrix  = row_size_A; // this is the common dimension, which we don't need to pad!!!

  tensor.AllocIm2ColMatrix(row_size_matrix*col_size_matrix*tensor._num_images);

  // now we are ready to launch
  const int kernel_size = 5;
  const int stride = 2;
  const int padding = 0;

  // using the fact we have hardcoded the smem size to be 2048 floats, let's check
  // how many blocks we need to run

  // how many rows of the input tensor can we load into smem?
  int max_rows_per_block = 2048 / tensor._width_padding;

  // Taking into account the stride, how many output rows can we handle per block?
  // int out_rows_per_block = (max_rows_per_block-(kernel_size-1)) / stride;
  int out_rows_per_block = 12; // should be ceiling division
  int x_blocks = ceiling_div(tensor._width_padding, out_rows_per_block);

  // ignore this. hardcode for now...
  // run with 3 blocks. each should load <= 28 rows. And should therefore handle 12 output rows

  dim3 blocks(3, tensor._channels, tensor._num_images);
  dim3 threads(32,4,1); // just try it out with 4 warps

  Kernels::Im2Col2<kernel_size, stride, padding> <<< blocks, threads >>>(
    tensor._dev_data, tensor._im2col, tensor._channels, tensor._width_padding, tensor.imageSize(),
    row_size_matrix, output_image_width, tensor._num_images, out_rows_per_block
  );
  cudaDeviceSynchronize();
}


#else 
int main() {}

#endif
