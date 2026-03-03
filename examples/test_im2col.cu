#include "Convolution.h"
#include "Utils.h"
#include "Tensor.h"
#include "MatMul.h"

__global__ void DummyKernelToCheckOurWorking(Tensor<float> tensor1, Tensor<float> tensor2) {
  // printf("Printing first few values from the tensor1:\n");
  // for (int i=0; i<100; i++) printf("%f ", tensor1._dev_data[i]);
  // printf("\nPrinting first few values from the tensor2:\n");
  // for (int i=0; i<100; i++) printf("%f ", tensor2._dev_data[i]);
  printf("\n");

  for (int i=0; i<3970; i++) {
    if (tensor1._dev_data[i] != tensor2._dev_data[i]) {
      printf("First mismatch occurs at value %d. %f != %f\n", i, tensor1._dev_data[i], tensor2._dev_data[i]);
      break;
    }
  }
}

/*
 I see the problem... 
 these values should be separated by 3970*64, not 3970!!
*/

__global__ void CheckTheFirstConvolutionValue(Convolution2D<float> conv, Tensor<float> tensor) {
  /// harcoding these values
  if (blockIdx.x == 0 and threadIdx.x == 0) {
    float val = 0.0f;
    for (int i=0; i<152; i++) {
      // printf("%f * %f + ", conv._im2col_matrix[i], tensor._im2col[3970*64*i + 63]);
      val += conv._im2col_matrix[i] * tensor._im2col[3970*64*i+63];
    }
    printf("\nCalculated manually to find %f\n", val);
  }
}

// Warning: hardcoded factors of 5 in here
__global__ void DummyKernelToCheckIm2ColTensorTrafo(Tensor<float> tensor) {
  if (blockIdx.x == 0 and threadIdx.x == 0) {
    printf("\nPrinting the values from the tensor array:\n");
    // print out the pixels that go into the first convolution from the input
    // image, then first column from the matrix
    for (int in_ch=0; in_ch<tensor._channels; in_ch++) {
      printf("in_ch=%d: \n ", in_ch);
      for (int i=0; i<5; i++) {
        for (int j=0; j<5; j++) {
          printf("%f ", ( tensor._dev_data + tensor._width_padding*i + in_ch*tensor.imageSize() )[j] );
        }
        printf("\n  ");
      }
    }

    printf("\n");
    int row_size = 3970; // hardcoded value of 63*63 padded to even boundary
    // next, same for the first column of the im2col matrix
    for (int in_ch=0; in_ch<tensor._channels; in_ch++) {
      printf("\n in_ch=%d:\n ", in_ch);
      for (int i=0; i<25; i++) {
        printf("%f ", tensor._im2col[ (25*in_ch+i)*row_size + 0 ]);
      }
    }
    printf("\n");
  }
}

__global__ void KernelToCheckTheConvolutionConversion( Convolution2D<float> conv ) {
  if (blockIdx.x == 0 and threadIdx.x == 0) {
    printf("\nPrinting the values from the convolution array:\n");

    for (int out_ch=0; out_ch<1 /* conv._out_channels */; out_ch++) {
      for (int in_ch=0; in_ch<conv._in_channels; in_ch++) {
        printf("out_ch=%d, in_ch=%d:\n", out_ch, in_ch);
        for (int i=0; i<conv._size; i++) {
          for (int j=0; j<conv._size; j++) {
            printf("  %f ", ( conv._dev_data + (out_ch*conv._in_channels + in_ch)*conv._size*conv._size )[i*conv._size+j]);
          }
          printf("\n");
        }
        printf("\n");
      }
    }

    int row_size = PadToBoundary(conv._size*conv._size*conv._in_channels,4);
    // next, we need to do the same with the im2col matrix
    for (int out_ch=0; out_ch</*conv._out_channels*/1; out_ch++) {
      printf("out_ch=%d:\n  ", out_ch);
      for (int i=0; i<row_size; i++) {
        printf("%f ", ( conv._im2col_matrix + out_ch*row_size )[i] );
      }
      printf("\n");
    }
  }
}

int main() {
  Convolution2D<float> k1(6,128,5,false,1, true);
  k1.RandomFill();

  Tensor<float> input(64, 67, 67, 6, true, false, 1);
  input.RandomFill();
  
  k1.CreateIm2ColMatrices(input);
  #ifdef Debug
  KernelToCheckTheConvolutionConversion<<<1,1>>>(k1); // I'm satisfied this is done correctly
  DummyKernelToCheckIm2ColTensorTrafo<<<1,1>>>(input);
  #endif
  cudaDeviceSynchronize();

  // takes around 3ms with 64*6*67*67, as well as stride 1 and no padding accordinb to ncu
  Tensor<float> output = k1(input);

  // we need a tensor to write into
  Tensor<float> output_matmul = output.Like(true);
  output_matmul.Clear();
  
  // k1._N is the total number of pixels in each image
  const unsigned channels = output._channels;
  output_matmul._dev_data = Utils::GetDeviceArray<float>(k1._N*channels*input._num_images);

  // assuming M and N are divisible by 128
  const unsigned x_blocks = k1._N*64 / 128;
  const unsigned y_blocks = k1._M / 128;

  dim3 blocks(x_blocks,y_blocks,1);
  dim3 threads(256,1,1);
  Kernels::wangzyon::mysgemm_v7<128,128,8,8,8><<<blocks, threads>>>(k1._M, k1._N*64, k1._K, 1.0, k1._im2col_matrix, input._im2col, 0.0, output_matmul._dev_data);
  // Kernels::siboehm::MatMul<<<blocks, threads>>>(k1._M, k1._K, k1._N*64, k1._im2col_matrix, input._im2col, output_matmul._dev_data);
  cudaDeviceSynchronize();

  #ifdef Debug
  DummyKernelToCheckOurWorking<<<1,1>>>(output, output_matmul);
  CheckTheFirstConvolutionValue<<<1,1>>>(k1, input); // satisfied with this
  cudaDeviceSynchronize();
  #endif

  output_matmul.ConvertFromIm2Col();
  output_matmul.Unpad();

  assert(output_matmul == output);

  input.Clear();
  k1.Clear();
  output_matmul.Clear();
  output.Clear();
}