#ifdef UNDEFINED_CONDITION


#include "Convolution.h"
#include "Utils.h"
#include "Tensor.h"
#include "MatMul.h"


int main() {
  for (int in_size=50; in_size<140; in_size++) {
    Convolution2D k1(6,128,5,false,2, true, 2);
    k1.RandomFill();
  
    Tensor input(64, in_size, in_size, 6, true, false, 1);
    input.RandomFill();
    
    k1.CreateIm2ColConvMatrix(input);
    k1.CreateIm2ColTensorMatrix(input);
    cudaDeviceSynchronize();
  
    // takes around 3ms with 64*6*67*67, as well as stride 1 and no padding accordinb to ncu
    Tensor output = k1(input);

    const int num_tiles = (output._width%32==0) ? output._width/32 : 1+output._width/32;
    std::cout << "\n\n+++Starting image size " << in_size
      << ". Output size is " << output._width << " and we need " << num_tiles << " block tiles to cover+++\n\n\n";

    // we need a tensor to write into
    Tensor output_matmul = output.Like(true);
    output_matmul.Clear();
    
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
    k1.Clear();
    output_matmul.Clear();
    output.Clear();
  }
}

#else 
int main() {}

#endif
