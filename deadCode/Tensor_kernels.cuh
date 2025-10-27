// // #pragma once <-- commented to avoid multiple includes!

// namespace Kernels {

// template <typename SourceType, typename TargetType>
// __global__ void ConvertType( TargetType* dst, SourceType* src, uint32_t width, uint32_t height, uint32_t num_images, uint32_t channels) {
//   uint32_t array_length = width * height * num_images * channels;

//   int tid_x = blockIdx.x * blockDim.x + threadIdx.x; // int bid_x = blockIdx.x;

//   // TODO: do we want to normalise here?
//   if (tid_x < array_length)
//     dst[ tid_x ] = static_cast<TargetType>( src[  tid_x ] );
// }

// /*
// If we get bank conflicts, add some padding

// Note that we are hardcoding the kernel size and the stride!
// */
// template <typename dtype>
// __global__ void Convolute(dtype* dst_tensor, dtype* src_tensor, dtype* kernel,
//   uint32_t in_channels=3, uint32_t out_channels=1, uint32_t image_width=32, uint32_t image_height=32)
// {
//   extern __shared__ dtype image_buffer[];
//   uint32_t image_size = image_width * image_height;

//   // x blocks should handle each image
//   int bid_x = blockIdx.x;
//   int tid_x = threadIdx.x; int tid_y = threadIdx.y;
//   const int total_threads_per_block = blockDim.x * blockDim.y; // ignore z since we launch with 1 there

//   dtype* image_base_r = src_tensor + bid_x * image_size * in_channels;
//   // dtype* image_base_g = image_base_r + image_size;
//   // dtype* image_base_b = image_base_r + image_size * 2;

//   // this is a stupid way to do this, but we are loading each image into smem
//   // one after another. We probably need to pad the smem buffer
//   // 4 is also the wrong number. We can calculate the one on the fly
//   for (int i=0; i<4; i++) {
//     int offset = tid_y * blockDim.y + tid_x + i * total_threads_per_block;
//     if (offset < image_size * in_channels)
//       image_buffer[tid_y * image_width + tid_x] = image_base_r[tid_y * image_width + tid_x];
//   }

//   // should have the whole thing in smem by now
//   __syncthreads();

//   // we don't want to do this with all threads!! Only the ones that will
//   // be writing output!!
//   dtype output = 0;
//   for (int i=0; i<3; i++) {
//     for (int j=0; j<3; j++) {
//       // wrong index on the image buffer! needs to get top three elements, next three from row,
//       // final three from final row i.e. the kernel size itself
//       output += kernel[i*3 +j] * image_buffer[tid_y * image_width + tid_x];
//     }
//   }
// }

// /*
//   How are we going to get the multiple kernels in?
//   Output needs to be some kind of array.

//   For now, we write to shared memory
// */
// template <typename dtype>
// __global__ void ConvoluteSingleChannel(dtype* dst_tensor, dtype* src_tensor, dtype* kernels,
//   uint32_t width_in, uint32_t height_in, uint32_t width_out,
//   uint32_t height_out, uint32_t num_images, uint32_t num_kernels, uint32_t k_w, uint32_t k_h) {
//   // this will definitely need padding

//   uint32_t image_size_in  = width_in  * height_in;
//   uint32_t image_size_out = width_out * height_out;

//   // image is 8*8, so we launch with a single warp!
//   int tid_x = threadIdx.x; int bid_x = blockIdx.x;
//   int tid_y = threadIdx.y; int bid_y = blockIdx.y;
//   const int total_threads_per_block = blockDim.x * blockDim.y; // ignore z since we launch with 1 there

//   // fuck the shared memory for now
//   dtype* image_base_src = src_tensor + bid_x * image_size_in;
//   dtype* image_base_dst = dst_tensor + bid_x * image_size_out;

//   // TODO: MULTIPLE KERNELS
//   if (tid_x < width_out and tid_y < height_out) {
//     dtype output = 0;

//     // doing this loop the other way round can be unrolled more effectively
//     for (int i=0; i<k_h; i++) {
//       for (int j=0; j<k_w; j++) {
//         output += kernels[i*k_w + j] * image_base_src[ (tid_y + i) * width_in + tid_x + j ];
//       }
//     }
//     image_base_dst[tid_y*width_out + tid_x] = output;
//   }
//   __syncthreads();

//   if (bid_x==0 and bid_y==0 and tid_x == 0 and tid_y == 0) {
//     for (int i=0; i<height_out; i++) {
//       for (int j=0; j<width_out; j++) {
//         printf("%f ", image_base_dst[i*width_out+j]);
//       }
//       printf("\n");
//     }
//   }
// }


// template <typename dtype>
// __global__ void Kernels::Pad<dtype>(dtype* dst, dtype* src, uint32_t width, uint32_t height, uint32_t pad_size, uint32_t num_images, uint32_t old_image_size, uint32_t new_image_size) {
//   extern __shared__ dtype image_buffer[];

//   // next, write the image into the middle
//   int new_image_width  = width  + 2 * pad_size;
//   int new_image_height = height + 2 * pad_size;

//   // the x block is for each subsequent image
//   // the y block is for each channel                                                   make sure we don't overlap
//   dtype* image_base_src = src + blockIdx.x * old_image_size + blockIdx.y * num_images * blockDim.y;
//   dtype* image_base_dst = dst + blockIdx.x * new_image_size + blockIdx.y * num_images * blockDim.y;
//   int tid_x = threadIdx.x; // int bid_x = blockIdx.x;
//   int tid_y = threadIdx.y; // int bid_y = blockIdx.y;

//   // load the image, one dtype per thread. Might not actually be necessary
//   image_buffer[ tid_y * width + tid_x ] = image_base_src[ tid_y * width + tid_x ];

//   // easiest way to make this correct is to write all zeroes into the entire image range,
//   // including the region which is padding between the padded images,
//   //  then we can check that later.
  
//   // warning: hardcoding this since i know the launch is 1024 threads
//   // on an image of 1312 bytes. (or maybe 1296 after removing the padding)
  
//   const int total_threads_per_block = blockDim.x * blockDim.y; // ignore z since we launch with 1 there
//   for (int i = 0; i < 2; i++) {
//     int offset = tid_y * blockDim.y + tid_x + i * total_threads_per_block;
//     if ( offset < new_image_size ) {
//       image_base_dst[offset] = 0; // should be zero
//     }
//   }

//   __syncthreads();

//   // skip first couple of rows (i.e. ignore the padding)
//   dtype* first_row = image_base_dst + pad_size * new_image_width;
//   first_row[ tid_y * new_image_width + tid_x + pad_size ] = image_buffer[ tid_y * width + tid_x ];
// }

// } // namespace Kernels
