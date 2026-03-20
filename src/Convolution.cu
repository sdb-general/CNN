#include "Convolution.h"
#include "Tensor.h"
#include <iostream>

#include "Convolution_kernels.h"

/*
  TODO: insert some usage of void * __builtin_assume_aligned (const void *exp, size_t align)
    where the align argument is in bytes.

    https://eunomia.dev/others/cuda-tutorial/12-advanced-gpu-customizations/

    read some of these later. we could switch to half precision later...
*/

namespace Kernels {

/*
  This is the canonical working convolution. Albeit very slowly.
*/
__global__ void
Convolution2D(Tensor<float> input, Tensor<float> output, Convolution2D<float> conv) {
  // x and y blocks to cover the whole image
  int bid_x = blockIdx.x; int tid_x = threadIdx.x + blockDim.x * bid_x ;
  int bid_y = blockIdx.y; int tid_y = threadIdx.y + blockDim.y * bid_y;
  // z blocks to cover subsequent images
  int bid_z = blockIdx.z;

  float* src = input.imageStart(bid_z);
  float* dst = output.imageStart(bid_z);

  const int stride  = conv._stride;
  const int padding = conv._padding;

  int in_width  = (input._pad)  ? input._width_padding  : input._width;
  int out_width = (output._pad) ? output._width_padding : output._width;

  // for now, assume we're over-subscribed in terms of threads
  if ( tid_x < output._width && tid_y < output._height ) {
    for (int k=0; k<output._channels; k++) {
      float out_val = 0.0;
      for (int ch=0; ch<input._channels; ch++) {
          float* k_channel = conv.filterStart(k, ch);

          float* in_channel_start = input.channelStart(bid_z, ch);
          for (int i=0; i<conv._size; i++) {
            for (int j=0; j<conv._size; j++) {
              int in_x = tid_x*stride + j - padding;
              int in_y = tid_y*stride + i - padding;
              //                                             this comparison is correct, even for padded version!
              bool valid = ( in_y < input._height and in_x < input._width )
                       and ( in_y >= 0            and in_x >= 0 );
              float val = valid ? in_channel_start[(in_y) * in_width + in_x] : 0.0f;

              out_val += k_channel[i*conv._size+j] * val;
            }
          }
      }
      if (conv._with_relu)
        // write
        dst[tid_y*out_width + tid_x + k*out_width * output._height] = (out_val>0) ? out_val : 0;
      else
        // write
        dst[tid_y*out_width + tid_x + k*out_width * output._height] = out_val;
    }
  }
}

// this will need templating since we will be assuming that the width is 5
/*
  Q: how do we calculate, given an output pixel, where the convolution "starts"?

  1st attempt. Let's try:
    - flat block. only 32 x threads in the x block
    - we want to write 32 output pixels to the output image
        - the final block on a row should compute the "leftover" stuff
    - subsequent x blocks should tile the input image (returning to load subsequent channels)
    - subsequent y blocks should handle different filters
    - subsequent z blocks handle each image

  For now, we reuse the tensor inputs in arguments of the convolution. But once it works, we can 
  try and do some fancy stuff computing it on-the-fly

  this is where padding each tensor row to cache-line might really come in handy......

  // todo - relu

  each block should have 8x8 threads...
  or rather, 8x8x16 so that the z threads handle the output channels
*/
__global__ void
Convolution2DSmem(float* __restrict__ input, float* __restrict__ output, const float* __restrict__ kernel,
  int kernel_size, int in_channels, int out_channels, int stride, int padding, int in_image_size, int in_image_width, int in_image_width_padding,
  int out_image_size, int out_image_width, int out_image_width_padding) {
  extern __shared__ float prefetch[];

  int tileSize = blockDim.x;
  // padding should be inserted here
  int tileSizeWithPadding = tileSize*stride + kernel_size - 1;

  int tid_x = blockDim.x * blockIdx.x + threadIdx.x;
  int tid_y = blockDim.y * blockIdx.y + threadIdx.y;

  // load the input tile into shared memory
  for (int in_ch=threadIdx.z; in_ch<in_channels; in_ch+=blockDim.z) {
    // put an if statement in here later... we should write zeroes into the smem array
    // where the padding demands it
    float val;
    for (int dy=threadIdx.y; dy<tileSizeWithPadding; dy+= tileSize) {
      for (int dx=threadIdx.x; dx<tileSizeWithPadding; dx+=tileSize) {
        int in_x = blockIdx.x*blockDim.x*stride+dx - padding;
        int in_y = blockIdx.y*blockDim.y*stride+dy - padding;
        val = (in_x>=0 and in_x<in_image_width) and (in_y>=0 and in_y<in_image_width) ?
              (input + in_image_size*(blockIdx.z*in_channels + in_ch))[
              in_x + (in_y)*in_image_width_padding
              ] :
              0.0f;
        prefetch[
          tileSizeWithPadding*tileSizeWithPadding*in_ch + dx + dy*tileSizeWithPadding
        ] = val;
      }
    }
  }

  __syncthreads();

  if ( tid_x < out_image_width and tid_y < out_image_width ) {
    for (int o_ch=threadIdx.z; o_ch<out_channels; o_ch+=blockDim.z) {
      float out_val = 0.0f;
      for (int in_ch=0; in_ch<in_channels; in_ch++) {
        for (int j=0; j<kernel_size; j++) {
          for (int i=0; i<kernel_size; i++) {
            float in_val = prefetch[ stride*threadIdx.x + i + tileSizeWithPadding*( stride*threadIdx.y + j) + in_ch*tileSizeWithPadding*tileSizeWithPadding];
            float k_val  = kernel[ kernel_size*kernel_size*( o_ch*in_channels + in_ch ) + i + j*kernel_size];
            out_val += in_val * k_val;
          }
        }
      }
      // write back
      output[ out_image_size*( o_ch + blockIdx.z*out_channels ) + tid_y*out_image_width_padding + tid_x ] = out_val;
    }
  }
}


// since all of the input channels contribute to the output,
// we are just going to accumulate in-place
//
// Just run with one block of 32 threads. The output is 5x5
// Need one x block per out_channel and one y block per in_channel
__global__ void
Convolution2DGradient( Tensor<float> input, Tensor<float> output_deriv, ::Convolution2D<float> gradient ) {
  // x blocks for subsequent filters
  int bid_x = blockIdx.x; int tid_x = threadIdx.x;
  int bid_y = blockIdx.y; // int tid_y = threadIdx.y;

  const int stride  = gradient._stride;
  const int padding = gradient._padding;

  // we want one thread for each point in the gradient tensor.
  // so 6*3*5*5 is 450

  // we want each filter to be cared for by each block
  float* filter_start = gradient.filterStart(bid_x, bid_y); // write to this

  // then we need to perform our convolution. We will slide the 
  // output_deriv over the input tensor, and writing something
  // 5x5 back to the gradient. And do that once per batch

  // this should be tid_x < output._width && tid_y < output._height, but
  // we eschew the use of the tid_y since we flatten our thread usage.
  // this just checks we have authority to write output

  // first do the one batch, and then revisit after
  if (tid_x < gradient._size*gradient._size) {
    int in_x      = tid_x % gradient._size; // makes sure this is in range 0->4
    int in_y      = tid_x / gradient._size; // makes sure we get correct row offset
    float out_val = 0.0;

    for (int im=0; im<input._num_images; im++) {
  
      // get the pointer to the input (larger)
      float* input_ptr = input._dev_data + bid_y*input.imageSize() + im*input.channelSize();
  
      // pointer to the output (smaller)
      float* output_ptr = output_deriv._dev_data + bid_x*output_deriv.imageSize() + im*output_deriv.channelSize();
  
  
      for (int i=0; i<output_deriv._height; i++) {
        for (int j=0; j<output_deriv._width; j++) {
          int I = in_x + j*stride - padding;
          int J = in_y + i*stride - padding;
          bool valid = (I>=0 and I<input._width) and (J>=0 and J<input._width);
          out_val += (valid) ?
            output_ptr[ i*output_deriv._width + j ] * input_ptr[ (I) + (J)*input._width ] :
            0.0;
        }
      }
    }
    // now we need to write output
    filter_start[tid_x] = out_val;
  }
}

// over-subscribe the threads here. conv should have (in the first instance) 6 in channels and 8 out channels
// so we should run with one x block per image, and one y block per _in_channel
//
// One large, flattened x block to cover the whole image, one y block per channel and finally
// one z block per image!
__global__ void
Convolution2DBackprop( Tensor<float> loss, Tensor<float> passback, ::Convolution2D<float> conv ) {
  // using flat x blocks to cover the whole image
  int bid_x = blockIdx.x;
  int tid_x = (threadIdx.x + blockDim.x * bid_x) % passback._width;
  int tid_y = (threadIdx.x + blockDim.x * bid_x) / passback._width;

  const int size     = conv._size;
  const int stride   = conv._stride;
  const int conv_pad = conv._size - 1 - conv._padding;
  
  // one of these per image
  int bid_y = blockIdx.y; int bid_z = blockIdx.z;

  // where are we writing to?
  float* dst = passback.channelStart(bid_z, bid_y);

  if (tid_x < passback._width and tid_y < passback._height) {
    float out_val = 0.;

    for (int o_ch=0; o_ch<conv._out_channels; o_ch++) {
      float* filter   = conv.filterStart(o_ch, bid_y);
      float* loss_ptr = loss.channelStart(bid_z, o_ch);

      for (int i=0; i<size; i++) {
        for (int j=0; j<size; j++) {
          // we're losing a lot of threads here
          bool valid = ((tid_x+j) - conv_pad >= 0)                 and ((tid_y+i) - conv_pad >= 0)
                  and  ((tid_x+j) - conv_pad < loss._width*stride) and ((tid_y+i) - conv_pad < loss._height*stride)
                  and  ((tid_x+j  - conv_pad) % stride == 0)       and ((tid_y+i  - conv_pad) % stride == 0);
          float val  = valid ?
            filter[ (size-1-i)*size + (size-1-j) ] * loss_ptr[(tid_y+i-conv_pad)/stride*loss._width+(tid_x+j-conv_pad)/stride]
            : 0.0;
          out_val += val;
        }
      }
    }
    dst[ tid_y*passback._width+tid_x ] = out_val;
  }
}

__global__ void ConvertConvolutionToMatrix(float* __restrict__ dev_data, float* __restrict__ matrix,
  int in_channels, int kernel_size, int row_size) {
  for (int i= threadIdx.x; i<kernel_size*kernel_size*in_channels; i+= blockDim.x )
    (matrix + blockIdx.x*row_size)[i] = (dev_data + blockIdx.x*kernel_size*kernel_size*in_channels)[i];
}

} // namespace Kernels


template<>
Tensor<float>& Convolution2D<float>::operator()( const Tensor<float>& input, Tensor<float>& output ) {
  assert(output._channels == _out_channels);

  // assumes the image is square
  dim3 blocks(1 + output._width/8, 1 + output._width/8, input._num_images);
  // TODO: Make this the smallest multiple of 8 bigger than the input width
  dim3 threads(8,8,1);

  Kernels::Convolution2D<<<blocks, threads>>>(input, output, *this);
  cudaDeviceSynchronize();

  return output;
}


template<>
Tensor<float> Convolution2D<float>::operator()(const Tensor<float>& input) {
  int out_width  = 1 + ( input._width  + 2*_padding - ( _size-1 ) - 1 ) / _stride;
  int out_height = 1 + ( input._height + 2*_padding - ( _size-1 ) - 1 ) / _stride;

  Tensor<float> output(input._num_images, out_width, out_height, _out_channels, true, input._pad, input._pad_size);

  // Call the other overload
  this->operator()(input, output);
  return output;
}

template<>
Tensor<float>& Convolution2D<float>::FastConv( const Tensor<float>& input, Tensor<float>& output ) {
  assert(output._channels == _out_channels);
  assert(input._pad and output._pad);
  assert(input._channels == _in_channels and output._channels == _out_channels);

  // each block will launch with 8*8 threads, and the x,y blocks should tile the image
  int num_blocks = (output._width % 8 == 0) ? (output._width / 8) : ( 1 + output._width / 8 );

  dim3 blocks(num_blocks, num_blocks, input._num_images );
  dim3 threads(8,8, 16);

  // to calculate 8 output pixels, we need (8*stride + (size-1)) * (8*stride + (size-1)) * in_channels
  // per block
  int total_tile_size = (8*_stride + (_size-1)) * (8*_stride + (_size-1)) * input._channels;

  Kernels::Convolution2DSmem<<<blocks, threads, total_tile_size*sizeof(float)>>>(
    input._dev_data, output._dev_data,
    _dev_data, _size, input._channels, output._channels, _stride,
    _padding, input.imageSize(), input._width, input._width_padding, output.imageSize(), output._width, output._width_padding
  );
  cudaDeviceSynchronize();

  return output;
}

template<>
void Convolution2D<float>::RandomFill() {
  Utils::RandomFill(_dev_data, totalSize());
}

template<>
Tensor<float> Convolution2D<float>::Backward(Tensor<float>& input, Tensor<float>& output_deriv, Tensor<float>& gradient) {
  assert(input._num_images == output_deriv._num_images);
  assert(input._channels == _in_channels);
  assert(gradient._width == _size);
  assert(gradient._num_images == _out_channels);
  assert(gradient._channels == _in_channels);
  assert(!input._pad);

  Convolution2D<float> dW(_in_channels, _out_channels, _size, false, _stride, false, _padding);
  // steal the dev data from the gradient tensor that we pass in. Eventually this will be a member
  // variable, rather than coming in by reference. But this works for the tests for now
  dW._dev_data = gradient._dev_data;

  dim3 blocks(_out_channels, _in_channels, 1);
  dim3 threads(32,1,1);
  Kernels::Convolution2DGradient<<<blocks, threads>>>( input, output_deriv, dW );
  cudaDeviceSynchronize();

  /*+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
  /*                       full conv for the return tensor                               */
  /*+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/

  Tensor<float> passback = input.Like();

  // One flattened x block to cover the whole image, one y block per channel and finally
  // one z block per image
  dim3 blocks2(1+input._width*input._height/32, this->_in_channels, input._num_images);
  dim3 threads2(32,32,1);
  Kernels::Convolution2DBackprop<<<blocks2, threads2>>>( output_deriv, passback, *this );
  cudaDeviceSynchronize();

  return passback;
}

/*
Might be best to make a tensor object!!!
*/
template<>
void Convolution2D<float>::CreateIm2ColConvMatrix(Tensor<float>& input) {
  assert(input._channels == _in_channels);

  // allocate if we need. the size won't change, but the values might (i.e. once
  // we have updated the weights after a round of training)
  if (_im2col_matrix) {
    cudaFree(_im2col_matrix);
  }
  // We would like to use the totalSize() helper function here. But I've made a committment
  // to having the rows be a multiple of the cache line for some reason

  // This is the common dimension, K. Only needs to be padded to 8
  int row_size_A = PadToBoundary(_size*_size*_in_channels, 8);
  int col_size_A = PadToBoundary(_out_channels, 128);
  int output_image_width = 1 + ( input._width  + 2*_padding - ( _size-1 ) - 1 ) / _stride;
  int row_size_matrix  = PadToBoundary(output_image_width*output_image_width, 4);

  // Store these sizes for later
  _M = col_size_A; _K = row_size_A; _N = row_size_matrix;

  _im2col_matrix = Utils::GetDeviceArray<float>( row_size_A*col_size_A );
  // we can't just copy the bytes over, since the rows must be padded too

  // now we need to launch the kernel to flatten each of the channels
  // and turn them into rows of a matrix. This won't be particularly fast
  // right now
  dim3 blocks(_out_channels, 1, 1);
  dim3 threads(32,1,1);
  Kernels::ConvertConvolutionToMatrix<<<blocks, threads>>>(_dev_data, _im2col_matrix, _in_channels, _size, row_size_A);
  cudaDeviceSynchronize();
}

template<>
void Convolution2D<float>::CreateIm2ColTensorMatrix(Tensor<float>& input) {
  assert(input._channels == _in_channels);

  // This is the common dimension, K. Only needs to be padded to 8
  int row_size_A = PadToBoundary(_size*_size*_in_channels, 8);
  int col_size_A = PadToBoundary(_out_channels, 128);

  // how wide do we want our rows?
  int output_image_width = 1 + ( input._width  + 2*_padding - ( _size-1 ) - 1 ) / _stride;
  // this is the actual width of the column in our fancy matrix...
  // We want it to be (out_image_width*out_image_height), padded to 32 float boundary

  // used to be 64, but we need the images to be 4-padded, instead of 2-padded. So we can ask
  // for weaker condition of 32 instead
  assert(input._num_images % 32 == 0);
  int row_size_matrix  = PadToBoundary(output_image_width*output_image_width, 4);
  int col_size_matrix  = row_size_A; // this is the common dimension, which we don't need to pad!!!

  // Store these sizes for later
  _M = col_size_A; _K = row_size_A; _N = row_size_matrix;

  // hand over to the tensor itself to set its pointer
  input.AllocIm2ColMatrix(row_size_matrix*col_size_matrix*input._num_images);

  // we loop over the channels
  constexpr int tile_size = 32;
  // how many tiles to cover the output matrix?
  const int num_tiles = (output_image_width%32==0) ? output_image_width/32 : 1+output_image_width/32;
  dim3 im2col_threads(tile_size,tile_size,1);
  dim3 im2col_blocks(num_tiles,num_tiles,input._num_images);

  // TODO: blockidx.z for the subsequent images or something...
  if (_size==5 and _stride==1) {
    switch (_padding) {
      case 0:
        Kernels::Im2Col<tile_size,5,1,0> <<< im2col_blocks, im2col_threads >>>( input._dev_data, input._im2col, input._channels,
          input._width_padding, input.imageSize(), row_size_matrix, output_image_width, input._num_images
        ); break;
      case 1:
        Kernels::Im2Col<tile_size,5,1,1> <<< im2col_blocks, im2col_threads >>>( input._dev_data, input._im2col, input._channels,
          input._width_padding, input.imageSize(), row_size_matrix, output_image_width, input._num_images
        ); break;
      case 2:
        Kernels::Im2Col<tile_size,5,1,2> <<< im2col_blocks, im2col_threads >>>( input._dev_data, input._im2col, input._channels,
          input._width_padding, input.imageSize(), row_size_matrix, output_image_width, input._num_images
        ); break;
      default:
        std::cerr << "Haven't got padding " << _padding << " working yet\n"; std::abort();
    }
    cudaDeviceSynchronize();
  }
  else if (_size==5 and _stride==2) {
    switch (_padding) {
      case 0:
        Kernels::Im2Col<tile_size,5,2,0> <<< im2col_blocks, im2col_threads >>>( input._dev_data, input._im2col, input._channels,
          input._width_padding, input.imageSize(), row_size_matrix, output_image_width, input._num_images
        ); break;
      case 1:
        Kernels::Im2Col<tile_size,5,2,1> <<< im2col_blocks, im2col_threads >>>( input._dev_data, input._im2col, input._channels,
          input._width_padding, input.imageSize(), row_size_matrix, output_image_width, input._num_images
        ); break;
      case 2:
        Kernels::Im2Col<tile_size,5,2,2> <<< im2col_blocks, im2col_threads >>>( input._dev_data, input._im2col, input._channels,
          input._width_padding, input.imageSize(), row_size_matrix, output_image_width, input._num_images
        ); break;
      default:
        std::cerr << "Haven't got padding " << _padding << " working yet\n"; std::abort();
    }
    cudaDeviceSynchronize();
  }
  else {
    std::cerr << "Haven't figured out the nice way to do these template params....\n";
    std::abort();
  }
}
