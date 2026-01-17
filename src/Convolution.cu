#include "Convolution.h"
#include "Tensor.h"
#include <iostream>

namespace Kernels {

/*
  TODO: can we write 
    int bid_y = blockIdx.y; int tid_y = threadIdx.y + blockDim.y * bid_y;
    instead? So that we can use the y blocks elsewhere?

    Answer - No! This would obviously double up in some areas, for instance with
    thread (0,1,0) and thread (1,0,0)

  Alternative strategies to try:
    - x blocks per image, y block per filter and z blocks for subsequent images
      - not so good, since we will need to load the same input data multiple times when we revisit each filter

*/
__global__ void
Convolution2D(Tensor<float> input, Tensor<float> output, Convolution2D<float> conv) {
  // x blocks to cover the whole image
  int bid_x = blockIdx.x; int tid_x = threadIdx.x + blockDim.x * bid_x ;
  // y blocks to cover subsequent images
  int bid_y = blockIdx.y; int tid_y = threadIdx.y + blockDim.y * bid_y;
  int bid_z = blockIdx.z;

  float* src = input.imageStart(bid_z);
  float* dst = output.imageStart(bid_z);

  const int stride  = conv._stride;
  const int padding = conv._padding;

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
              bool valid = ( in_y < input._height and in_x < input._width )
                       and ( in_y >= 0            and in_x >= 0 );
              float val = valid ? in_channel_start[(in_y) * input._width + in_x] : 0.0f;

              out_val += k_channel[i*conv._size+j] * val;
            }
          }
      }
      if (conv._with_relu)
        // write
        dst[tid_y*output._width + tid_x + k*output._width * output._height] = (out_val>0) ? out_val : 0;
      else
        // write
        dst[tid_y*output._width + tid_x + k*output._width * output._height] = out_val;
    }
  }
}

// this will need templating since we will be assuming that the width is 5
/*
  Idea here is to load 32*5 floats into shared memory
  Then calculate as many output pixels as we can
  Repeat for each channel
  Then write out to the output array

  I actually think that the single block should handle the whole image...

  I also don't think this will be any faster either

  Q: how do we calculate, given an output pixel, where the convolution "starts"?

  1st attempt. Let's try:
    - flat block. only 32 x threads in the x block
    - we want to write 32 output pixels to the output image
        - the final block on a row should compute the "leftover" stuff
    - subsequent x blocks should tile the input image (returning to load subsequent channels)
    - subsequent y blocks should handle different filters
    - subsequent images handled in a loop

  For now, we reuse the tensor inputs in arguments of the convolution. But once it works, we can 
  try and do some fancy stuff computing it on-the-fly

  this is where padding each tensor row to cache-line might really come in handy......

  // todo - relu
  
*/
__global__ void
Convolution2DSmem(Tensor<float> input, Tensor<float> output, ::Convolution2D<float> conv, int floats_per_block) {
  // going to assume that the image width is at least 32 here...
  int bid_x = blockIdx.x; int tid_x = threadIdx.x;
  int bid_y = blockIdx.y;

  extern __shared__ float s_array[];
  __shared__ float output_array[32];

  // how many blocks wide do we expect?
  int num_blocks_per_row = output._width / 32;

  // which "row" are we handling?
  // TODO: fix this. To get this working, let's hardcode output 
  // width of 32, meaing that the the bid_x is exactly the row we need
  int tile_row = bid_x;
  // which "column" are we handling?
  // int tile_col = bid_x / output._width;
  int tile_col = 0; // for testing, the output width is 32

  // condition for being the last block in a row is that (1+tile_row) % num_blocks_per_row == 0;
  bool last_tile [[maybe_unused]] = ((1+tile_row) % num_blocks_per_row == 0);

  for (int image_id=0; image_id<input._num_images; image_id++) {
    output_array[tid_x] = 0.0;
    for (int in_ch=0; in_ch<input._channels; in_ch++) {
      // calculate offset to start
      float* src = input.channelStart(image_id, in_ch) + tile_row*input._width*conv._stride + tile_col*floats_per_block;
    
      // load enough floats to compute the row, 5 times over
      // firstly, how many times will we have to loop? Again, hardcoding 32 here
      // TODO: does this account for stride correctly??
      int num_loops = 1 + floats_per_block / 32;
      for (int i=0; i<conv._size; i++) { // number of "rows" of our shared mem array
        for (int j=0; j<num_loops; j++) {
          if (j*blockDim.x + tid_x < floats_per_block)
            // j*32 stands in for j*blockDim.x
            s_array[tid_x + i*floats_per_block + j*32] = (src + i*input._width)[j*32 + tid_x];
        }
      }

      __syncthreads();
    
      // now we can do the convolution with the channel we loaded
      // y blocks handled the filters (output channels) and the loop
      // handles the input channels
      float* filter = conv.filterStart(bid_y, in_ch);
    
      // can we unroll this loop?
      for (int i=0; i<conv._size; i++) {
        for (int j=0; j<conv._size; j++) { //                       offset              + next row
          output_array[tid_x] += filter[i*conv._size + j] * s_array[ tid_x * conv._stride + i*floats_per_block + j ];
        }
      }
    } // channel loop

    // write the output array to the output image
    (output.channelStart(image_id, bid_y) + tile_row*output._width + tile_col*32)[tid_x] = output_array[tid_x];
  } // image loop
}

__global__ void
Convolution2DSmemTake2(Tensor<float> input, Tensor<float> output, ::Convolution2D<float> conv, int floats_per_block) {
  // going to assume that the image width is at least 32 here...
  int bid_x = blockIdx.x; int tid_x = threadIdx.x;
  int bid_y = blockIdx.y;

  __shared__ float output_array[32];

  // how many blocks wide do we expect?
  int num_blocks_per_row = output._width / 32;

  // which "row" are we handling?
  // TODO: fix this. To get this working, let's hardcode output 
  // width of 32, meaing that the the bid_x is exactly the row we need
  int tile_row = bid_x;
  // which "column" are we handling?
  // int tile_col = bid_x / output._width;
  int tile_col = 0; // for testing, the output width is 32

  // condition for being the last block in a row is that (1+tile_row) % num_blocks_per_row == 0;
  bool last_tile [[maybe_unused]] = ((1+tile_row) % num_blocks_per_row == 0);

  for (int image_id=0; image_id<input._num_images; image_id++) {
    output_array[tid_x] = 0.0;
    for (int in_ch=0; in_ch<input._channels; in_ch++) {
      // calculate offset to start
      float* src = input.channelStart(image_id, in_ch) + tile_row*input._width*conv._stride + tile_col*floats_per_block;
    
      // now we can do the convolution with the channel we loaded
      // y blocks handled the filters (output channels) and the loop
      // handles the input channels
      float* filter = conv.filterStart(bid_y, in_ch);
    
      // can we unroll this loop?
      for (int i=0; i<conv._size; i++) {
        for (int j=0; j<conv._size; j++) { //                    offset               + next row
          output_array[tid_x] += filter[i*conv._size + j] * src[ tid_x * conv._stride + i*input._width + j ];
        }
      }
    } // channel loop

    // write the output array to the output image
    (output.channelStart(image_id, bid_y) + tile_row*output._width + tile_col*32)[tid_x] = output_array[tid_x];
  } // image loop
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

  Tensor<float> output(input._num_images, out_width, out_height, _out_channels);

  // Call the other overload
  this->operator()(input, output);
  return output;
}

template<>
Tensor<float>& Convolution2D<float>::FastConv( const Tensor<float>& input, Tensor<float>& output ) {
  assert(output._channels == _out_channels);
  assert(output._width>=32);
  assert(_padding==0); // not ready for this yet

  // how many x blocks wide? Final block should be extra wide!!
  int block_width = output._width / 32;
  // how many deep? just simply the height of the output image

  // Use a loop for num_images instead of z blocks
  dim3 blocks( block_width*output._height, _out_channels, 1 );
  dim3 threads(32,1,1);

  // how many floats will we need to fetch to make sure we can write 32 floats to the output image?
  int floats_per_block = (32-1)*_stride + _size;

  Kernels::Convolution2DSmem<<<blocks, threads, 5*floats_per_block*sizeof(float)>>>(input, output, *this, floats_per_block);
  cudaDeviceSynchronize();

  return output;
}

template<>
Tensor<float>& Convolution2D<float>::FastConvTake2( const Tensor<float>& input, Tensor<float>& output ) {
  assert(output._channels == _out_channels);
  assert(output._width>=32);
  assert(_padding==0); // not ready for this yet

  // how many x blocks wide? Final block should be extra wide!!
  int block_width = output._width / 32;
  // how many deep? just simply the height of the output image

  // Use a loop for num_images instead of z blocks
  dim3 blocks( block_width*output._height, _out_channels, 1 );
  dim3 threads(32,1,1);

  // how many floats will we need to fetch to make sure we can write 32 floats to the output image?
  int floats_per_block = (32-1)*_stride + _size;

  Kernels::Convolution2DSmemTake2<<<blocks, threads>>>(input, output, *this, floats_per_block);
  cudaDeviceSynchronize();

  return output;
}

template<>
void Convolution2D<float>::RandomFill() {
  Utils::RandomFill(_dev_data, totalSize());
}


// we will need to put this on the gpu
template<>
Convolution2D<float> Convolution2D<float>::Flip() {
  assert(_stride==1);
  Convolution2D<float> output( _out_channels, _in_channels, _size, false, 1, true);
  assert(output._host_data);

  int size2 = _size*_size;

  // make sure we have the original data on the host
  CopyToHost();

  // we need to take the filters, flip each of them and reverse the orders
  for (int out=0; out<_out_channels; out++) {
    for (int in=0; in<_in_channels; in++) {
      // get the filter
      float* kernel_start_input  = _host_data + out*_in_channels*size2 + in*size2;
      float* kernel_start_output = output._host_data + in*_out_channels*size2 + out*size2;

      // now finally, we need to flip the kernels
      for (int i=0; i<_size; i++) {
        for (int j=0; j<_size; j++) {
          kernel_start_output[i*_size+j] = kernel_start_input[ (_size-1-i)*_size + (_size-1-j) ];
        }
      }
    }
  }

  output.CopyToDevice();
  return output;
}


template<>
Tensor<float> Convolution2D<float>::Backward(Tensor<float>& input, Tensor<float>& output_deriv, Tensor<float>& gradient) {
  assert(input._num_images == output_deriv._num_images);
  assert(input._channels == _in_channels);
  assert(gradient._width == _size);
  assert(gradient._num_images == _out_channels);
  assert(gradient._channels == _in_channels);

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

