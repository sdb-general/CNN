#include "Convolution.h"
#include "Tensor.h"
#include <iostream>

namespace Kernels {

/*
  TODO: this can't handle padding
  TODO: this can't handle images wider than 32 pixels

  TODO: I think the convolution strategy has to be adaptive to the image
    size and number channels/number of kernels.
    We should do something like:
      - Find the largest region of the image that could fit in shared memory
      - By that we mean, we wanna find a region of the output image that we could
        store all of the channels in
      - That way we could load the first channel of the input image, apply all of
        the kernels to it, and store each of the channels in shared memory
      - Repeat this for all channels of the input image, and then store this portion
        in main memory
      - Other blocks can handle all other portions of all other images
      - This approach could benefit from a switch to storing channel-first (i.e. not how we
        currently do it).
      - We should handle that way after we've finished correctness

  Notes - at the end I've written it to accumulate instead of write. This is intended for the
    backwards layer, but I've had to modify the Tensor constructor to memset the device pointer
    to 0.
*/
__global__ void
Convolution2D(Tensor<float> input, Tensor<float> output, Convolution2D<float> conv) {
  // x blocks for subsequent images
  int bid_x = blockIdx.x; int tid_x = threadIdx.x;
  /*int bid_y = blockIdx.y;*/ int tid_y = threadIdx.y;

  float* src = input.imageStart(bid_x);
  float* dst = output.imageStart(bid_x);

  // for now, assume we're over-subscribed in terms of threads
  if ( tid_x < output._width && tid_y < output._height ) {
    for (int k=0; k<output._channels; k++) {
      float out_val = 0.0;
      for (int ch=0; ch<input._channels; ch++) {
          float* k_channel = conv.filterStart(k, ch);

          float* in_channel_start = input.channelStart(bid_x, ch);
          for (int i=0; i<conv._size; i++) {
            for (int j=0; j<conv._size; j++) {
              int in_x = tid_x*conv._stride + j;
              int in_y = tid_y*conv._stride + i;
              bool valid = ( in_y < input._height and in_x < input._width );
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
          out_val += output_ptr[ i*output_deriv._width + j ] * input_ptr[ (in_x + j) + (in_y + i)*input._width ];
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
// Note each of the passback channels needs to be written to by all of the 
//
//
//
//
__global__ void
Convolution2DBackprop( Tensor<float> loss, Tensor<float> passback, ::Convolution2D<float> conv ) {
  // x blocks for subsequent images
  int bid_x = blockIdx.x; int tid_x = threadIdx.x;

  const int size = conv._size;
  
  // y block for each channel of the passback tensor (should be fewer than the loss tensor)
  // i.e., one y block for each in_channel
  int bid_y = blockIdx.y; int tid_y = threadIdx.y;

  // where are we writing to?
  float* dst = passback.channelStart(bid_x, bid_y);

  if (tid_x < passback._width and tid_y < passback._height) {
    float out_val = 0.;

    for (int o_ch=0; o_ch<conv._out_channels; o_ch++) {
      float* filter   = conv.filterStart(o_ch, bid_y);
      float* loss_ptr = loss.channelStart(bid_x, o_ch);

      for (int i=0; i<size; i++) {
        for (int j=0; j<size; j++) {
          bool valid = ((tid_x+j) < loss._width) and ((tid_y+i) < loss._height);
          float val  = valid ?
            filter[ (size-1-i)*size + (size-1-j) ] * loss_ptr[(tid_y+i)*loss._width+(tid_x+j)] : 0.0;
          out_val += val;
        }
      }
    }
    dst[ tid_y*passback._width+tid_x ] = out_val;
  }

}

/*
Should probably try and cache the argmaxes!
*/
__global__ void
MaxPool2D(Tensor<float> input, Tensor<float> output) {
  // x block for each image
  // y blocks for each channel
  /*int bid_x = blockIdx.x;*/ int tid_x = threadIdx.x;
  /*int bid_y = blockIdx.y;*/ int tid_y = threadIdx.y;

  // start of each channel
  float* channel_start_src = input.channelStart(blockIdx.x, blockIdx.y);
  float* channel_start_dst = output.channelStart(blockIdx.x, blockIdx.y);

  // proceed as before
  if ( tid_x < output._width && tid_y < output._height ) {
    float lMax = -9e99;

    for (int i=0; i<2; i++) {
      for (int j=0; j<2; j++) {
        // stride is baked in here with the *2 factor
        int in_x = tid_x*2 + j;
        int in_y = tid_y*2 + i;

        // this is actually always true. But it's good to keep
        // it for when we need to pad later
        bool valid = (in_x < input._width and in_y < input._height);
        float val  = valid ? channel_start_src[ in_y * input._width + in_x ] : 0.0f;
        lMax = max( lMax, val );
      }
    }

    channel_start_dst[tid_y*output._width + tid_x] = lMax;
  }
}

__global__ void
MaxPool2DLoss(Tensor<float> original_input, Tensor<float> output_losses, Tensor<float> pass_back) {
  // x block for each image
  // y blocks for each channel
  /*int bid_x = blockIdx.x;*/ int tid_x = threadIdx.x;
  /*int bid_y = blockIdx.y;*/ int tid_y = threadIdx.y;

  // start of each channel
  float* original_input_ptr = original_input.channelStart(blockIdx.x, blockIdx.y);
  float* output_losses_ptr  = output_losses.channelStart(blockIdx.x, blockIdx.y);
  float* pass_back_ptr      = pass_back.channelStart(blockIdx.x, blockIdx.y);

  if ( tid_x < output_losses._width && tid_y < output_losses._height ) {
    float lMax = -9e99;
    int l_i_max = -1;
    int l_j_max = -1;


    // scan the original input for the argmax within the window
    for (int i=0; i<2; i++) {
      for (int j=0; j<2; j++) {
        int in_x = tid_x*2 + j;
        int in_y = tid_y*2 + i;

        float val  = original_input_ptr[ in_y * original_input._width + in_x ];
        lMax = max( lMax, val );
        if (val == lMax) { l_i_max = in_x; l_j_max = in_y; }
      }
    }

    pass_back_ptr[ l_j_max*pass_back._width + l_i_max ] = output_losses_ptr[tid_y*output_losses._width + tid_x];
  }
}

} // namespace Kernels


template<>
Tensor<float>& Convolution2D<float>::operator()( const Tensor<float>& input, Tensor<float>& output ) {
  assert(output._channels == _out_channels);

  dim3 blocks(input._num_images, 1, 1);
  // TODO: Make this the smallest multiple of 8 bigger than the input width
  dim3 threads(32,32,1);

  Kernels::Convolution2D<<<blocks, threads>>>(input, output, *this);
  cudaDeviceSynchronize();

  return output;
}


template<>
Tensor<float> Convolution2D<float>::operator()(const Tensor<float>& input) {
  int out_width  = 1 + ( input._width  - ( _size-1 ) - 1 ) / _stride;
  int out_height = 1 + ( input._height - ( _size-1 ) - 1 ) / _stride;

  Tensor<float> output(input._num_images, out_width, out_height, _out_channels);

  // Call the other overload
  this->operator()(input, output);
  return output;
}

template<>
Tensor<float>& Convolution2D<float>::FullConvolution(const Tensor<float>& input, Tensor<float>& output) {
  assert(!_with_relu);
  dim3 blocks(input._num_images, 1, 1);
  // TODO: Make this the smallest multiple of 8 bigger than the input width
  dim3 threads(32,32,1);

  Kernels::Convolution2D<<<blocks, threads>>>(input, output, *this);
  cudaDeviceSynchronize(); 

  return output;
}

template<>
Tensor<float> Convolution2D<float>::FullConvolution(const Tensor<float>& input) {
  // TODO correct this. Doesn't accept stride > 1
  int out_width  = input._width  + _size - _stride;
  int out_height = input._height + _size - _stride;

  Tensor<float> output(input._num_images, out_width, out_height, _out_channels);

  // call the other overload
  FullConvolution(input, output);

  return output;
}

template<>
void Convolution2D<float>::RandomFill() {
  Utils::RandomFill(_dev_data, totalSize());
}

template<>
Tensor<float> MaxPool2D(Tensor<float>& input) {
  assert(input._width == input._height);

  const int stride = 2;
  const int size   = 2;
  int out_width  = 1 + ( input._width  - ( size-1 ) - 1 ) / stride;
  int out_height = 1 + ( input._height - ( size-1 ) - 1 ) / stride;

  Tensor<float> output(input._num_images, out_width, out_height, input._channels);

  // launch 1 x block per image, 1 y block per channel
  dim3 blocks(input._num_images, input._channels, 1);
  // hardcoding knowledge that the input is smaller than this
  dim3 threads(16,16,1);
  Kernels::MaxPool2D<<<blocks, threads>>>(input, output);

  cudaDeviceSynchronize();
  return output;
}


template<>
Tensor<float> MaxPool2DLoss(Tensor<float>& input, Tensor<float>& out_loss) {
  Tensor<float> passback = input.Like();

  // call the kernel
  dim3 blocks(input._num_images, input._channels, 1);
  dim3 threads(32,32,1);
  Kernels::MaxPool2DLoss<<<blocks, threads>>>( input, out_loss, passback );
  cudaDeviceSynchronize();

  return passback;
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


// for now, drop the return stuff. We just need to calculate the gradients first
template<>
Tensor<float> Convolution2D<float>::Backward(Tensor<float>& input, Tensor<float>& output_deriv) {
  assert(input._num_images == output_deriv._num_images);
  assert(input._channels == _in_channels);
  assert(_stride == 1);

  Convolution2D<float> dW(_in_channels, _out_channels, _size, false);

  dim3 blocks(_out_channels, _in_channels, 1);
  dim3 threads(32,1,1);
  Kernels::Convolution2DGradient<<<blocks, threads>>>( input, output_deriv, dW );
  cudaDeviceSynchronize();

  dW.CopyToHost();
  (void)dW;

  /*+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
  /*                       full conv for the return tensor                               */
  /*+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/

  Tensor<float> passback = input.Like();
  output_deriv.Pad( _size-1 );

  dim3 blocks2(input._num_images, this->_in_channels, 1);
  dim3 threads2(32,32,1);
  Kernels::Convolution2DBackprop<<<blocks2, threads2>>>( output_deriv, passback, *this );
  cudaDeviceSynchronize();

  dW.Clear();
  return passback;
}

