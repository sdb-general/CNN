#include "Pool.h"
#include "Tensor.h"
#include "TensorGEMM.h"

namespace Kernels {

// This one does not work for overlapping windows, since the losses
// get overwritten incorrectly
__global__ void
MaxPool2D(Tensor input, Tensor output) {
  // x block for each image
  // y block for each channel
  const float* src = input.channelStart(blockIdx.x, blockIdx.y);
  float*       dst = output.channelStart(blockIdx.x, blockIdx.y);

  const int in_stride  = input._pad  ? input._width_padding  : input._width;
  const int out_stride = output._pad ? output._width_padding : output._width;

  for (int i = threadIdx.x; i < output._width * output._height; i += blockDim.x) {
    const int out_y = i / output._width;
    const int out_x = i % output._width;

    const float* window = src + 2 * out_y * in_stride + 2 * out_x;

    float m = window[0];
    for (int dy = 0; dy < 3; dy++)
      for (int dx = 0; dx < 3; dx++)
        m = max(m, window[dy * in_stride + dx]);

    dst[out_y * out_stride + out_x] = m;
  }
}

// Training forward pass. As well as the max, record for every output pixel
// the index (within its input channel) of the input pixel that won the
// window. The index is stored as a float in an output-shaped Tensor; this is
// exact because channel sizes are far below 2^24 (asserted on the host).
//
// Keeping one index per *output* pixel (rather than a 0/1 mask over the
// input) preserves which window each winner belongs to, which is what makes
// overlapping windows work in the backward pass.
__global__ void
MaxPool2D(Tensor input, Tensor output, Tensor argmaxes, int size, int stride) {
  // x block for each image
  // y block for each channel
  const float* src = input.channelStart(blockIdx.x, blockIdx.y);
  float*       dst = output.channelStart(blockIdx.x, blockIdx.y);
  float*       arg = argmaxes.channelStart(blockIdx.x, blockIdx.y);

  for (int i = threadIdx.x; i < output._width * output._height; i += blockDim.x) {
    const int out_y = i / output._width;
    const int out_x = i % output._width;

    // index of the top-left of this output pixel's window
    const int start = stride * out_y * input._width + stride * out_x;

    float m   = src[start];
    int   idx = start;
    for (int dy = 0; dy < size; dy++) {
      for (int dx = 0; dx < size; dx++) {
        const int j = start + dy * input._width + dx;
        // strict > so that on ties the first (top-left-most) pixel wins
        if (src[j] > m) {
          m   = src[j];
          idx = j;
        }
      }
    }

    dst[i] = m;
    arg[i] = static_cast<float>(idx);
  }
}

// Backward pass. Each output pixel sends its loss to the single input pixel
// that won its window. Windows overlap, so an input pixel can win (and hence
// receive loss from) up to 4 windows: accumulate with atomicAdd.
// pass_back must be zeroed before launch.
__global__ void
MaxPool2DLoss(Tensor output_losses, Tensor argmaxes, Tensor pass_back) {
  // x block for each image
  // y block for each channel
  const float* loss = output_losses.channelStart(blockIdx.x, blockIdx.y);
  const float* arg  = argmaxes.channelStart(blockIdx.x, blockIdx.y);
  float*       dst  = pass_back.channelStart(blockIdx.x, blockIdx.y);

  for (int i = threadIdx.x; i < output_losses._width * output_losses._height; i += blockDim.x)
    atomicAdd(&dst[static_cast<int>(arg[i])], loss[i]);
}

// Aim is to write 4*4 pixels to the output
// Launch with 8 warps
// Beware: hardcoded stride of 2 and pool size of 3
//
// StoreArgmax = true is the training version: as well as the max, it writes
// the index (within its input image) of the input pixel that won each window
// into argmax, which has exactly the same layout as out. Padded output pixels
// get an index of -1 so the backward pass knows to skip them.
// StoreArgmax = false is inference only, and argmax may be nullptr.
template <bool StoreArgmax>
__global__ void
MaxPool2DGEMM(const float* __restrict__ in, float* __restrict__ out, float* __restrict__ argmax,
  int in_w, int image_size_in,
  int out_w, int image_size_out, int num_images) {
  const int tile_size = 4; // we want to write 4*4 pixels to the output

  // we use these to get the distance between channels in
  // the input/output tensors
  const int ld_in  = image_size_in  * num_images;
  const int ld_out = image_size_out * num_images;

  // output col. each thread writes 4 pixels to the output, so calculate global
  // x thread and move along 4 pixels per thread.
  const int out_col = ( blockIdx.x * blockDim.x + threadIdx.x ) * tile_size;
  // ditto output row
  const int out_row = ( blockIdx.y * blockDim.y + threadIdx.y ) * tile_size;

  // identify image. divide output row by total output image size
  const int image = out_col / image_size_out;
  // similar for col
  const int pixel = out_col % image_size_out;

  // pre-compute whether we have landed in the padded region of the tensor.
  // note that it is a flat array: the geometry is the same as we move down
  // (i.e.) cover the subsequent channels. Remember: subsequent rows in this
  // tensor store the subsequent channels.
  int offset[tile_size]; bool valid[tile_size];
  // c stands for tile col
  for (int c=0; c<tile_size; c++) {
    // images are padded to have lengths divisible by 4; check we are not
    // within the trailing region
    valid[c] = pixel + c < out_w * out_w;

    const int p = valid[c] ? pixel + c : 0;

    // offset[c] now contains the start of c's 3*3 window.
    // if we are looking at a legit pixel (i.e. not padding)
    // then the value is nonzero
    //
    // The arthimetic is as follows: 2*(p/out_w) gives the
    // row we want to start from (note hardcoded stride of 2).
    // We are dividing because we wanna see how many lots of
    // out_w we've already moved along. Then the row calculation
    // is analagous: we do % beause we want to see where we are
    // within the out_w
    offset[c] = 2*(p / out_w) * in_w + 2 * ( p % out_w );
  }

  // r: loop over each row of the output tile. handle one
  // channel at a time. That's why we move down a whole row
  // each time.
  for (int r=0; r<tile_size; r++) {
    // start of current channel in current image
    const float* src = in + (out_row + r) * ld_in + image * image_size_in;
    float results[tile_size]; // array to store the results for one row
    float indices[tile_size]; // ditto the argmaxes (only used if StoreArgmax)
    for (int c=0; c<tile_size; c++) {
      float m   = src[offset[c]];
      int   idx = offset[c];

      for (int dy=0; dy<3; dy++) {
        for (int dx=0; dx<3; dx++) {
          const int j = offset[c] + dy * in_w + dx;
          // strict > so that on ties the first (top-left-most) pixel wins
          if (src[j] > m) {
            m   = src[j];
            idx = j;
          }
        }
      }

      // store result
      results[c] = valid[c] ? m : 0.0f;
      indices[c] = valid[c] ? static_cast<float>(idx) : -1.0f;
    }

    // before we move onto next output row, write out results
    // ld_out is the length of a row in the output tensor, i.e.
    // all of the images of one channel.
    const int o = (out_row + r) * ld_out + out_col;
    *reinterpret_cast<float4*>( out + o ) =
      make_float4(results[0], results[1], results[2], results[3]);

    // argmax has the same layout as out, so it goes at the same place
    if (StoreArgmax)
      *reinterpret_cast<float4*>( argmax + o ) =
        make_float4(indices[0], indices[1], indices[2], indices[3]);
  }
}

// Backward pass for MaxPool2DGEMM. Each thread handles the same 4*4 output
// tile as the forward kernel (4 channel rows * 4 pixel cols), and sends each
// output loss to the input pixel that won its window. Windows overlap, so an
// input pixel can receive loss from up to 4 windows: accumulate with
// atomicAdd. The scatter stays within one channel row of one image.
// dX must be zeroed before launch.
__global__ void
MaxPool2DLossGEMM(const float* __restrict__ dY, const float* __restrict__ argmax, float* __restrict__ dX,
  int image_size_in, int image_size_out, int num_images, int channels) {
  const int tile_size = 4;

  // distance between channels (rows) in the input/output tensors
  const int ld_in  = image_size_in  * num_images;
  const int ld_out = image_size_out * num_images;

  // same tile geometry as the forward pass
  const int out_col = ( blockIdx.x * blockDim.x + threadIdx.x ) * tile_size;
  const int out_row = ( blockIdx.y * blockDim.y + threadIdx.y ) * tile_size;
  const int image   = out_col / image_size_out;

  for (int r=0; r<tile_size; r++) {
    // the grid covers channels padded to 32: skip the padded rows so that
    // dX's padding stays zero whatever is in dY's padding
    if (out_row + r >= channels) return;

    const int o = (out_row + r) * ld_out + out_col;
    const float4 loss = *reinterpret_cast<const float4*>( dY     + o );
    const float4 idx  = *reinterpret_cast<const float4*>( argmax + o );

    // start of current channel in current image of dX
    float* dst = dX + (out_row + r) * ld_in + image * image_size_in;

    // padded output pixels have index -1
    if (idx.x >= 0.0f) atomicAdd(dst + static_cast<int>(idx.x), loss.x);
    if (idx.y >= 0.0f) atomicAdd(dst + static_cast<int>(idx.y), loss.y);
    if (idx.z >= 0.0f) atomicAdd(dst + static_cast<int>(idx.z), loss.z);
    if (idx.w >= 0.0f) atomicAdd(dst + static_cast<int>(idx.w), loss.w);
  }
}

} // namespace Kernels

Tensor MaxPool2D(Tensor& input) {
  const int stride = 2;
  const int size   = 3;

  assert(input._width == input._height);
  assert(input._width >= size);

  int out_width  = 1 + ( input._width  - ( size-1 ) - 1 ) / stride;
  int out_height = 1 + ( input._height - ( size-1 ) - 1 ) / stride;

  Tensor output(input._num_images, out_width, out_height, input._channels, true, input._pad, input._pad_size);

  // launch 1 x block per image, 1 y block per channel
  dim3 blocks(input._num_images, input._channels, 1);
  dim3 threads(256,1,1);
  Kernels::MaxPool2D<<<blocks, threads>>>(input, output);

  cudaDeviceSynchronize();
  return output;
}

Tensor MaxPool2D(Tensor& input, Tensor& argmaxes) {
  assert(input._width == input._height);
  assert(input._width >= kPoolSize);
  // the kernels index rows with _width, not _width_padding
  assert(!input._pad);

  const int out_width  = MaxPool2DOutSize(input._width);
  const int out_height = MaxPool2DOutSize(input._height);

  // one argmax per output pixel
  assert(!argmaxes._pad);
  assert(argmaxes._num_images == input._num_images);
  assert(argmaxes._channels   == input._channels);
  assert(argmaxes._width == out_width && argmaxes._height == out_height);
  // indices are stored as floats, which are exact up to 2^24
  assert(input._width * input._height < (1 << 24));

  Tensor output(input._num_images, out_width, out_height, input._channels, true, false);

  // launch 1 x block per image, 1 y block per channel
  dim3 blocks(input._num_images, input._channels, 1);
  dim3 threads(256,1,1);
  Kernels::MaxPool2D<<<blocks, threads>>>(input, output, argmaxes, kPoolSize, kPoolStride);

  cudaDeviceSynchronize();
  return output;
}

Tensor MaxPool2DLoss(Tensor& input, Tensor& out_loss, Tensor& argmaxes) {
  assert(!input._pad && !out_loss._pad && !argmaxes._pad);
  assert(out_loss._num_images == input._num_images && out_loss._channels == input._channels);
  assert(out_loss._width  == MaxPool2DOutSize(input._width));
  assert(out_loss._height == MaxPool2DOutSize(input._height));
  assert(argmaxes._num_images == out_loss._num_images && argmaxes._channels == out_loss._channels);
  assert(argmaxes._width == out_loss._width && argmaxes._height == out_loss._height);

  // the kernel accumulates into passback, so it must start at zero
  Tensor passback = input.Like();
  cudaMemset(passback._dev_data, 0, passback.totalSize() * sizeof(float));

  // launch 1 x block per image, 1 y block per channel
  dim3 blocks(input._num_images, input._channels, 1);
  dim3 threads(256,1,1);
  Kernels::MaxPool2DLoss<<<blocks, threads>>>(out_loss, argmaxes, passback);
  cudaDeviceSynchronize();

  return passback;
}


namespace {

// Shape checks shared by the TensorGEMM forward and backward passes.
// We only need it to be stride 2 and size 3
void AssertPoolShapesGEMM(const TensorGEMM& input, const TensorGEMM& output) {
  const int size   = 3;
  const int stride = 2;

  // Buffers exist and are separate (the kernels use __restrict__)
  assert(input._dev_data && output._dev_data);
  assert(input._dev_data != output._dev_data);

  // Pooling only changes the spatial size
  assert(input._num_images == output._num_images);
  assert(input._channels   == output._channels);

  // The window fits, and the caller sized the output correctly
  assert(input._width >= size);
  assert(output._width == 1 + (input._width - size) / stride);

  // Output is a whole number of 128-column tiles
  assert((output._image_size * output._num_images) % 128 == 0);
}

// each thread writes 4*4 pixels to the output. we launch with
// 32,8,1 as is my style.
// the width of the tensor is output._image_size * output._num_images,
// and since each x thread is writing 128 images back, we divide by 128 (32*4=128)
//
// The height of the tensor is the number of channels, and this time
// each of the y threads are writing 8*4 = 32 threads
dim3 PoolBlocksGEMM(const TensorGEMM& output) {
  return dim3(output._image_size * output._num_images / 128,
    PadToBoundary(output._channels,32)/32,
    1
  );
}

} // namespace

void MaxPool2D(TensorGEMM& input, TensorGEMM& output) {
  AssertPoolShapesGEMM(input, output);

  dim3 blocks = PoolBlocksGEMM(output);
  dim3 threads(32,8,1);
  Kernels::MaxPool2DGEMM<false><<<blocks, threads>>>(
    input._dev_data,    // in
    output._dev_data,   // out
    nullptr,            // argmax (not stored)
    input._width,       // in_w
    input._image_size,  // image_size_in
    output._width,      // out_w
    output._image_size, // image_size_out
    input._num_images   // num_images
  );
  cudaDeviceSynchronize();
}

void MaxPool2D(TensorGEMM& input, TensorGEMM& output, TensorGEMM& argmax) {
  AssertPoolShapesGEMM(input, output);

  // argmax is laid out exactly like output
  assert(argmax._dev_data);
  assert(argmax._dev_data != input._dev_data && argmax._dev_data != output._dev_data);
  assert(argmax._num_images == output._num_images);
  assert(argmax._channels   == output._channels);
  assert(argmax._width      == output._width);

  dim3 blocks = PoolBlocksGEMM(output);
  dim3 threads(32,8,1);
  Kernels::MaxPool2DGEMM<true><<<blocks, threads>>>(
    input._dev_data,    // in
    output._dev_data,   // out
    argmax._dev_data,   // argmax
    input._width,       // in_w
    input._image_size,  // image_size_in
    output._width,      // out_w
    output._image_size, // image_size_out
    input._num_images   // num_images
  );
  cudaDeviceSynchronize();
}

void MaxPool2DLoss(TensorGEMM& dY, TensorGEMM& argmax, TensorGEMM& dX) {
  // dX is shaped like the forward input, dY and argmax like the forward output
  AssertPoolShapesGEMM(dX, dY);
  assert(argmax._dev_data);
  assert(argmax._dev_data != dX._dev_data && argmax._dev_data != dY._dev_data);
  assert(argmax._num_images == dY._num_images);
  assert(argmax._channels   == dY._channels);
  assert(argmax._width      == dY._width);

  // the kernel accumulates into dX, so it must start at zero
  cudaMemset(dX._dev_data, 0, dX.totalSize() * sizeof(float));

  dim3 blocks = PoolBlocksGEMM(dY);
  dim3 threads(32,8,1);
  Kernels::MaxPool2DLossGEMM<<<blocks, threads>>>(
    dY._dev_data,       // dY
    argmax._dev_data,   // argmax
    dX._dev_data,       // dX
    dX._image_size,     // image_size_in
    dY._image_size,     // image_size_out
    dY._num_images,     // num_images
    dY._channels        // channels
  );
  cudaDeviceSynchronize();
}
