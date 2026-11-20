#pragma once


// forward declaration
struct Tensor;
struct TensorGEMM;

/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
/*                                         maxpool                                                */
/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/

// Window size and stride used by the (non-gemm) Tensor max pool overloads
constexpr int kPoolSize   = 3;
constexpr int kPoolStride = 2;

// Spatial size of the max pool output for a given input width/height
constexpr int MaxPool2DOutSize(int in) { return 1 + (in - kPoolSize) / kPoolStride; }

Tensor MaxPool2D(Tensor& input); // normal overload without holding the argmaxes

// Training overload. argmax must be shaped like the output, i.e.
// (num_images, MaxPool2DOutSize(w), MaxPool2DOutSize(h), channels), unpadded.
// For every output pixel it stores the index (within its input channel) of
// the input pixel that won that pixel's window.
Tensor MaxPool2D(Tensor& input, Tensor& argmax);

// Don't cache the argmaxes, but just pass on to the next layer
void MaxPool2D(TensorGEMM& input, TensorGEMM& output);

// Training overload. argmax must be a TensorGEMM shaped like output. For
// every output pixel it stores the index (within its input image) of the
// input pixel that won that pixel's window, or -1 for padded pixels.
void MaxPool2D(TensorGEMM& input, TensorGEMM& output, TensorGEMM& argmax);

// Backward pass. input is the original forward input (used for its shape);
// out_loss and argmaxes are output-shaped.
Tensor MaxPool2DLoss(Tensor& input, Tensor& out_loss, Tensor& argmaxes);

// Backward pass. dY and argmax are shaped like the forward output; dX is
// shaped like the forward input and is overwritten.
void MaxPool2DLoss(TensorGEMM& dY, TensorGEMM& argmax, TensorGEMM& dX);
