#pragma once


// forward declaration
struct Tensor;
struct TensorGEMM;

/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
/*                                         maxpool                                                */
/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/

Tensor MaxPool2D(Tensor& input); // normal overload without holding the argmaxes
Tensor MaxPool2D(Tensor& input, Tensor& argmax);

// Don't cache the argmaxes, but just pass on to the next layer
void MaxPool2D(TensorGEMM& input, TensorGEMM& output);

Tensor MaxPool2DLoss(Tensor& input, Tensor& out_loss, Tensor& argmaxes);
