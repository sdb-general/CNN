#pragma once


// forward declaration
struct Tensor;

/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
/*                                         maxpool                                                */
/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/

Tensor MaxPool2D(Tensor& input); // normal overload without holding the argmaxes
Tensor MaxPool2D(Tensor& input, Tensor& argmax);

Tensor MaxPool2DLoss(Tensor& input, Tensor& out_loss, Tensor& argmaxes);
