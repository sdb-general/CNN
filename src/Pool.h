#pragma once


// forward declaration
template <typename dtype>
struct Tensor;

/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
/*                                         maxpool                                                */
/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/

template <typename dtype>
Tensor<dtype> MaxPool2D(Tensor<dtype>&);

template <typename dtype>
Tensor<dtype> MaxPool2DLoss(Tensor<dtype>& input, Tensor<dtype>& out_loss);
