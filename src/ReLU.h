#pragma once

// forward declaration
template <typename dtype>
struct Tensor;

// take a tensor by reference and return it too
template <typename dtype>
Tensor<dtype>& ReLU(Tensor<dtype>&);
