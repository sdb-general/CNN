#pragma once

// forward declaration
template <typename dtype>
struct Tensor;

float MSELoss(const Tensor<float>&, const Tensor<float>&);
Tensor<float> MSELossDeriv(const Tensor<float>&, const Tensor<float>&);
void ReLULoss(Tensor<float>&, Tensor<float>&);
