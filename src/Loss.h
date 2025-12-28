#pragma once

#include "Tensor.h"

float MSELoss(const Tensor<float>&, const Tensor<float>&);
Tensor<float> MSELossDeriv(const Tensor<float>&, const Tensor<float>&);
void ReLULoss(Tensor<float>&, Tensor<float>&);
