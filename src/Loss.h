#pragma once

// forward declaration
struct Tensor;

float MSELoss(const Tensor&, const Tensor&);
Tensor MSELossDeriv(const Tensor&, const Tensor&);
void ReLULoss(Tensor&, Tensor&);
