#pragma once

// forward declaration
struct Tensor;
struct TensorGEMM;

float MSELoss(const Tensor&, const Tensor&);
Tensor MSELossDeriv(const Tensor&, const Tensor&);
void MSELossDeriv(const TensorGEMM&, const TensorGEMM&, TensorGEMM&);
TensorGEMM MSELossDeriv(const TensorGEMM&, const TensorGEMM&);
void ReLULoss(const Tensor&, Tensor&);
