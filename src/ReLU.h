#pragma once

// forward declaration
struct Tensor;
struct TensorGEMM;

void ReLU(TensorGEMM&);
void ReLU(Tensor&);
void ReLUBackward(const TensorGEMM& output, TensorGEMM& output_deriv);
