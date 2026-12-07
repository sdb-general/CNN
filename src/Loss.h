#pragma once

// forward declaration
struct Tensor;
struct TensorGEMM;

float MSELoss(const Tensor&, const Tensor&);
Tensor MSELossDeriv(const Tensor&, const Tensor&);
void MSELossDeriv(const TensorGEMM&, const TensorGEMM&, TensorGEMM&);
TensorGEMM MSELossDeriv(const TensorGEMM&, const TensorGEMM&);
void ReLULoss(const Tensor&, Tensor&);
// softmax + cross-entropy over the first num_classes features of each image, mean over the batch
void SoftmaxCrossEntropy(const TensorGEMM& logits, const int* dev_labels, int num_classes,
                         TensorGEMM& dlogits, float* dev_losses);
