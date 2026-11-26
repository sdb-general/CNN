#pragma once

void SGDMomentumUpdate(
  float* w,
  const float* g,
  float* v,
  unsigned n,
  float lr,
  float momentum,
  float weight_decay
);
