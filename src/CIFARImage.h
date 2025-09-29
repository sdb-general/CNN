#pragma once
#include <stdint.h>
#include "Tensor.h"

namespace CIFAR {
  enum class Label {airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck};
  struct     Image;
  bool ReadFromFile(char* filename, Image& images);
} // namespace CIFAR

struct CIFAR::Image {
  Label*   label;
  char*    r;
  char*    g;
  char*    b;
  uint32_t size;

  Image(uint32_t size);
  ~Image();

  Image(const Image&) = delete; // no copies
  Image& operator=(const Image&) = delete; // no copies
  Image(Image&& other);
  Image& operator=(Image&&);
};

