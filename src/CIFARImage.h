#pragma once
#include <stdint.h>

namespace CIFAR {
  enum class Label {airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck};
  struct     Image;
  bool ReadFromFile(char* filename, Image& images);
} // namespace CIFAR

struct CIFAR::Image {
  char*    label;
  char*    data;
  float*   f_data = nullptr;
  float*   f_labels = nullptr;
  int _size;

  Image(int size);
  ~Image();

  Image(const Image&) = delete; // no copies
  Image& operator=(const Image&) = delete; // no copies
  Image(Image&& other);
  Image& operator=(Image&&);

  void ConvertToFloat();
};

