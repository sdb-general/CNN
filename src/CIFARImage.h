#pragma once
#include <vector>

namespace CIFAR {
  enum class Label {airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck};
  struct     Image;
  bool ReadFromFile(char* filename, std::vector<Image>& images);
} // namespace CIFAR

struct CIFAR::Image {
  Label label;
  char* red;
  char* green;
  char* blue;

  Image(bool alloc=true);
  ~Image();

  Image(const Image&) = delete; // no copies
  Image& operator=(const Image&) = delete; // no copies
  Image(Image&& other);
  Image& operator=(Image&&);
};

