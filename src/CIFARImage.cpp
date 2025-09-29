#include "CIFARImage.h"
#include <cstdio>
#include <iostream>

// Contstructor which allocates storage
CIFAR::Image::Image(uint32_t size) {
  label = new Label[size];
  r     = new char[size * 1024];
  g     = new char[size * 1024];
  b     = new char[size * 1024];
}

CIFAR::Image::Image(Image&& other) :
  r(other.r), g(other.g), b(other.b)
{
  other.r = other.g = other.b = nullptr;
}

CIFAR::Image& CIFAR::Image::operator=(Image&& other) {
  if (this != &other) {
    delete[] r;
    delete[] g;
    delete[] b;
    r = other.r;
    g = other.g;
    b = other.b;

    other.r = other.g = other.b = nullptr;
  }
  return *this;
}

// Destructor that deallocates
CIFAR::Image::~Image() {
  delete[] r;
  delete[] g;
  delete[] b;
  delete[] label;
}

// Bool indicates success
bool CIFAR::ReadFromFile(char* filename, Image& images) {
  FILE* fp = std::fopen(filename, "rb");

  if (!fp) {
    std::cout << "Could not open file " << filename << "\n";
    return false;
  }

  char c;
  int i = 0;

  while (true) {
    // Read the label
    if (std::fread((images.label + i), 1, 1, fp) != 1)
      break; // EOF or read error

    // Read r channel
    if (std::fread((images.r + i*1024), 1, 1024, fp) != 1024)
      break;

    // Read g channel
    if (std::fread((images.g + i*1024), 1, 1024, fp) != 1024)
      break;

    // Read b channel
    if (std::fread((images.b + i*1024), 1, 1024, fp) != 1024)
      break;

    i++;
  }
  return true;
}
