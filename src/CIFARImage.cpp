#include "CIFARImage.h"
#include <cstdio>
#include <iostream>

// Contstructor which allocates storage
CIFAR::Image::Image(bool alloc) {
  // make space for 3 kB
  red   = new char[3 *1024];
  green = red + 1024;
  blue  = red + 2 * 1024;
}

CIFAR::Image::Image(Image&& other) :
  red(other.red), green(other.green), blue(other.blue)
{
  other.red = other.green = other.blue = nullptr;
}

CIFAR::Image& CIFAR::Image::operator=(Image&& other) {
  if (this != &other) {
    delete[] red;
    red   = other.red;
    green = other.green;
    blue  = other.blue;

    other.red = other.green = other.blue = nullptr;
  }
  return *this;
}

// Destructor that deallocates
CIFAR::Image::~Image() {
  delete[] red;
}

// Bool indicates success
bool CIFAR::ReadFromFile(char* filename, std::vector<Image>& images) {
  FILE* fp = std::fopen(filename, "rb");

  if (!fp) {
    std::cout << "Could not open file " << filename << "\n";
    return false;
  }

  char c;

  while (true) {
    Image next;

    // Read the label
    if (std::fread(&next.label, 1, 1, fp) != 1)
      break; // EOF or read error

    // Read red channel
    if (std::fread(next.red, 1, 1024, fp) != 1024)
      break;

    // Read green channel
    if (std::fread(next.green, 1, 1024, fp) != 1024)
      break;

    // Read blue channel
    if (std::fread(next.blue, 1, 1024, fp) != 1024)
      break;

    images.push_back(std::move(next));
  }

  return true;
}
