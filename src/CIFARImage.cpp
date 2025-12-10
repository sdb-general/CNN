#include "CIFARImage.h"
#include <cstdio>
#include <iostream>
#include <cstring>

// Contstructor which allocates storage
CIFAR::Image::Image(int size) {
  label = new char[size];
  data  = new char[3 * size * 1024];
  _size = size;
}

CIFAR::Image::Image(Image&& other) :
  data(other.data)
{
  other.data = nullptr;
}

CIFAR::Image& CIFAR::Image::operator=(Image&& other) {
  if (this != &other) {
    delete[] data;
    data = other.data;

    other.data = nullptr;
  }
  return *this;
}

// Destructor that deallocates
CIFAR::Image::~Image() {
  if (data)     delete[] data;
  if (f_data)   delete[] f_data;
  if (label)    delete[] label;
  if (f_labels) delete[] f_labels;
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
    if (std::fread((images.data + i*1024), 1, 1024, fp) != 1024)
      break;

    // Read g channel
    if (std::fread((images.data + i*1024), 1, 1024, fp) != 1024)
      break;

    // Read b channel
    if (std::fread((images.data + i*1024), 1, 1024, fp) != 1024)
      break;

    i++;
  }
  return true;
}

// Yes this is brutally slow. But we only have to do it once
// at start up
void CIFAR::Image::ConvertToFloat() {
  if (f_data)   delete[] f_data;
  if (f_labels) delete[] f_labels;
  
  f_data   = new float[3*_size*1024];
  f_labels = new float[10*_size];
  std::memset( f_labels, 0, 10*_size*sizeof(float) );

  for (size_t i=0; i<3*_size*1024; i++) f_data[i] = 2*(static_cast<float>(data[i]) / 255.) - 1.0;

  // same for labels - in each vector of 10, set exactly 1 entry to 1.0
  for (size_t i=0; i<_size; i++) {
    f_labels[
      10*i + static_cast<int>(label[i])
    ] = 1.0;
  }
}
