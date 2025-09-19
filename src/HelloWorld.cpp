#include "HelloWorld.h"
#include <iostream>
#include <cuda.h>
#include <cuda_runtime_api.h>

void HelloWorld() {
  std::cout << "Hello World\n";
  cudaDeviceProp prop;
  cudaGetDeviceProperties( &prop, 0 );

  std::cout << "Device 0 is " << prop.name << " with arch " << prop.major << "." << prop.minor << "\n";
}
