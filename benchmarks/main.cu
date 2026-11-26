#include "AlexNet.h"

#include <benchmark/benchmark.h>
#include <cuda_runtime.h>

/*
  AlexNet::Forward() at a range of batch sizes.

  Timed with CUDA events around each Forward() (UseManualTime), so the number is the GPU
  timeline from the first kernel to the last, including the gaps between launches.
  Weights, biases and input are all left at zero: no kernel's cost depends on the values.
*/
static void BM_AlexNetForward(benchmark::State& state) {
  const unsigned batch_size = static_cast<unsigned>(state.range(0));
  AlexNet net(batch_size);

  // warm-up: the first launch of each kernel pays for module loading and cuBLAS setup
  net.Forward();
  cudaDeviceSynchronize();

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  for (auto _ : state) {
    cudaEventRecord(start);
    net.Forward();
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    state.SetIterationTime(ms / 1000.0);   // seconds
  }

  state.SetItemsProcessed(state.iterations() * batch_size);   // reported as images/s
  state.counters["batch"] = batch_size;

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
}

BENCHMARK(BM_AlexNetForward)
  ->Arg(64)->Arg(128)->Arg(256)->Arg(512)
  ->UseManualTime()
  ->Unit(benchmark::kMillisecond);

BENCHMARK_MAIN();
