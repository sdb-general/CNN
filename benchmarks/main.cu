#include "AlexNet.h"

#include <benchmark/benchmark.h>
#include <cuda_runtime.h>

#include <vector>

/*
  AlexNet::Forward() and AlexNet::Backward() at a range of batch sizes.

  Timed with CUDA events around each call (UseManualTime), so the number is the GPU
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

/*
  Backward() on its own. One Forward() and one Loss() before the timed loop fill every
  activation, every pool argmax and _dy8; then only Backward() is timed.

  The gradients accumulate across iterations because nothing zeroes them, but no kernel's
  cost depends on the values, so the timing isn't affected.
*/
static void BM_AlexNetBackward(benchmark::State& state) {
  const unsigned batch_size = static_cast<unsigned>(state.range(0));
  AlexNet net(batch_size);

  // any valid class index will do: the cost doesn't depend on which
  std::vector<int> labels(batch_size);
  for (unsigned i = 0; i < batch_size; i++) labels[i] = static_cast<int>(i % 1000);

  // populate the activations, argmaxes and _dy8 once
  net.Forward();
  net.Loss(labels.data());

  // warm-up: the first launch of each backward kernel pays for module loading
  net.Backward();
  cudaDeviceSynchronize();

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  for (auto _ : state) {
    cudaEventRecord(start);
    net.Backward();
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

BENCHMARK(BM_AlexNetBackward)
  ->Arg(64)->Arg(128)->Arg(256)->Arg(512)
  ->UseManualTime()
  ->Unit(benchmark::kMillisecond);

BENCHMARK_MAIN();
