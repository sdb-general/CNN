
#include <benchmark/benchmark.h>
#include "Tensor.h"
#include "Utils.h"
#include "Linear.h"

static void BM_MatVecCublas(benchmark::State& state) {
  Tensor<float> input(15, 12*32, 1, 1, true, false);
  Utils::RandomFill( input._dev_data, input.totalSize() );
  
  Tensor<float> output(15, 5*32, 1, 1, true, false);
  Utils::RandomFill( output._dev_data, output.totalSize() );

  Linear2D<float> linear(12*32, 5*32);
  linear.RandomFill();

  for (auto _ : state) {
    linear(input, output);
  }

  input.Clear();
  linear.Clear();
  output.Clear();
}
static void BM_MatVec(benchmark::State& state) {
  Tensor<float> input(15, 12*32, 1, 1, true, false);
  Utils::RandomFill( input._dev_data, input.totalSize() );
  
  Tensor<float> output(15, 5*32, 1, 1, true, false);
  Utils::RandomFill( output._dev_data, output.totalSize() );

  Linear2D<float> linear(12*32, 5*32);
  linear.RandomFill();

  for (auto _ : state) {
    linear.FastMatVec(input, output);
  }

  input.Clear();
  linear.Clear();
  output.Clear();
}

int main (int argc, char **argv) {
  benchmark::Initialize(&argc, argv);

  BENCHMARK(BM_MatVecCublas);
  BENCHMARK(BM_MatVec);
  benchmark::RunSpecifiedBenchmarks();
}