#pragma once

#include "ConvolutionGEMM.h"
#include "Linear.h"
#include "TensorGEMM.h"
#include "Utils.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

/*
  Shared helpers for the unit tests. Every test feeds a layer the inputs dumped by
  scripts/conv_reference.py and compares what comes out with PyTorch's results:

      python scripts/conv_reference.py          (from the repo root)

  The dump is read from $CNN_REFERENCE_DIR if it's set, otherwise from data/reference/conv in
  the repo (baked in by unit/CMakeLists.txt). A test whose files aren't there is skipped, not
  failed. A file of the wrong size (stale dump, or constants that don't match the script)
  throws, which fails the test.

  Each test is fed the reference's own activations and gradients rather than ones computed
  by another layer, so a failure points at exactly one step, and relu masks are identical on
  both sides (see examples/test_conv_reference.cu).
*/

#ifndef CNN_DEFAULT_REFERENCE_DIR
#define CNN_DEFAULT_REFERENCE_DIR "data/reference/conv"
#endif

namespace ref {

// must match the constants at the top of scripts/conv_reference.py
inline constexpr int batch_size   = 32;
inline constexpr int tensor_size  = 40;
inline constexpr int filter_size  = 5;
inline constexpr int in_channels  = 6;
inline constexpr int mid_channels = 128;
inline constexpr int out_channels = 128;
inline constexpr int stride1 = 1, padding1 = 2;   // 40 -> 40
inline constexpr int stride2 = 2, padding2 = 1;   // 40 -> 19

constexpr int ConvWidth(int w, int s, int p) { return 1 + (w + 2*p - filter_size) / s; }

inline constexpr int conv1_width = ConvWidth(tensor_size, stride1, padding1);   // 40
inline constexpr int conv2_width = ConvWidth(conv1_width, stride2, padding2);   // 19

// TensorGEMM is square-only, so the linear outputs are w x w 1-channel "images"
inline constexpr int lin1_out_width = 16;   // 256 features
inline constexpr int lin2_out_width = 7;    //  49 features, padded to 52
inline constexpr int lin1_out = lin1_out_width * lin1_out_width;
inline constexpr int lin2_out = lin2_out_width * lin2_out_width;

// 3x3 / stride 2 is hardcoded in src/Pool.cu
inline constexpr int pool_width = 1 + (conv1_width - 3) / 2;   // 19

inline constexpr float sgd_lr = 0.01f, sgd_momentum = 0.9f, sgd_weight_decay = 5e-4f;

// the reference is float64, so this measures only our own fp32 rounding. The K sums run
// to ~50k terms, so a few 1e-5 of the largest value is expected
inline constexpr float rel_tol = 1e-4f;

static_assert(batch_size % 32 == 0, "TensorGEMM requires this");
static_assert(conv1_width == tensor_size && conv2_width == 19 && pool_width == 19, "shapes changed: check the script");

// element counts of the reference tensors
constexpr size_t ActivationSize(int channels, int width) { return (size_t)batch_size * channels * width * width; }
constexpr size_t ConvWeightSize(int out, int in)         { return (size_t)out * in * filter_size * filter_size; }

/*------------------------------------------------------------------------------------------------*/
/*                                      finding the dump                                          */
/*------------------------------------------------------------------------------------------------*/

inline std::string Dir() {
  const char* env = std::getenv("CNN_REFERENCE_DIR");
  return (env && *env) ? std::string(env) : std::string(CNN_DEFAULT_REFERENCE_DIR);
}

inline std::string Path(const std::string& name) { return Dir() + "/" + name + ".bin"; }

// comma-separated list of the files that aren't there, empty if they all are
inline std::string Missing(std::initializer_list<const char*> names) {
  std::string missing;
  for (const char* name : names) {
    if (std::ifstream(Path(name), std::ios::binary)) continue;
    if (!missing.empty()) missing += ", ";
    missing += std::string(name) + ".bin";
  }
  return missing;
}

} // namespace ref

// First line of every test: skips it unless all the named reference files exist
#define REQUIRE_REFERENCE(...)                                                              \
  do {                                                                                      \
    const std::string missing_ = ::ref::Missing({__VA_ARGS__});                             \
    if (!missing_.empty())                                                                  \
      GTEST_SKIP() << "no reference data: missing " << missing_ << " in " << ::ref::Dir()   \
                   << " (run python scripts/conv_reference.py, or set CNN_REFERENCE_DIR)";  \
  } while (0)

namespace ref {

// reads exactly `count` values, and throws (failing the test) on a size mismatch
template <typename T = float>
std::vector<T> Load(const std::string& name, size_t count) {
  const std::string path = Path(name);
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("can't open " + path);

  const size_t bytes = (size_t)f.tellg();
  if (bytes != count * sizeof(T))
    throw std::runtime_error(path + ": expected " + std::to_string(count) + " values, file holds " +
                             std::to_string(bytes / sizeof(T)) +
                             " (stale data, or the constants don't match the script)");

  f.seekg(0);
  std::vector<T> v(count);
  f.read(reinterpret_cast<char*>(v.data()), bytes);
  return v;
}

/*------------------------------------------------------------------------------------------------*/
/*                                         ownership                                              */
/*------------------------------------------------------------------------------------------------*/

// TensorGEMM and the layers only free their device memory in Clear(). This calls it on scope
// exit, so a failed ASSERT or a throw doesn't leak into the next test
template <typename T>
struct Scoped : T {
  using T::T;
  Scoped(const Scoped&) = delete;
  Scoped& operator=(const Scoped&) = delete;
  ~Scoped() { this->Clear(); }
};

// a plain device array (labels, per-image losses)
template <typename T>
struct DeviceArray {
  T* ptr;
  size_t size;

  explicit DeviceArray(size_t n) : ptr(Utils::GetDeviceArray<T>(n)), size(n) {}
  explicit DeviceArray(const std::vector<T>& host) : DeviceArray(host.size()) {
    cudaMemcpy(ptr, host.data(), size * sizeof(T), cudaMemcpyHostToDevice);
  }
  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;
  ~DeviceArray() { cudaFree(ptr); }

  std::vector<T> Download() const {
    std::vector<T> h(size);
    cudaMemcpy(h.data(), ptr, size * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
  }
};

/*------------------------------------------------------------------------------------------------*/
/*                                   PyTorch <-> our layouts                                      */
/*------------------------------------------------------------------------------------------------*/

// [N, C, H, W] host data -> TensorGEMM (rows = channels, images side by side). Everything that
// isn't a real pixel (padded pixel slots, padded channel rows) is set to `pad`
inline void Upload(TensorGEMM& g, const std::vector<float>& nchw, float pad = 0.0f) {
  const size_t N = g._num_images, C = g._channels;
  const size_t P = (size_t)g._width * g._width, S = g.imageSize();
  if (nchw.size() != N * C * P) throw std::runtime_error("Upload: size doesn't match the TensorGEMM");

  std::vector<float> h(g.totalSize(), pad);
  for (size_t c=0; c<C; c++)
    for (size_t b=0; b<N; b++)
      for (size_t p=0; p<P; p++)
        h[ c*S*N + b*S + p ] = nchw[ (b*C + c)*P + p ];

  cudaMemcpy(g._dev_data, h.data(), h.size()*sizeof(float), cudaMemcpyHostToDevice);
}

// every element, padding included. For checking that a kernel overwrites the padding
inline void Fill(TensorGEMM& g, float value) {
  const std::vector<float> h(g.totalSize(), value);
  cudaMemcpy(g._dev_data, h.data(), h.size()*sizeof(float), cudaMemcpyHostToDevice);
}

// TensorGEMM -> [N, C, H, W] host data (real pixels only)
inline std::vector<float> Download(const TensorGEMM& g) {
  const size_t N = g._num_images, C = g._channels;
  const size_t P = (size_t)g._width * g._width, S = g.imageSize();

  std::vector<float> h(g.totalSize());
  cudaMemcpy(h.data(), g._dev_data, h.size()*sizeof(float), cudaMemcpyDeviceToHost);

  std::vector<float> nchw(N * C * P);
  for (size_t c=0; c<C; c++)
    for (size_t b=0; b<N; b++)
      for (size_t p=0; p<P; p++)
        nchw[ (b*C + c)*P + p ] = h[ c*S*N + b*S + p ];
  return nchw;
}

// the real values of a padded buffer, and whether every padded entry is exactly zero
struct Unpadded {
  std::vector<float> values;
  bool padding_zero;
};

// [out, in, kH, kW] host -> a _M x _K buffer in the conv's GEMM layout (its _dev_data or
// _gradient). Only the real block is written: the padding keeps what it held
inline void UploadConvMatrix(const Convolution2DGEMM& conv, float* dst, const std::vector<float>& w) {
  const size_t row = (size_t)conv._in_channels * conv._size * conv._size;
  if (w.size() != conv._out_channels * row) throw std::runtime_error("UploadConvMatrix: wrong size");
  cudaMemcpy2D(dst,      conv._K * sizeof(float),
               w.data(), row     * sizeof(float),
               row * sizeof(float), conv._out_channels,
               cudaMemcpyHostToDevice);
}

// new weights: InputGradient reads the shuffled copy, which only Step() rebuilds
inline void UploadConvWeights(Convolution2DGEMM& conv, const std::vector<float>& w) {
  UploadConvMatrix(conv, conv._dev_data, w);
  conv.ShuffleWeights();
}

// a _M x _K GEMM-layout buffer -> [out, in, kH, kW]
inline Unpadded DownloadConvMatrix(const Convolution2DGEMM& conv, const float* src) {
  const size_t row = (size_t)conv._in_channels * conv._size * conv._size;

  std::vector<float> g(conv.totalSize());
  cudaMemcpy(g.data(), src, g.size()*sizeof(float), cudaMemcpyDeviceToHost);

  Unpadded r{ std::vector<float>(conv._out_channels * row), true };
  for (size_t m=0; m<(size_t)conv._M; m++)
    for (size_t k=0; k<(size_t)conv._K; k++) {
      const float v = g[ m*conv._K + k ];
      if (m < (size_t)conv._out_channels and k < row) r.values[ m*row + k ] = v;
      else r.padding_zero &= (v == 0.0f);
    }
  return r;
}

// a Linear2D-layout buffer (its _dev_data or _gradient: _out_size rows of _ld, each
// _in_channels blocks of _in_stride, the first _in_pixels real) -> [out, in_channels*in_pixels]
inline Unpadded DownloadLinearMatrix(const Linear2D& lin, const float* src) {
  std::vector<float> g(lin.totalSizePadded());
  cudaMemcpy(g.data(), src, g.size()*sizeof(float), cudaMemcpyDeviceToHost);

  Unpadded r{ std::vector<float>(lin.totalSize()), true };
  for (size_t o=0; o<(size_t)lin._out_size; o++)
    for (size_t c=0; c<(size_t)lin._in_channels; c++)
      for (size_t p=0; p<(size_t)lin._in_stride; p++) {
        const float v = g[ o*lin._ld + c*lin._in_stride + p ];
        if (p < (size_t)lin._in_pixels) r.values[ o*lin._in_size + c*lin._in_pixels + p ] = v;
        else r.padding_zero &= (v == 0.0f);
      }
  return r;
}

// a bias (or bias gradient) of `real` entries padded to `padded`
inline Unpadded DownloadBias(const float* src, size_t real, size_t padded) {
  std::vector<float> g(padded);
  cudaMemcpy(g.data(), src, g.size()*sizeof(float), cudaMemcpyDeviceToHost);

  Unpadded r{ std::vector<float>(g.begin(), g.begin() + real), true };
  for (size_t i=real; i<padded; i++) r.padding_zero &= (g[i] == 0.0f);
  return r;
}

/*------------------------------------------------------------------------------------------------*/
/*                                        comparisons                                             */
/*------------------------------------------------------------------------------------------------*/

// max |actual - expected| <= tol * max |expected|. tol = 0 asks for an exact match
inline ::testing::AssertionResult Near(const std::vector<float>& actual, const std::vector<float>& expected,
                                       float tol = rel_tol) {
  if (actual.size() != expected.size())
    return ::testing::AssertionFailure() << "size " << actual.size() << ", expected " << expected.size();

  float max_ref = 0.0f, max_diff = 0.0f;
  size_t worst = 0;
  for (size_t i=0; i<actual.size(); i++) {
    const float d = std::fabs(actual[i] - expected[i]);
    if (std::isnan(d))
      return ::testing::AssertionFailure() << "NaN at index " << i << " (got " << actual[i]
                                           << ", expected " << expected[i] << ")";
    if (d > max_diff) { max_diff = d; worst = i; }
    max_ref = std::max(max_ref, std::fabs(expected[i]));
  }

  if (max_diff <= tol * max_ref) return ::testing::AssertionSuccess();
  return ::testing::AssertionFailure()
    << "max |diff| " << max_diff << " at index " << worst
    << " (got " << actual[worst] << ", expected " << expected[worst] << "), max |expected| "
    << max_ref << ", allowed " << tol * max_ref;
}

// every padded channel row and padded pixel slot of a TensorGEMM is exactly zero
inline ::testing::AssertionResult PaddingIsZero(const TensorGEMM& g) {
  std::vector<float> h(g.totalSize());
  cudaMemcpy(h.data(), g._dev_data, h.size()*sizeof(float), cudaMemcpyDeviceToHost);

  const size_t slot   = g.imageSize();
  const size_t pixels = (size_t)g._width * g._width;
  const size_t ld     = slot * g._num_images;

  size_t non_zero = 0, first = 0;
  for (size_t r=0; r<(size_t)g.rows(); r++)
    for (size_t col=0; col<ld; col++) {
      const bool real = r < (size_t)g._channels and (col % slot) < pixels;
      if (!real and h[ r*ld + col ] != 0.0f and non_zero++ == 0) first = r*ld + col;
    }

  if (non_zero == 0) return ::testing::AssertionSuccess();
  return ::testing::AssertionFailure() << non_zero << " non-zero padding values, first at flat index "
                                       << first << " (" << h[first] << ")";
}

} // namespace ref
