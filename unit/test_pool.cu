#include "Reference.h"
#include "Pool.h"

/*
  The TensorGEMM max pool (3x3, stride 2) against PyTorch's max_pool2d, on conv1's output y1:
  128 channels, 40 x 40 -> 19 x 19 (361 real pixels in 364-wide slots).

  The script pools the float32 values we read, so every max is exact and every tie (relu leaves
  plenty of zeros) is the same on both sides: both kernels keep the first, top-left-most, pixel.
  So the forward pass and the indices are compared exactly. PyTorch's indices are flat
  (row * 40 + col) within one input image, which is exactly what our argmax holds.
*/

using namespace ref;

namespace {

// a TensorGEMM holding the named [N, C, H, W] reference tensor
struct RefTensor : Scoped<TensorGEMM> {
  RefTensor(const char* name, int channels, int width) : Scoped<TensorGEMM>(batch_size, width, channels) {
    Upload(*this, Load(name, ActivationSize(channels, width)));
  }
};

constexpr size_t pool_size = ActivationSize(mid_channels, pool_width);

std::vector<float> LoadPoolIndices() {
  const std::vector<int> idx = Load<int>("pidx", pool_size);
  return std::vector<float>(idx.begin(), idx.end());   // the argmax tensor holds floats
}

constexpr float kExact = 0.0f;

} // namespace

// the padded output slots must come out zero, so the output starts full of junk
TEST(MaxPool, Forward) {
  REQUIRE_REFERENCE("y1", "p");
  RefTensor y1("y1", mid_channels, conv1_width);
  Scoped<TensorGEMM> p(batch_size, pool_width, mid_channels);
  Fill(p, 1.0f);

  MaxPool2D(y1, p);

  EXPECT_TRUE(Near(Download(p), Load("p", pool_size), kExact));
  EXPECT_TRUE(PaddingIsZero(p));
}

TEST(MaxPool, ForwardWithArgmax) {
  REQUIRE_REFERENCE("y1", "p", "pidx");
  RefTensor y1("y1", mid_channels, conv1_width);
  Scoped<TensorGEMM> p     (batch_size, pool_width, mid_channels);
  Scoped<TensorGEMM> argmax(batch_size, pool_width, mid_channels);

  MaxPool2D(y1, p, argmax);

  EXPECT_TRUE(Near(Download(p), Load("p", pool_size), kExact)) << "output";
  EXPECT_TRUE(Near(Download(argmax), LoadPoolIndices(), kExact)) << "argmax";
}

// fed PyTorch's own indices (padded slots -1, which the kernel skips), so this checks the
// scatter on its own. Overlapping windows are summed with atomicAdd, so not exact
TEST(MaxPool, Backward) {
  REQUIRE_REFERENCE("dP", "pidx", "dPX");
  RefTensor dP("dP", mid_channels, pool_width);
  Scoped<TensorGEMM> argmax(batch_size, pool_width, mid_channels);
  Upload(argmax, LoadPoolIndices(), /*pad=*/-1.0f);
  Scoped<TensorGEMM> dX(batch_size, conv1_width, mid_channels);
  Fill(dX, 1.0f);   // MaxPool2DLoss clears it first

  MaxPool2DLoss(dP, argmax, dX);

  EXPECT_TRUE(Near(Download(dX), Load("dPX", ActivationSize(mid_channels, conv1_width))));
  EXPECT_TRUE(PaddingIsZero(dX));
}
