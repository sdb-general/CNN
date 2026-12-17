#include "Reference.h"
#include "ReLU.h"

/*
  ReLU and ReLUBackward on TensorGEMMs against PyTorch's relu. Both are exact in any precision
  (a max, or a mask), so they're compared exactly:
    forward:   conv1's pre-activation a1 -> y1
    backward:  dY masked by the layer's post-relu output, for conv1 (40 x 40, no padded pixel
               slots) and conv2 (19 x 19, 361 real pixels in 364-wide slots)
*/

using namespace ref;

namespace {

// a TensorGEMM holding the named [N, C, H, W] reference tensor
struct RefTensor : Scoped<TensorGEMM> {
  RefTensor(const char* name, int channels, int width) : Scoped<TensorGEMM>(batch_size, width, channels) {
    Upload(*this, Load(name, ActivationSize(channels, width)));
  }
};

std::vector<float> LoadActivation(const char* name, int channels, int width) {
  return Load(name, ActivationSize(channels, width));
}

constexpr float kExact = 0.0f;

} // namespace

TEST(ReLU, Forward) {
  REQUIRE_REFERENCE("a1", "y1");
  RefTensor t("a1", mid_channels, conv1_width);

  ReLU(t);   // in place

  EXPECT_TRUE(Near(Download(t), LoadActivation("y1", mid_channels, conv1_width), kExact));
  EXPECT_TRUE(PaddingIsZero(t));
}

TEST(ReLU, BackwardLayer1) {
  REQUIRE_REFERENCE("y1", "dY1", "dA1");
  RefTensor y1 ("y1",  mid_channels, conv1_width);
  RefTensor dY1("dY1", mid_channels, conv1_width);

  ReLUBackward(y1, dY1);   // masks dY1 in place

  EXPECT_TRUE(Near(Download(dY1), LoadActivation("dA1", mid_channels, conv1_width), kExact));
}

TEST(ReLU, BackwardLayer2) {
  REQUIRE_REFERENCE("y2", "dY2", "dA2");
  RefTensor y2 ("y2",  out_channels, conv2_width);
  RefTensor dY2("dY2", out_channels, conv2_width);

  ReLUBackward(y2, dY2);

  EXPECT_TRUE(Near(Download(dY2), LoadActivation("dA2", out_channels, conv2_width), kExact));
  EXPECT_TRUE(PaddingIsZero(dY2));
}
