#include "Reference.h"

/*
  Linear2D against PyTorch's Linear, for both reference layers. They take the two different
  forward paths:
    lin1: the flattened conv2 output (128 channels of 19 x 19, each padded to 364) -> 256, relu.
          A multi-channel input, so the forward pass is the LinearGEMM kernel
    lin2: 256 -> 49 (padded to 52), no relu. A 1-channel input, so the forward pass is
          cuBLAS + BiasReLU
*/

using namespace ref;

namespace {

constexpr size_t lin1_in = (size_t)out_channels * conv2_width * conv2_width;

struct Lin1 : Scoped<Linear2D> {
  Lin1() : Scoped<Linear2D>(out_channels, conv2_width, lin1_out, /*with_relu=*/true) {
    std::vector<float> w = Load("lw1", (size_t)lin1_out * lin1_in);
    CopyToDevice(w.data());   // scatters the packed [out, C*H*W] rows into the padded layout
    CopyBiasToDevice(Load("lb1", lin1_out).data());
  }
};

struct Lin2 : Scoped<Linear2D> {
  Lin2() : Scoped<Linear2D>(lin1_out, lin2_out, /*with_relu=*/false) {
    std::vector<float> w = Load("lw2", (size_t)lin2_out * lin1_out);
    CopyToDevice(w.data());
    CopyBiasToDevice(Load("lb2", lin2_out).data());
  }
};

// a TensorGEMM holding the named [N, C, H, W] reference tensor. The linear outputs are
// 1-channel w x w "images" with no row padding
struct RefTensor : Scoped<TensorGEMM> {
  RefTensor(const char* name, int channels, int width, int row_pad = 128)
    : Scoped<TensorGEMM>(batch_size, width, channels, row_pad) {
    Upload(*this, Load(name, ActivationSize(channels, width)));
  }
};

// an empty 1-channel w x w TensorGEMM, the shape of a linear layer's output
struct Features : Scoped<TensorGEMM> {
  explicit Features(int width) : Scoped<TensorGEMM>(batch_size, width, 1, 1) {}
};

std::vector<float> LoadFeatures(const char* name, int count) { return Load(name, (size_t)batch_size * count); }

} // namespace

/*------------------------------------------------------------------------------------------------*/
/*                                          forward                                               */
/*------------------------------------------------------------------------------------------------*/

TEST(Linear, ForwardKernelPathWithReLU) {
  REQUIRE_REFERENCE("lw1", "lb1", "y2", "z1");
  Lin1 lin;
  RefTensor y2("y2", out_channels, conv2_width);
  Features z1(lin1_out_width);

  lin(y2, z1);

  EXPECT_TRUE(Near(Download(z1), LoadFeatures("z1", lin1_out)));
}

// 49 real features in 52-wide rows: the padded features must come out zero
TEST(Linear, ForwardCublasPathNoReLU) {
  REQUIRE_REFERENCE("lw2", "lb2", "z1", "z2");
  Lin2 lin;
  RefTensor z1("z1", 1, lin1_out_width, 1);
  Features z2(lin2_out_width);

  lin(z1, z2);

  EXPECT_TRUE(Near(Download(z2), LoadFeatures("z2", lin2_out)));
  EXPECT_TRUE(PaddingIsZero(z2));
}

/*------------------------------------------------------------------------------------------------*/
/*                                         backward                                               */
/*------------------------------------------------------------------------------------------------*/

TEST(Linear, BiasGradient) {
  REQUIRE_REFERENCE("lw2", "lb2", "dZ2", "ldb2");
  Lin2 lin;
  RefTensor dZ2("dZ2", 1, lin2_out_width, 1);

  lin.ZeroGrad();
  lin.BiasGradient(dZ2);

  const Unpadded db = DownloadBias(lin._bias_gradient, lin._out_size, lin.biasSize());
  EXPECT_TRUE(Near(db.values, Load("ldb2", lin2_out)));
  EXPECT_TRUE(db.padding_zero) << "non-zero values in the padding of _bias_gradient";
}

// no relu, so z2 isn't read
TEST(Linear, BackwardLayer2) {
  REQUIRE_REFERENCE("lw2", "lb2", "z1", "z2", "dZ2", "ldw2", "ldb2", "dZ1");
  Lin2 lin;
  RefTensor z1 ("z1",  1, lin1_out_width, 1);
  RefTensor z2 ("z2",  1, lin2_out_width, 1);
  RefTensor dZ2("dZ2", 1, lin2_out_width, 1);
  Features dZ1(lin1_out_width);

  lin.ZeroGrad();
  lin.Backward(z1, z2, dZ2, dZ1);

  const Unpadded dw = DownloadLinearMatrix(lin, lin._gradient);
  EXPECT_TRUE(Near(dw.values, Load("ldw2", (size_t)lin2_out * lin1_out))) << "weight gradient";
  EXPECT_TRUE(dw.padding_zero) << "non-zero values in the padding of _gradient";

  const Unpadded db = DownloadBias(lin._bias_gradient, lin._out_size, lin.biasSize());
  EXPECT_TRUE(Near(db.values, Load("ldb2", lin2_out))) << "bias gradient";
  EXPECT_TRUE(db.padding_zero) << "non-zero values in the padding of _bias_gradient";

  EXPECT_TRUE(Near(Download(dZ1), LoadFeatures("dZ1", lin1_out))) << "passback";
}

// masks dZ1 with z1, then the per-channel cuBLAS gradients. 361 real pixels per 364-wide
// channel block, so the weight gradient and the passback both have padding to keep at zero
TEST(Linear, BackwardLayer1) {
  REQUIRE_REFERENCE("lw1", "lb1", "y2", "z1", "dZ1", "ldw1", "ldb1", "dYL");
  Lin1 lin;
  RefTensor y2 ("y2",  out_channels, conv2_width);
  RefTensor z1 ("z1",  1, lin1_out_width, 1);
  RefTensor dZ1("dZ1", 1, lin1_out_width, 1);
  Scoped<TensorGEMM> dYL(batch_size, conv2_width, out_channels);

  lin.ZeroGrad();
  lin.Backward(y2, z1, dZ1, dYL);

  const Unpadded dw = DownloadLinearMatrix(lin, lin._gradient);
  EXPECT_TRUE(Near(dw.values, Load("ldw1", (size_t)lin1_out * lin1_in))) << "weight gradient";
  EXPECT_TRUE(dw.padding_zero) << "non-zero values in the padding of _gradient";

  const Unpadded db = DownloadBias(lin._bias_gradient, lin._out_size, lin.biasSize());
  EXPECT_TRUE(Near(db.values, Load("ldb1", lin1_out))) << "bias gradient";
  EXPECT_TRUE(db.padding_zero) << "non-zero values in the padding of _bias_gradient";

  EXPECT_TRUE(Near(Download(dYL), Load("dYL", ActivationSize(out_channels, conv2_width)))) << "passback";
  EXPECT_TRUE(PaddingIsZero(dYL));
}
