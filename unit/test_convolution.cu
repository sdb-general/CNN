#include "Reference.h"

/*
  Convolution2DGEMM against PyTorch's Conv2d, for both reference layers:
    conv1:   6 -> 128 channels, 40 -> 40, 5x5 / stride 1 / padding 2. 150 taps pad to 152,
             and 6 input channels pad to 128 rows on the way back
    conv2: 128 -> 128 channels, 40 -> 19, 5x5 / stride 2 / padding 1. 361 output pixels pad to 364
  Each gradient method is checked on its own (fed PyTorch's relu-masked gradient), then
  through Backward, which does the masking itself.
*/

using namespace ref;

namespace {

constexpr bool kReLU = true;

struct Conv1 : Scoped<Convolution2DGEMM> {
  explicit Conv1(bool with_relu = kReLU)
    : Scoped<Convolution2DGEMM>(filter_size, stride1, padding1, tensor_size, in_channels, mid_channels, with_relu) {
    UploadConvWeights(*this, Load("w1", ConvWeightSize(mid_channels, in_channels)));
    CopyBiasToDevice(Load("b1", mid_channels).data());
  }
};

struct Conv2 : Scoped<Convolution2DGEMM> {
  Conv2()
    : Scoped<Convolution2DGEMM>(filter_size, stride2, padding2, conv1_width, mid_channels, out_channels, kReLU) {
    UploadConvWeights(*this, Load("w2", ConvWeightSize(out_channels, mid_channels)));
    CopyBiasToDevice(Load("b2", out_channels).data());
  }
};

// a TensorGEMM holding the named [N, C, H, W] reference tensor
struct RefTensor : Scoped<TensorGEMM> {
  RefTensor(const char* name, int channels, int width) : Scoped<TensorGEMM>(batch_size, width, channels) {
    Upload(*this, Load(name, ActivationSize(channels, width)));
  }
};

std::vector<float> LoadActivation(const char* name, int channels, int width) {
  return Load(name, ActivationSize(channels, width));
}

} // namespace

/*------------------------------------------------------------------------------------------------*/
/*                                          forward                                               */
/*------------------------------------------------------------------------------------------------*/

TEST(Convolution, ForwardLayer1NoReLU) {
  REQUIRE_REFERENCE("w1", "b1", "x", "a1");
  Conv1 conv(!kReLU);
  RefTensor x("x", in_channels, tensor_size);
  Scoped<TensorGEMM> a1(batch_size, conv1_width, mid_channels);

  conv(x, a1);

  EXPECT_TRUE(Near(Download(a1), LoadActivation("a1", mid_channels, conv1_width)));
}

TEST(Convolution, ForwardLayer1WithReLU) {
  REQUIRE_REFERENCE("w1", "b1", "x", "y1");
  Conv1 conv;
  RefTensor x("x", in_channels, tensor_size);
  Scoped<TensorGEMM> y1(batch_size, conv1_width, mid_channels);

  conv(x, y1);

  EXPECT_TRUE(Near(Download(y1), LoadActivation("y1", mid_channels, conv1_width)));
}

TEST(Convolution, ForwardLayer2WithReLU) {
  REQUIRE_REFERENCE("w2", "b2", "y1", "y2");
  Conv2 conv;
  RefTensor y1("y1", mid_channels, conv1_width);
  Scoped<TensorGEMM> y2(batch_size, conv2_width, out_channels);

  conv(y1, y2);

  EXPECT_TRUE(Near(Download(y2), LoadActivation("y2", out_channels, conv2_width)));
}

/*------------------------------------------------------------------------------------------------*/
/*                                 weight gradient, on its own                                    */
/*------------------------------------------------------------------------------------------------*/

// splits = 0 picks the split-K factor from the SM count, 1 is the plain (deterministic) GEMM
TEST(Convolution, WeightGradientLayer1) {
  REQUIRE_REFERENCE("w1", "b1", "x", "dA1", "dw1");
  Conv1 conv;
  RefTensor x  ("x",   in_channels,  tensor_size);
  RefTensor dA1("dA1", mid_channels, conv1_width);
  const std::vector<float> dw1 = Load("dw1", ConvWeightSize(mid_channels, in_channels));

  for (unsigned splits : {0u, 1u}) {
    SCOPED_TRACE("weight gradient splits = " + std::to_string(splits));
    conv._weight_grad_splits = splits;
    conv.ZeroGrad();
    conv.WeightGradient(x, dA1);

    const Unpadded dw = DownloadConvMatrix(conv, conv._gradient);
    EXPECT_TRUE(Near(dw.values, dw1));
    EXPECT_TRUE(dw.padding_zero) << "non-zero values in the padding of _gradient";
  }
}

TEST(Convolution, WeightGradientLayer2) {
  REQUIRE_REFERENCE("w2", "b2", "y1", "dA2", "dw2");
  Conv2 conv;
  RefTensor y1 ("y1",  mid_channels, conv1_width);
  RefTensor dA2("dA2", out_channels, conv2_width);
  const std::vector<float> dw2 = Load("dw2", ConvWeightSize(out_channels, mid_channels));

  for (unsigned splits : {0u, 1u}) {
    SCOPED_TRACE("weight gradient splits = " + std::to_string(splits));
    conv._weight_grad_splits = splits;
    conv.ZeroGrad();
    conv.WeightGradient(y1, dA2);

    const Unpadded dw = DownloadConvMatrix(conv, conv._gradient);
    EXPECT_TRUE(Near(dw.values, dw2));
    EXPECT_TRUE(dw.padding_zero) << "non-zero values in the padding of _gradient";
  }
}

// the gradient accumulates: two calls without ZeroGrad give twice the reference
TEST(Convolution, WeightGradientAccumulates) {
  REQUIRE_REFERENCE("w2", "b2", "y1", "dA2", "dw2");
  Conv2 conv;
  RefTensor y1 ("y1",  mid_channels, conv1_width);
  RefTensor dA2("dA2", out_channels, conv2_width);
  std::vector<float> twice = Load("dw2", ConvWeightSize(out_channels, mid_channels));
  for (float& v : twice) v *= 2.0f;

  conv.ZeroGrad();
  conv.WeightGradient(y1, dA2);
  conv.WeightGradient(y1, dA2);

  EXPECT_TRUE(Near(DownloadConvMatrix(conv, conv._gradient).values, twice));
}

/*------------------------------------------------------------------------------------------------*/
/*                                  bias gradient, on its own                                     */
/*------------------------------------------------------------------------------------------------*/

TEST(Convolution, BiasGradientLayer1) {
  REQUIRE_REFERENCE("w1", "b1", "dA1", "db1");
  Conv1 conv;
  RefTensor dA1("dA1", mid_channels, conv1_width);

  conv.ZeroGrad();
  conv.BiasGradient(dA1);

  const Unpadded db = DownloadBias(conv._bias_gradient, conv._out_channels, conv.biasSize());
  EXPECT_TRUE(Near(db.values, Load("db1", mid_channels)));
  EXPECT_TRUE(db.padding_zero) << "non-zero values in the padding of _bias_gradient";
}

// 361 real pixels in 364-wide slots: the padded slots hold junk here, and must not be summed
TEST(Convolution, BiasGradientLayer2) {
  REQUIRE_REFERENCE("w2", "b2", "dA2", "db2");
  Conv2 conv;
  Scoped<TensorGEMM> dA2(batch_size, conv2_width, out_channels);
  Upload(dA2, LoadActivation("dA2", out_channels, conv2_width), /*pad=*/1.0f);

  conv.ZeroGrad();
  conv.BiasGradient(dA2);

  const Unpadded db = DownloadBias(conv._bias_gradient, conv._out_channels, conv.biasSize());
  EXPECT_TRUE(Near(db.values, Load("db2", out_channels)));
  EXPECT_TRUE(db.padding_zero) << "non-zero values in the padding of _bias_gradient";
}

/*------------------------------------------------------------------------------------------------*/
/*                                  input gradient, on its own                                    */
/*------------------------------------------------------------------------------------------------*/

// 6 real input channels in 128 rows. InputGradient writes every element, padding included,
// so dX starts full of junk to check the padding comes out zero
TEST(Convolution, InputGradientLayer1) {
  REQUIRE_REFERENCE("w1", "b1", "dA1", "dX");
  Conv1 conv;
  RefTensor dA1("dA1", mid_channels, conv1_width);
  Scoped<TensorGEMM> dX(batch_size, tensor_size, in_channels);
  Fill(dX, 1.0f);

  conv.InputGradient(dA1, dX);

  EXPECT_TRUE(Near(Download(dX), LoadActivation("dX", in_channels, tensor_size)));
  EXPECT_TRUE(PaddingIsZero(dX));
}

TEST(Convolution, InputGradientLayer2) {
  REQUIRE_REFERENCE("w2", "b2", "dA2", "dY1");
  Conv2 conv;
  RefTensor dA2("dA2", out_channels, conv2_width);
  Scoped<TensorGEMM> dY1(batch_size, conv1_width, mid_channels);
  Fill(dY1, 1.0f);

  conv.InputGradient(dA2, dY1);

  EXPECT_TRUE(Near(Download(dY1), LoadActivation("dY1", mid_channels, conv1_width)));
  EXPECT_TRUE(PaddingIsZero(dY1));
}

/*------------------------------------------------------------------------------------------------*/
/*                            Backward: relu mask + all three gradients                           */
/*------------------------------------------------------------------------------------------------*/

TEST(Convolution, BackwardLayer2) {
  REQUIRE_REFERENCE("w2", "b2", "y1", "y2", "dY2", "dA2", "dw2", "db2", "dY1");
  Conv2 conv;
  RefTensor y1 ("y1",  mid_channels, conv1_width);
  RefTensor y2 ("y2",  out_channels, conv2_width);
  RefTensor dY2("dY2", out_channels, conv2_width);
  Scoped<TensorGEMM> dY1(batch_size, conv1_width, mid_channels);

  conv.ZeroGrad();
  conv.Backward(y1, y2, dY2, dY1);

  // dY2 is masked in place with y2
  EXPECT_TRUE(Near(Download(dY2), LoadActivation("dA2", out_channels, conv2_width), 0.0f)) << "relu mask";

  const Unpadded dw = DownloadConvMatrix(conv, conv._gradient);
  EXPECT_TRUE(Near(dw.values, Load("dw2", ConvWeightSize(out_channels, mid_channels)))) << "weight gradient";
  EXPECT_TRUE(dw.padding_zero) << "non-zero values in the padding of _gradient";

  const Unpadded db = DownloadBias(conv._bias_gradient, conv._out_channels, conv.biasSize());
  EXPECT_TRUE(Near(db.values, Load("db2", out_channels))) << "bias gradient";
  EXPECT_TRUE(db.padding_zero) << "non-zero values in the padding of _bias_gradient";

  EXPECT_TRUE(Near(Download(dY1), LoadActivation("dY1", mid_channels, conv1_width))) << "passback";
}

TEST(Convolution, BackwardLayer1) {
  REQUIRE_REFERENCE("w1", "b1", "x", "y1", "dY1", "dA1", "dw1", "db1", "dX");
  Conv1 conv;
  RefTensor x  ("x",   in_channels,  tensor_size);
  RefTensor y1 ("y1",  mid_channels, conv1_width);
  RefTensor dY1("dY1", mid_channels, conv1_width);
  Scoped<TensorGEMM> dX(batch_size, tensor_size, in_channels);

  conv.ZeroGrad();
  conv.Backward(x, y1, dY1, dX);

  EXPECT_TRUE(Near(Download(dY1), LoadActivation("dA1", mid_channels, conv1_width), 0.0f)) << "relu mask";

  const Unpadded dw = DownloadConvMatrix(conv, conv._gradient);
  EXPECT_TRUE(Near(dw.values, Load("dw1", ConvWeightSize(mid_channels, in_channels)))) << "weight gradient";
  EXPECT_TRUE(dw.padding_zero) << "non-zero values in the padding of _gradient";

  const Unpadded db = DownloadBias(conv._bias_gradient, conv._out_channels, conv.biasSize());
  EXPECT_TRUE(Near(db.values, Load("db1", mid_channels))) << "bias gradient";
  EXPECT_TRUE(db.padding_zero) << "non-zero values in the padding of _bias_gradient";

  EXPECT_TRUE(Near(Download(dX), LoadActivation("dX", in_channels, tensor_size))) << "passback";
  EXPECT_TRUE(PaddingIsZero(dX));
}
