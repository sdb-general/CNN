#include "Reference.h"

/*
  Convolution2DGEMM::Step (SGD with momentum and weight decay) against torch.optim.SGD.
  Starting from conv1's reference weights and bias, with its reference gradients loaded straight
  into _gradient / _bias_gradient, take two steps with the same gradient: the first fills the
  momentum buffer from zero, the second reads it.
*/

using namespace ref;

TEST(Optimiser, ConvolutionStep) {
  REQUIRE_REFERENCE("w1", "b1", "dw1", "db1", "sgd_w1", "sgd_b1");

  Scoped<Convolution2DGEMM> conv(filter_size, stride1, padding1, tensor_size, in_channels, mid_channels, true);
  UploadConvWeights(conv, Load("w1", ConvWeightSize(mid_channels, in_channels)));
  conv.CopyBiasToDevice(Load("b1", mid_channels).data());

  UploadConvMatrix(conv, conv._gradient, Load("dw1", ConvWeightSize(mid_channels, in_channels)));
  const std::vector<float> db1 = Load("db1", mid_channels);
  cudaMemcpy(conv._bias_gradient, db1.data(), db1.size()*sizeof(float), cudaMemcpyHostToDevice);

  conv.Step(sgd_lr, sgd_momentum, sgd_weight_decay);
  conv.Step(sgd_lr, sgd_momentum, sgd_weight_decay);

  const Unpadded w = DownloadConvMatrix(conv, conv._dev_data);
  EXPECT_TRUE(Near(w.values, Load("sgd_w1", ConvWeightSize(mid_channels, in_channels)))) << "weights";
  EXPECT_TRUE(w.padding_zero) << "non-zero values in the padding of the weights";

  const Unpadded b = DownloadBias(conv._bias, conv._out_channels, conv.biasSize());
  EXPECT_TRUE(Near(b.values, Load("sgd_b1", mid_channels))) << "bias";
  EXPECT_TRUE(b.padding_zero) << "non-zero values in the padding of the bias";
}
