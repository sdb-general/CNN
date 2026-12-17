#include "Reference.h"
#include "Loss.h"

/*
  SoftmaxCrossEntropy against PyTorch's cross_entropy, on lin2's output z2: 49 classes in
  52-wide rows, with random labels. Checks the per-image losses and the gradient of their
  mean over the batch.
*/

using namespace ref;

TEST(Loss, SoftmaxCrossEntropy) {
  REQUIRE_REFERENCE("z2", "labels", "ce_loss", "dlogits");

  Scoped<TensorGEMM> logits(batch_size, lin2_out_width, 1, 1);
  Upload(logits, Load("z2", (size_t)batch_size * lin2_out));

  DeviceArray<int>   labels(Load<int>("labels", batch_size));
  DeviceArray<float> losses(batch_size);

  // the kernel writes every entry of a row, padding included, so start it full of junk
  Scoped<TensorGEMM> dlogits(batch_size, lin2_out_width, 1, 1);
  Fill(dlogits, 1.0f);

  SoftmaxCrossEntropy(logits, labels.ptr, lin2_out, dlogits, losses.ptr);

  EXPECT_TRUE(Near(losses.Download(), Load("ce_loss", batch_size))) << "per-image loss";
  EXPECT_TRUE(Near(Download(dlogits), Load("dlogits", (size_t)batch_size * lin2_out))) << "gradient";
  EXPECT_TRUE(PaddingIsZero(dlogits));
}
