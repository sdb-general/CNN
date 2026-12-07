"""
AlexNet (single-GPU layout, no LRN, no dropout), matching src/AlexNet.h, and a reference
dump for examples/test_alexnet_reference.cu.

    x (227 x 227 x 3)
      conv1 11x11/4    + relu -> pool
      conv2  5x5/1 p2  + relu -> pool
      conv3  3x3/1 p1  + relu
      conv4  3x3/1 p1  + relu
      conv5  3x3/1 p1  + relu -> pool
      fc6   9216 -> 4096 + relu
      fc7   4096 -> 4096 + relu
      fc8   4096 -> 1000           -> softmax cross-entropy, mean over the batch

One forward + loss + backward on a random batch, in float64 on the CPU (no TF32, almost no
rounding error), saved as raw float32 in PyTorch's own layouts:

    input           [N, 3, 227, 227]
    conv weights    [out, in, kH, kW]     linear weights  [out, in]   (in = flattened [C, H, W])
    biases          [out]                 gradients       same shape as their parameter
    logits          [N, 1000]             loss            [1]
    labels          [N]                   (int32)

Run from the repo root:  python scripts/alexnet.py   (takes a minute or so on the CPU)
"""
import argparse
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

# must match the constants at the top of examples/test_alexnet_reference.cu
BATCH_SIZE  = 32     # TensorGEMM needs a multiple of 32
NUM_CLASSES = 1000
SEED        = 0

LAYERS = ["conv1", "conv2", "conv3", "conv4", "conv5", "fc6", "fc7", "fc8"]


class Net(nn.Module):
  def __init__(self, num_classes=NUM_CLASSES):
    super().__init__()
    self.conv1 = nn.Conv2d(3, 96, 11, 4)
    self.pool  = nn.MaxPool2d(3, 2)
    self.conv2 = nn.Conv2d(96, 256, 5, 1, 2)
    self.conv3 = nn.Conv2d(256, 384, 3, 1, 1)
    self.conv4 = nn.Conv2d(384, 384, 3, 1, 1)
    self.conv5 = nn.Conv2d(384, 256, 3, 1, 1)
    self.fc6   = nn.Linear(256 * 6 * 6, 4096)
    self.fc7   = nn.Linear(4096, 4096)
    self.fc8   = nn.Linear(4096, num_classes)

  def forward(self, x):
    x = self.pool(F.relu(self.conv1(x)))
    x = self.pool(F.relu(self.conv2(x)))
    x = F.relu(self.conv3(x))
    x = F.relu(self.conv4(x))
    x = self.pool(F.relu(self.conv5(x)))
    x = F.relu(self.fc6(x.flatten(1)))   # flatten(1) is [C, H, W] order, the same as the C++ fc6 layout
    x = F.relu(self.fc7(x))
    return self.fc8(x)                   # logits, no relu


def save(tensor, out_dir, name, dtype="float32"):
  path = os.path.join(out_dir, f"{name}.bin")
  tensor.detach().cpu().contiguous().numpy().astype(dtype).tofile(path)
  print(f"{name:9s} {str(tuple(tensor.shape)):24s} -> {path}")


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--out-dir", default=os.path.join("data", "reference", "alexnet"),
                      help="where to write the .bin files (default: %(default)s)")
  args = parser.parse_args()
  os.makedirs(args.out_dir, exist_ok=True)

  torch.manual_seed(SEED)

  net    = Net().double()
  x      = torch.randn(BATCH_SIZE, 3, 227, 227, dtype=torch.float64)
  labels = torch.randint(0, NUM_CLASSES, (BATCH_SIZE,))

  logits = net(x)
  loss   = F.cross_entropy(logits, labels)   # mean over the batch, like AlexNet::Loss
  loss.backward()

  save(x,      args.out_dir, "x")
  save(labels, args.out_dir, "labels", dtype="int32")
  save(logits, args.out_dir, "logits")
  save(loss.reshape(1), args.out_dir, "loss")

  for name in LAYERS:
    layer = getattr(net, name)
    save(layer.weight,      args.out_dir, f"{name}_w")
    save(layer.bias,        args.out_dir, f"{name}_b")
    save(layer.weight.grad, args.out_dir, f"{name}_dw")
    save(layer.bias.grad,   args.out_dir, f"{name}_db")


if __name__ == "__main__":
  main()
