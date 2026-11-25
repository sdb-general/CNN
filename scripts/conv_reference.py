"""
Dump a two-layer convolution reference, plus two linear layers on top, for
examples/test_conv_reference.cu.

    x -> conv1 (+bias) -> relu -> y1 -> conv2 (+bias) -> relu -> y2
    y2 -> flatten -> lin1 (+bias) -> relu -> z1 -> lin2 (+bias) -> z2
    (the linear part is its own graph, fed a detached y2, backward from a random dZ2)

The backward pass starts from a random dY2 (no loss function, so there are no
reduction scale factors to match). Everything runs in float64 on the CPU, so the
reference has no TF32 and almost no rounding error, and is saved as raw float32
in PyTorch's own layouts:

    activations / gradients  [N, C, H, W]
    weights / weight grads   [out, in, kH, kW]
    linear weights           [out, in]   (in = flattened [C, H, W])
    biases  / bias grads     [out]
"""
import argparse
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

# must match the constants at the top of examples/test_conv_reference.cu
BATCH_SIZE   = 32    # TensorGEMM needs a multiple of 32
TENSOR_SIZE  = 40
FILTER_SIZE  = 5
IN_CHANNELS  = 6     # 6*5*5 = 150 taps -> padded to 152, exercises the partial last tile
MID_CHANNELS = 128
OUT_CHANNELS = 128
STRIDE1, PADDING1 = 1, 2   # 40 -> 40
STRIDE2, PADDING2 = 2, 1   # 40 -> 19
SEED = 0

LIN1_OUT = 256   # 16 x 16: TensorGEMM is square-only, and the LinearGEMM kernel needs out % 128 == 0
LIN2_OUT = 49    #  7 x  7: pads to 52, so the padded output features get checked


def save(tensor, out_dir, name):
  path = os.path.join(out_dir, f"{name}.bin")
  tensor.detach().cpu().contiguous().numpy().astype("float32").tofile(path)
  print(f"{name:4s} {str(tuple(tensor.shape)):24s} -> {path}")


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--out-dir", default=os.path.join("data", "reference", "conv"),
                      help="where to write the .bin files (default: %(default)s)")
  args = parser.parse_args()
  os.makedirs(args.out_dir, exist_ok=True)

  torch.manual_seed(SEED)

  conv1 = nn.Conv2d(IN_CHANNELS,  MID_CHANNELS, FILTER_SIZE, stride=STRIDE1, padding=PADDING1, bias=True).double()
  conv2 = nn.Conv2d(MID_CHANNELS, OUT_CHANNELS, FILTER_SIZE, stride=STRIDE2, padding=PADDING2, bias=True).double()

  x = torch.randn(BATCH_SIZE, IN_CHANNELS, TENSOR_SIZE, TENSOR_SIZE, dtype=torch.float64, requires_grad=True)

  # ---- forward ----
  y1 = F.relu(conv1(x))
  y1.retain_grad()            # keep dL/dy1: the passback out of layer 2
  y2 = F.relu(conv2(y1))

  # ---- backward from a random output gradient ----
  dY2 = torch.randn_like(y2)
  y2.backward(gradient=dY2)

  # ---- linear layers: a separate graph, fed a detached copy of the reference y2 ----
  lin1 = nn.Linear(y2[0].numel(), LIN1_OUT, bias=True).double()
  lin2 = nn.Linear(LIN1_OUT,      LIN2_OUT, bias=True).double()

  yL = y2.detach().requires_grad_()   # its own leaf: yL.grad is the passback out of lin1
  z1 = F.relu(lin1(yL.flatten(1)))    # flatten(1) is [C, H, W] order, the same as the C++ weight layout
  z1.retain_grad()                    # keep dL/dz1: the passback out of lin2
  z2 = lin2(z1)

  # drawn after the linear layers are built, so their weights don't change
  dZ2 = torch.randn_like(z2)
  z2.backward(gradient=dZ2)

  tensors = {
    # inputs to the C++ side
    "x":   x,
    "w1":  conv1.weight,
    "b1":  conv1.bias,
    "w2":  conv2.weight,
    "b2":  conv2.bias,
    "dY2": dY2,
    # expected results
    "y1":  y1,
    "y2":  y2,
    "dY1": y1.grad,           # passback out of layer 2 (gradient w.r.t. y1, before layer 1's relu mask)
    "dX":  x.grad,            # passback out of layer 1
    "dw1": conv1.weight.grad,
    "db1": conv1.bias.grad,
    "dw2": conv2.weight.grad,
    "db2": conv2.bias.grad,
    # linear layers: inputs to the C++ side
    "lw1": lin1.weight,
    "lb1": lin1.bias,
    "lw2": lin2.weight,
    "lb2": lin2.bias,
    "dZ2": dZ2,
    # linear layers: expected results
    "z1":  z1,
    "z2":  z2,
    "dZ1": z1.grad,           # passback out of lin2 (gradient w.r.t. z1, before lin1's relu mask)
    "dYL": yL.grad,           # passback out of lin1, shaped like y2
    "ldw1": lin1.weight.grad,
    "ldb1": lin1.bias.grad,
    "ldw2": lin2.weight.grad,
    "ldb2": lin2.bias.grad,
  }

  for name, tensor in tensors.items():
    save(tensor, args.out_dir, name)


if __name__ == "__main__":
  main()
