"""
Throughput of the same AlexNet in PyTorch on the GPU, in strict FP32: a baseline for
benchmarks/main.cu and examples/train_imagenet.cu. The model is Net from scripts/alexnet.py
(single-GPU layout, no LRN, no dropout), so the work matches the C++ network.

For each batch size it times, with CUDA events around each call like benchmarks/main.cu:

    forward    net(x) with autograd recording, as in training
    backward   loss.backward() on its own, after an untimed forward + loss. Gradients
               accumulate across iterations, as in BM_AlexNetBackward
    train      one full step: zero_grad, forward, cross-entropy, backward, SGD step
               (momentum 0.9, weight decay 5e-4, as in train_imagenet)

and reports the median time, images/s and achieved TFLOP/s. The input is random data that
is already on the GPU, so data loading isn't timed (benchmarks/main.cu doesn't time it either).

TF32 is off unless --tf32 is passed, so every conv and matmul does full FP32 work, the same
as the C++ kernels. cuDNN's TF32 switch defaults to on, so it is set off explicitly.
cudnn.benchmark is on, so cuDNN picks its fastest algorithm for each shape. Some of those
are non-deterministic, like the split-K weight gradient in the C++ code.

FLOP/s counts only the conv and linear multiply-adds, at 2 FLOPs each. Per image that is
2M for the forward pass, and 2M for the weight gradients plus 2M for the input gradients in
the backward pass, where M is the forward multiply-add count. conv1 has no input gradient.

Run from the repo root:

    python scripts/bench_pytorch.py
    python scripts/bench_pytorch.py --batch-sizes 128 --iters 100 --peak-tflops 13.4
    python scripts/bench_pytorch.py --tf32      # what the tensor cores buy, for comparison
"""
import argparse
import statistics

import torch
import torch.nn as nn
import torch.nn.functional as F

from alexnet import Net, NUM_CLASSES   # scripts/ is on sys.path when this is run as a script


def count_macs(net, device):
  """Forward multiply-adds per image for each conv and linear layer, in forward order."""
  macs = {}

  def hook(name):
    def record(module, inputs, output):
      if isinstance(module, nn.Conv2d):
        kh, kw = module.kernel_size
        per_output = module.in_channels // module.groups * kh * kw
      else:
        per_output = module.in_features
      macs[name] = output[0].numel() * per_output   # output[0]: one image
    return record

  handles = [m.register_forward_hook(hook(n)) for n, m in net.named_modules()
             if isinstance(m, (nn.Conv2d, nn.Linear))]
  with torch.no_grad():
    net(torch.zeros(1, 3, 227, 227, device=device))
  for h in handles:
    h.remove()
  return macs


def median_ms(fn, iters, warmup, setup=None):
  """Median GPU time of fn() in ms, over iters timed calls after warmup untimed ones.
  setup() runs before each call, outside the timed region."""
  start = torch.cuda.Event(enable_timing=True)
  stop  = torch.cuda.Event(enable_timing=True)
  times = []
  for i in range(warmup + iters):
    if setup is not None:
      setup()
    start.record()
    fn()
    stop.record()
    stop.synchronize()
    if i >= warmup:
      times.append(start.elapsed_time(stop))
  return statistics.median(times)


def bench(batch, args, device, flops):
  torch.manual_seed(0)
  net    = Net().to(device)
  opt    = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
  x      = torch.randn(batch, 3, 227, 227, device=device)
  labels = torch.randint(0, NUM_CLASSES, (batch,), device=device)

  results = {}

  results["forward"] = median_ms(lambda: net(x), args.iters, args.warmup)

  # backward on its own: build a fresh graph untimed, then time only loss.backward()
  pending = {}
  def make_loss():
    pending["loss"] = F.cross_entropy(net(x), labels)
  results["backward"] = median_ms(lambda: pending.pop("loss").backward(),
                                  args.iters, args.warmup, setup=make_loss)

  def step():
    opt.zero_grad(set_to_none=False)   # zero in place, like AlexNet::ZeroGrad
    loss = F.cross_entropy(net(x), labels)
    loss.backward()
    opt.step()
    # no loss.item(): that would sync the host mid-step. Leaving it out is PyTorch's best case
  results["train"] = median_ms(step, args.iters, args.warmup)

  for mode, ms in results.items():
    img_s  = batch / (ms / 1000.0)
    tflops = img_s * flops[mode] / 1e12
    line = f"{batch:>6}  {mode:<9} {ms:>9.2f} ms  {img_s:>9.0f} img/s  {tflops:>6.2f} TFLOP/s"
    if args.peak_tflops:
      line += f"  {100.0 * tflops / args.peak_tflops:>5.1f}% of peak"
    print(line, flush=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--batch-sizes", type=int, nargs="+", default=[64, 128, 256, 512],
                      help="default: %(default)s, as in benchmarks/main.cu")
  parser.add_argument("--iters",  type=int, default=50, help="timed iterations per measurement (default: %(default)s)")
  parser.add_argument("--warmup", type=int, default=10, help="untimed iterations first, for cuDNN autotuning (default: %(default)s)")
  parser.add_argument("--tf32", action="store_true", help="allow TF32 tensor cores in convs and matmuls")
  parser.add_argument("--peak-tflops", type=float, help="the GPU's peak TFLOP/s, to also print a percentage of it")
  args = parser.parse_args()

  if not torch.cuda.is_available():
    raise SystemExit("no CUDA device")
  device = torch.device("cuda")

  torch.backends.cuda.matmul.allow_tf32 = args.tf32
  torch.backends.cudnn.allow_tf32       = args.tf32
  torch.set_float32_matmul_precision("high" if args.tf32 else "highest")
  torch.backends.cudnn.benchmark        = True

  macs  = count_macs(Net().to(device), device)
  total = sum(macs.values())
  first = next(iter(macs.values()))   # conv1: its input needs no gradient
  flops = {
    "forward":  2 * total,
    "backward": 2 * (2 * total - first),
    "train":    2 * (3 * total - first),
  }

  print(f"device   {torch.cuda.get_device_name(device)}")
  print(f"torch    {torch.__version__}, cuDNN {torch.backends.cudnn.version()}, TF32 {'on' if args.tf32 else 'off'}")
  print(f"per image: {total / 1e9:.3f} G forward multiply-adds; "
        f"{flops['forward'] / 1e9:.2f} GFLOP forward, {flops['train'] / 1e9:.2f} GFLOP per training step")
  print(f"\n{'batch':>6}  {'mode':<9} {'median':>12}  {'throughput':>15}")

  for batch in args.batch_sizes:
    try:
      bench(batch, args, device, flops)
    except torch.cuda.OutOfMemoryError:
      print(f"{batch:>6}  out of memory, skipped", flush=True)
    torch.cuda.empty_cache()


if __name__ == "__main__":
  main()
