# AlexNet written from scratch

This repo shows my attempt at writing a CNN network from scratch, using handwritten kernels, apart from the Linear layers where we use cuBLAS.

# Building

Requirements:
- CMake 3.18 or newer
- C++17 compiler
- CUDA toolkit
- Google Benchmark
- Google unit

A few common Python packages (torch, numpy) are needed to generate the data for the unit tests.

The test executables are written to `build/examples/` and the benchmark to `build/benchmarks/bench.exe`. Run them
from the repository root so they can find `data/`.

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=89   # 89 = Ada; use 86 for Ampere, 75 for Turing
cmake --build build -j
python scripts/alexnet.py                           # PyTorch reference data for the end-to-end test
./build/examples/test_alexnet_reference
./build/benchmarks/bench.exe
```
## Unit tests

The unit tests in `unit/` use GoogleTest. They check each layer on its own (convolution, linear, ReLU, max pool,
softmax cross-entropy and the SGD step) against PyTorch, running every forward and backward pass on the same inputs
that PyTorch used. First generate the reference data with `scripts/conv_reference.py`, which writes it to
`data/reference/conv` (set `CNN_REFERENCE_DIR` to read it from somewhere else). A test whose reference files are
missing is skipped, not failed, so rerun the script whenever you change it. The tests are built along with everything
else, into `build/unit/unit_tests`. If GoogleTest isn't installed, CMake downloads it. Run them through `ctest`, or run
the binary directly to pick tests with `--gtest_filter`:

```bash
python scripts/conv_reference.py                    # PyTorch reference data for the unit tests
cmake --build build -j
ctest --test-dir build --output-on-failure          # or: ./build/unit/unit_tests --gtest_filter='Convolution.*'
```

# Training

I trained on ImageNet (ILSVRC2012, 1.28M training images) for 27 epochs, using SGD with momentum 0.9 weight decay 5e-4, batchs size 128 and learning rate of
0.01, much like the original AlexNet paper. Throughput was constant at around 570 images per second on my Nvidia 2080 laptop card.

With the same batch size and GPU, pytorch with cuDNN in fp32 trains an identical network at around 1300 images per second, so my handwritten version achieves
46% of that, which I'm happy with.

After 27 epochs, the network was achieving around 48% correctness on the validation data, which I'm also happy with. 

## Preparing the data

Training uses the ILSVRC2012 ImageNet dataset: 1.28M training images and 50,000 validation images across 1000
classes.

The preprocessing script expects one folder per class for both splits:

    <root>/train/n01440764/*.JPEG
    <root>/val/n01440764/*.JPEG

The training archive contains one inner tar per class, so extract each into its own folder. The validation images come
as a single flat folder; sort them into class folders with the widely used `valprep.sh` script.

```bash
mkdir -p <root>/train && tar -xf ILSVRC2012_img_train.tar -C <root>/train
cd <root>/train && for f in *.tar; do mkdir "${f%.tar}" && tar -xf "$f" -C "${f%.tar}" && rm "$f"; done
mkdir -p <root>/val && tar -xf ILSVRC2012_img_val.tar -C <root>/val
cd <root>/val && bash /path/to/valprep.sh
```


Then convert both splits into fixed-size binary files that the C++ loader can memory-map:

```bash
pip install numpy pillow
python scripts/preprocess_imagenet.py --root <root> --out data/imagenet
```

Each image is converted to RGB, its shorter side resized to 256 pixels, then centre-cropped to 256×256 and stored as
uint8 (HWC). Decoding runs on every CPU core. Class indices follow the sorted synset folder names, the same order as
torchvision's `ImageFolder`, so labels line up with PyTorch. This writes:

| File | Contents | Size |
|---|---|---|
| `train_images.u8`, `val_images.u8` | N × 256 × 256 × 3 uint8 | 252 GB, 9.8 GB |
| `train_labels.i32`, `val_labels.i32` | N int32 labels | 5 MB, 0.2 MB |
| `train_meta.txt`, `val_meta.txt` | `N 256` | |
| `synsets.txt` | class index → synset ID | |

Allow about 400 GB of free disk if you keep the extracted JPEGs alongside the output. Once the binaries are written,
the JPEGs can be deleted.

Augmentation happens while training, in `src/ImageNetLoader.cpp`. Each training image gets a random 227×227 crop and a
random horizontal flip, both seeded so runs are reproducible. Validation uses the centre crop. Pixels are normalised
with the standard ImageNet mean and standard deviation. To start training:

```bash
./build/examples/train_imagenet --data data/imagenet --epochs 90
```

## Where are the gaps?

| Batch size 128              | This repo                              | PyTorch + cuDNN (FP32)                  | This repo vs PyTorch |
|-----------------------------|----------------------------------------|-----------------------------------------|---------------------|
| Forward                     | 47.3 ms · 2706 img/s · 6.1 TFLOP/s     | 31.0 ms · 4129 img/s · 9.4 TFLOP/s      | 65%                 |
| Backward                    | 135 ms · 948 img/s · 4.1 TFLOP/s       | 58.5 ms · 2186 img/s · 9.5 TFLOP/s      | 43%                 |
| Training step               | 224 ms · 572 img/s · 3.8 TFLOP/s       | 102 ms · 1254 img/s · 8.3 TFLOP/s       | 46%                 |

Most of the gap comes from the backwards pass. The backwards kernels still do integer divisions at runtime (see [Looking at the SASS](#sass)), and the gradient
kernels for the convolution layer still has small tiles and bank conflicts.

<a id="sass"></a>
# Looking at the SASS

## Background

I spent some time examining the SASS output of the convolution layer. We use an implicit GEMM format, highly [inspired by siboehm](https://siboehm.com/articles/22/CUDA-MMM).
Their way of computing GEMM is to let each thread handle an 8x8 tile of the output. The blocks run with 256 threads each, so each block handles a 128x128 tile of the output
matrix. For this to work, we need to stage into shared memory. We do this by gathering tiles of 128 rows x 8 columns from `A` (the left operand) and 8 rows x 128 columns
from `B` (the logical right operand). We loop over the `K` dimension (the columns of `A` / the rows of `B`), jumping forward 8 rows at a time until we reach the end. We enforce
that the rows of `A` (and columns of `B`) are padded to 128, and the columns of `A` (and the rows of `B`) are padded to 8.
In our case, the convolution weights are already in the correct shape, which is `output_channels` rows and `F^2 * in_channels` columns.

The issue here is loading `B` into shared memory, since the tensor has a very different layout to our logical `B` matrix. Notably, a lot of pixels will need to be reused in
different places (i.e. in different positions for different filters). The shared memory gather is essentially an im2col operation, and after everything is staged into shared
memory we can perform the accumulation step. Every K-tile maps `K -> (in_channel, filter_y, filter_x)` with `/` and `%` operations. Each thread can work out the columns of
logical `B` that it is supposed to be gathering, and use that information to decode which pixels it needs to gather, from which input channels etc.

## What the SASS showed

The loop over `K` steps down the columns of `B`, 8 rows at a time. Every time the loop begins, we need to calculate which filter input channel we are handling, as well as
position in the filter:

```cuda
for (unsigned k_idx = 0; k_idx < K; k_idx += 8) {
  ...
  
  // logical B row -> (in_channel, filter_y, filter_x). Depends only on k, not on i.
  const unsigned global_b_row = threadIdx.y + k_idx;
  const bool row_ok = global_b_row < filter_size * filter_size * in_channels; // check we haven't landed in the padding
  const unsigned in_channel = global_b_row / (filter_size * filter_size);
  const unsigned filter_idx = global_b_row % (filter_size * filter_size);
  const unsigned filter_x   = filter_idx % filter_size;
  const unsigned filter_y   = filter_idx / filter_size;

  ...
}
```
This was the way I ended up writing it the first time. I figured that the compiler would store the result of `(filter_size * filter_size)`, and this index maths would be cheap
enough, but it's worth checking these things manually. I found where the start of the loop was in SASS by checking for the `BRA` instruction near the end that jumped to a lower
address. This is the start of the k-loop, and therefore our starting point.

## Loop Invariance

The first thing of note was that the compiler hoisted the loop-independent index maths out of the loop. `image_idx` and `pixel_idx`/`pixel_x`/`pixel_y` depend only on the thread and block index, not on `k_idx`:

```cuda
const unsigned image_idx = global_b_col / output_image_size_flat;       // inside the k-loop in the cuda source code
const unsigned pixel_idx = (global_b_col + i) % output_image_size_flat;
const unsigned pixel_x   = pixel_idx % output_image_size;
const unsigned pixel_y   = pixel_idx / output_image_size;
```

Every unsigned division starts with an `I2F.U32.RP` of the divisor, so you can see where each one landed. Kernel parameters live in constant bank 0 from offset `0x160`, so `c[0x0][0x190]` and `c[0x0][0x194]` are `output_image_size` and `output_image_size_flat`:

```asm
/*00b0*/  I2F.U32.RP R6,  c[0x0][0x194]   // ÷ output_image_size_flat  - before the loop
/*0130*/  I2F.U32.RP R7,  c[0x0][0x190]   // ÷ output_image_size       - before the loop
          ...
/*0ae0*/  I2F.U32.RP R27, UR5             // ÷ filter_size²            - first instruction of the k-loop
          ...
/*3480*/  BRA 0xae0                       // k-loop back-edge
```

The pixel divisions run once per thread. The `filter_size` divisions can't be hoisted, because
their dividend depends on `k_idx`, and they run on every iteration.

## Removing Unnecessary divisions

Each of the runtime divisions (e.g. for calculating the input channel) costs approximately 18 instructions, since GPUs typically have no integer division unit. Therefore, each
divisor has to be cast into float and its reciprocal is taken on the special function unit (`MUFU.RCP`), then refined with a Newton step.

To address this, I changed the `filter_size` parameter from a runtime argument to the kernel into a template parameter. Beforehand, the SASS for computing `in_channel` takes
18 instructions:

```asm
/*0ae0*/  I2F.U32.RP   R27, UR5                    // float(d), rounded up      (d = filter_size², in UR5)
/*0af0*/  IADD3        R31, RZ, -UR5, RZ           // -d
/*0b00*/  IADD3        R26, R0, R19, RZ            // n = global_b_row = B_row + k_idx
/*0b10*/  ISETP.NE.U32.AND P2, PT, RZ, UR5, PT     // P2 = (d != 0)
/*0b40*/  MUFU.RCP     R27, R27                    // ≈ 1/d
/*0b60*/  IADD3        R24, R27, 0xffffffe, RZ     // ×2³² via exponent bits, nudged down
/*0b70*/  F2I.FTZ.U32.TRUNC.NTZ R25, R24           // r ≈ 2³²/d
/*0b80*/  MOV          R24, RZ                     // low half of the 64-bit addend R24:R25
/*0b90*/  IMAD         R31, R31, R25, RZ           // e = -d·r  (error)
/*0ba0*/  IMAD.HI.U32  R25, R25, R31, R24          // r' = r + hi(r·e)   (Newton step)
/*0bb0*/  IMAD.HI.U32  R28, R25, R26, RZ           // q = hi(r'·n)       (estimate)
/*0bc0*/  IADD3        R25, -R28, RZ, RZ           // -q
/*0bd0*/  IMAD         R24, R25, UR5, R26          // rem = n - q·d
/*0bf0*/  ISETP.GE.U32.AND P0, PT, R24, UR5, PT    // rem >= d ?
/*0c10*/  @P0 IADD3    R24, R24, -UR5, RZ          //   rem -= d
/*0c20*/  @P0 IADD3    R28, R28, 0x1, RZ           //   q++
/*0c30*/  ISETP.GE.U32.AND P1, PT, R24, UR5, PT    // rem >= d ?
/*0c80*/  @P1 IADD3    R28, R28, 0x1, RZ           //   q++
/*0c90*/  @!P2 LOP3.LUT R28, RZ, UR5, RZ, 0x33, !PT // d == 0 → q = 0xFFFFFFFF
                                                   // R28 = in_channel
```
The ÷ `filter_size` division for `filter_y` is a second chain of the same shape (it starts at 0b30, interleaved with the first). Each `%` reuses its quotient and costs 2 more instructions (`IADD3` + `IMAD`). That's `2 × 18 + 2 × 2 = 40`.

Afterwards (`filter_size = 5`), all four values take just 6 instructions, compared with ~40 before.

```asm
IADD3         R26, R0, R19, RZ           // n = global_b_row = B_row + k_idx (not part of the division)
IMAD.WIDE.U32 R24, R26, 0x51eb851f, RZ   // R25:R24 = n · ⌈2³⁵/25⌉   (64-bit product)
SHF.R.U32.HI  R29, RZ, 0x3, R25          // in_channel = high word >> 3  → n·m >> 35 = n / 25
IMAD          R27, R29, -0x19, R26       // filter_idx = n − 25 · in_channel
IMAD.WIDE.U32 R24, R27, -0x33333333, RZ  // filter_idx · 0xCCCCCCCD = ⌈2³⁴/5⌉
SHF.R.U32.HI  R24, RZ, 0x2, R25          // filter_y = high word >> 2  → /5
IMAD          R27, R24, -0x5, R27        // filter_x = filter_idx − 5 · filter_y
```

With the divisor known at compile time, the compiler picks a multiplier that gives the exact quotient, without needing to do any corrections on-the-fly.

## How much of a difference does it make?

Profiled with Nsight compute, comparing the before and after builds on conv2, the heaviest layer (5×5 filter, 96 channels in, 256 channels out):

| conv2                              | before | after | change |
|------------------------------------|--------|-------|--------|
| duration                           | 25.2ms  | 23.1ms  | −8%    |
| instructions issued                | 2,349,466,368 | 2,230,003,872      | −5%    |
| warp cycles per issued instruction | 6.60   | 6.37  | −3.5%  |
| ↳ stall: long scoreboard           | 0.85   | 0.64  |        |
| ↳ stall: not selected              | 1.81   | 1.77  |        |

The 3×3 layers (conv3–5) improved by around 5%.

Registers per thread, theoretical and achieved occupancy are identical in both builds, so kernel time scales with instructions issued × cycles per instruction. Nsight compute
shows that 5% fewer instructions were issued, mostly achieved by removing the division/correction chains from the start of the k-loop. That also means we spend less time waiting
for memory loads since we can compute the address more quickly (i.e. without waiting for slow divisions). This could be improved further with a second shared memory buffer
so that we can load from global memory whilst the compute units are doing FFMAs with the data already in shared memory (overlap compute with loads). The warp scheduler still only
issuse on 63% of cycles, so the kernel is latency-bound rather than compute-bound.

