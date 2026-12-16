Needs a write-up

During training phase, we can manage around 572 images per second, which works out to 3.9TFLOP/s of training compute. This is around 40% of the peak FP32 flops achieveable. We could do a lot better if we managed to use the tensor cores.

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

Afterwards (filter_size = 5), all four values take just 6 instructions, compared with ~40 before.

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

Profiled with Nsight Compute (clocks locked to base), comparing the before and after builds on conv2, the heaviest layer (5×5, 96 → 256 channels):

| conv2                              | before | after | change |
|------------------------------------|--------|-------|--------|
| duration                           | 25.2ms  | 23.1ms  | −8%    |
| instructions issued                | 2,349,466,368 | 2,230,003,872      | −5%    |
| warp cycles per issued instruction | 6.60   | 6.37  | −3.5%  |
| ↳ stall: long scoreboard           | 0.85   | 0.64  |        |
| ↳ stall: not selected              | 1.81   | 1.77  |        |

The 3×3 layers (conv3–5) improved by around 5%.

Registers per thread, theoretical and achieved occupancy are identical in both builds, so kernel time scales with instructions issued × cycles per instruction, and the two effects account for the whole speedup:

$$
0.95 \times \frac{6.37}{6.60} \approx 0.917 \quad\Rightarrow\quad \text{about } 8\% \text{ faster}
$$

- **Fewer instructions (~5%).** The division chains are gone. The GPU issues one instruction per
  cycle, so fewer instructions means less time.
- **Less waiting (~3.5%).** Mostly less waiting on global memory (long scoreboard: 0.85 → 0.64).
  Likely reason: the loads need the division results for their addresses, so they now start earlier.

Memory throughput rose ~5% too, but only because the same data moved in less time.

The kernel still waits a lot on global memory: it loads a tile, then computes, never both at once.
Next step: overlap them with double buffering (`cp.async`).
