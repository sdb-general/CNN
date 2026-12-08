"""
Preprocess ILSVRC2012 into fixed-size binary files for the C++ loader (src/ImageNetLoader.h).

Expects the usual folder-per-class layout for both splits:

    <root>/train/n01440764/*.JPEG
    <root>/val/n01440764/*.JPEG

The raw val/ download is one flat folder: sort it into class folders first (the widely used
valprep.sh does this). Class indices are the sorted synset folder names, 0..999, the same
order as torchvision's ImageFolder, so the labels line up with PyTorch.

Every image is converted to RGB, its shorter side resized to 256 (bilinear), centre-cropped
to 256 x 256 and stored as uint8, HWC. Per split this writes:

    <out>/<split>_images.u8    N x 256 x 256 x 3 uint8   (train: ~250 GB, val: ~10 GB)
    <out>/<split>_labels.i32   N int32
    <out>/<split>_meta.txt     "N 256"
    <out>/synsets.txt          class index -> synset id, one per line

Decoding runs on every core; the workers write straight into the output file.

    python scripts/preprocess_imagenet.py --root /path/to/ILSVRC2012 --out data/imagenet
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
from PIL import Image

SIZE = 256

_images = None   # each worker's view of the output file


def list_split(split_dir):
  classes = sorted(d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d)))
  if len(classes) != 1000:
    raise SystemExit(f"{split_dir}: expected 1000 class folders, found {len(classes)} "
                     "(is val/ still flat? sort it into class folders first)")
  items = []
  for label, wnid in enumerate(classes):
    folder = os.path.join(split_dir, wnid)
    for name in sorted(os.listdir(folder)):
      items.append((os.path.join(folder, name), label))
  return classes, items


def load(path):
  img = Image.open(path).convert("RGB")
  w, h = img.size
  scale = SIZE / min(w, h)
  img = img.resize((max(SIZE, round(w * scale)), max(SIZE, round(h * scale))), Image.BILINEAR)
  w, h = img.size
  left, top = (w - SIZE) // 2, (h - SIZE) // 2
  return np.asarray(img.crop((left, top, left + SIZE, top + SIZE)), dtype=np.uint8)


def init_worker(path, n):
  global _images
  _images = np.memmap(path, dtype=np.uint8, mode="r+", shape=(n, SIZE, SIZE, 3))


def work(task):
  i, path = task
  _images[i] = load(path)
  return i


def process(split, root, out, workers):
  classes, items = list_split(os.path.join(root, split))
  n = len(items)
  print(f"{split}: {n} images")

  images_path = os.path.join(out, f"{split}_images.u8")
  np.memmap(images_path, dtype=np.uint8, mode="w+", shape=(n, SIZE, SIZE, 3)).flush()   # allocate
  np.array([label for _, label in items], dtype=np.int32).tofile(os.path.join(out, f"{split}_labels.i32"))

  tasks = ((i, path) for i, (path, _) in enumerate(items))
  with Pool(workers, initializer=init_worker, initargs=(images_path, n)) as pool:
    for done, _ in enumerate(pool.imap_unordered(work, tasks, chunksize=64), 1):
      if done % 20000 == 0 or done == n:
        print(f"  {split}: {done}/{n}", flush=True)

  with open(os.path.join(out, f"{split}_meta.txt"), "w") as f:
    f.write(f"{n} {SIZE}\n")
  return classes


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--root", required=True, help="folder holding train/ and val/")
  parser.add_argument("--out", default=os.path.join("data", "imagenet"))
  parser.add_argument("--workers", type=int, default=os.cpu_count())
  parser.add_argument("--splits", nargs="+", default=["val", "train"])
  args = parser.parse_args()
  os.makedirs(args.out, exist_ok=True)

  classes = None
  for split in args.splits:
    split_classes = process(split, args.root, args.out, args.workers)
    if classes is not None and split_classes != classes:
      raise SystemExit("train/ and val/ have different class folders")
    classes = split_classes

  with open(os.path.join(args.out, "synsets.txt"), "w") as f:
    f.write("\n".join(classes) + "\n")


if __name__ == "__main__":
  main()
