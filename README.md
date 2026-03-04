We need to design:

We will first target the CIFAR10 dataset (downloaded already), which are stored
(https://www.cs.toronto.edu/~kriz/cifar.html) as 1 byte for the label, then
1024 bytes for each subsequent channel.

# Immediate to-do list
  - We drop a lot of threads in the backprop

# Secondary to-do list
  - We could consolidate some of the headers for the unit tests, where the layers are identical
  - We should write a proper optimiser
  - To assist that, the Pooling, Linear and Convolutional layers should derive from the same class, so we
      can easily fetch the gradients
  

# Convolutional layers

# Performance
  - We discovered that there is no possible route to performance using normal convolution strategies
  - We need to tranpose each image into matrix multiplication
  - Since the backpropagation is also a convolution, the same is likely true there as well
  - This means a totally new data format, so that we can effectively batch the matrix multiplications together

```
[im0ch0, im1ch0, ..., im64ch0]
[im0ch1, im1ch1, ..., im64ch1]
[im0ch1, im1ch2, ..., im64ch2]
[im0ch1, im1ch3, ..., im64ch3]
```
  - This is what the structure should look like post-gemm
  - Most other things are the same, but notably we need to rewrite the pooling strategy
  - I also don't plan to change things back, so we need a new class like `TensorGEMM` that
    will handle this
  - I will probably make this a class that inherits, maybe even with virtual functions. But we
    can template to get rid of unnecessary vtable lookups

# Debugging

# TESTING
