We need to design:

We will first target the CIFAR10 dataset (downloaded already), which are stored
(https://www.cs.toronto.edu/~kriz/cifar.html) as 1 byte for the label, then
1024 bytes for each subsequent channel.


# Convolutional layers

Input will be (number of inputs) × (input height) × (input width) × (input channels) 
Number of input channels will be 3 for the CIFAR dataset (r,g,b).

## Activation map


# The Tensor class


# Performance

Memory is going to be the big hold-up. 

Look into using constant memory for the kernels

# Debugging

use `set cuda break_on_launch application` to always get a breakpoint in the cuda kernel


# TESTING

Try and get the convolution working with the data imported from torch. Use a variety of block
sizes to make sure the logic is correct (and is resilient to handling different images)

# NEXT FEATURES
  - adding in bias
  - adding in training

# Stuff to think about in the future
  - when the images are large enough, we may have to move data between host and device
      to prevent running out of device memory
  - Do we gain performance by explicitly marking every tensor device array as `__restrict__`?