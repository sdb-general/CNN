We need to design:

  - A tensor class
  - Convolutional layers
  - Pooling layers
  - Fully connected layers

We will first target the CIFAR10 dataset (downloaded already), which are stored
(https://www.cs.toronto.edu/~kriz/cifar.html) as 1 byte for the label, then
1024 bytes for each subsequent channel.


# Convolutional layers

Input will be (number of inputs) × (input height) × (input width) × (input channels) 
Number of input channels will be 3 for the CIFAR dataset (r,g,b).

## Activation map

After the first convolutional layer, the image becomes abstracted to a feature map, i.e.
activation map, with shape:

(number of inputs) × (feature map height) × (feature map width) × (feature map channels)

The sizes of these will be set by the size of the kernel and the stride.

There are a number of things we also need to consider:
  - padding


# The Tensor class

We are making some changes. We are ditching the per-channel arrays and instead going to store

[r channel for image 0], [g channel for image 0], [b channel for image 0],
[r channel for image 1], [g channel for image 1], [b channel for image 1],
...

# Performance

Memory is going to be the big hold-up. 

Look into using constant memory for the kernels

# Debugging

use `set cuda break_on_launch application` to always get a breakpoint in the cuda kernel


# TESTING

Try and get the convolution working with the data imported from torch. Use a variety of block
sizes to make sure the logic is correct (and is resilient to handling different images)
