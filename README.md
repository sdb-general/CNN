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

For now we avoid templating, apart image height/width. The datatype will be char everywhere, since 
that's what we read from the CIFAR dataset.

We need to get the CIFAR data into tensor form, on the device, that means:

Allocating enough space on the device to copy the raw data into (remember we need to )

# Performance

Memory is going to be the big hold-up. 

Look into using constant memory for the kernels

# Debugging

use `set cuda break_on_launch application` to always get a breakpoint in the cuda kernel
