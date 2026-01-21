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

Input will be (number of inputs) × (input height) × (input width) × (input channels) 
Number of input channels will be 3 for the CIFAR dataset (r,g,b).


# The Tensor class


# Performance


# Debugging

use `set cuda break_on_launch application` to always get a breakpoint in the cuda kernel

# TESTING


# NEXT FEATURES
  - adding in bias
  - adding in training

# Stuff to think about in the future
  - when the images are large enough, we may have to move data between host and device
      to prevent running out of device memory
  - Do we gain performance by explicitly marking every tensor device array as `__restrict__`?

  - We can declare template specialisations in the header file, so we can write specialised kernels for 
      parameters like stride and input width without having to write a really longer header!! The 
			implementations can all go in the source files!!

  - We have come up with the stupidest possible cache line padding strategy, which is to make sure 
     that every row is at least 32 floats wide, padded with zeros. We could definitely make combine
     some logical rows together into a multiple of a cache line
