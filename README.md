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

How to pick the height and width of the feature map? And the number of channels?
The weights of each convolutional are important too. How do we learn them?