import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)

'''
This was the generator for the main unit test, but it's since been deleted
'''

class Net(nn.Module):
  def __init__(self):
    super().__init__()
    self.conv1 = nn.Conv2d(3, 6, 5, stride=2, bias=False)
    self.pool = nn.MaxPool2d(2, 2)
    self.conv2 = nn.Conv2d(6, 16, 5, stride=2, bias=False)
    self.fc1 = nn.Linear(16, 120, bias=False)
    self.fc2 = nn.Linear(120, 84, bias=False)

  def forward(self, x):
    print("+++++++BEGIN FORWARD PASS+++++++")
    x = F.relu(self.conv1(x))
    print(f"after first conv, shape is {x.shape}")
    x = self.pool(x)
    print(f"after first pool, shape is {x.shape}")
    x = F.relu(self.conv2(x))
    print(f"after 2nd   conv, shape is {x.shape}")
    x = self.pool(x)
    print(f"after 2nd   pool, shape is {x.shape}")
    x = torch.flatten(x, 1) # flatten all dimensions except batch
    print("+++++++END   FORWARD PASS+++++++")
    return x

def printTensor(tensor, name):
  total_size = len(tensor.flatten().tolist())
  print(f"{name}. Shape {tensor.shape}, total size {total_size}")
  formatted = "static std::unique_ptr<float[], CustomDeleter>" + name + "(new float[" + str(total_size) + "]{" + ", ".join(map(str, tensor.flatten().tolist())) + "});\n"
  print(formatted)

def main():
  net = Net()

  # print out two convolutions and two linear layers
  printTensor(net.conv1.weight, "conv1")
  printTensor(net.conv2.weight, "conv2")

  # 8 images, 3 channels, 32 * 32
  x = torch.randn([8,3,32,32])
  printTensor(x, "input_tensor")

  final_output = net(x)
  printTensor(final_output, "output_tensor")

if __name__ == "__main__":
  main()
