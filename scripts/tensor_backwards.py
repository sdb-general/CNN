import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)

class Net(nn.Module):
  def __init__(self):
    super().__init__()
    self.conv1 = nn.Conv2d(3, 6, 5, stride=1, bias=False)
    self.conv2 = nn.Conv2d(6, 8, 5, stride=1, bias=False)
    self.pool = nn.MaxPool2d(2, 2)

  def forward(self, x):
    x = F.relu(self.conv1(x))
    # x = self.pool(x)
    # x = F.relu(self.conv2(x))
    # x = self.pool(x)
    return x
    # return self.conv1(x)

def printTensor(tensor, name):
  return
  total_size = len(tensor.flatten().tolist())
  print(f"{name}. Shape {tensor.shape}, total size {total_size}")
  formatted = "static std::unique_ptr<float[], CustomDeleter>" + name + "(new float[" + str(total_size) + "]{" + ", ".join(map(str, tensor.flatten().tolist())) + "});"
  print(formatted)


def main():
  net = Net()

  # print out two convolutions and two linear layers
  printTensor(net.conv1.weight, "conv1")

  # 8 images, 3 channels, 32 * 32
  x = torch.randn([2,3,32,32], requires_grad=True)
  printTensor(x, "input_tensor")

  y = torch.randn([2,6,28,28])
  printTensor(y, "y_correct")

  final_output = net(x)
  final_output.retain_grad()
  printTensor(final_output, "output_tensor")

  loss_fcn = nn.MSELoss()

  loss_tensor = loss_fcn(final_output, y)
  printTensor(loss_tensor, "loss_tensor")
  loss_tensor.backward()

  pass


if __name__ == "__main__":
  main()
