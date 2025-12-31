import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
grad_out1 = None
grad_out2 = None
grad_out3 = None
grad_out4 = None
grad_out5 = None
grad_out6 = None

def hook1(grad):
  global grad_out1
  grad_out1 = grad

def hook2(grad):
  global grad_out2
  grad_out2 = grad

def hook3(grad):
  global grad_out3
  grad_out3 = grad

def hook4(grad):
  global grad_out4
  grad_out4 = grad

def hook5(grad):
  global grad_out5
  grad_out5 = grad

def hook6(grad):
  global grad_out6
  grad_out6 = grad

class Net(nn.Module):
  def __init__(self):
    super().__init__()
    self.conv1 = nn.Conv2d(3, 6, 5, stride=3, bias=False)
    self.conv2 = nn.Conv2d(6, 8, 5, stride=1, bias=False)
    self.pool = nn.MaxPool2d(2, 2)

  def forward(self, x):
    x = F.relu(self.conv1(x))
    x = self.pool(x)
    x = F.relu(self.conv2(x))
    x = self.pool(x)
    return x

def printTensor(tensor, name):
  # return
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
  x = torch.randn([2,3,32,32], requires_grad=True)
  printTensor(x, "input_tensor")

  y = torch.randn([2,8,5,5])
  printTensor(y, "y_correct")

  out1 = net.conv1(x)
  out2 = F.relu(out1)
  out3 = net.pool(out2)
  out4 = net.conv2(out3)
  out5 = F.relu(out4)
  out6 = net.pool(out5)
  # out4 = net(x)
  out6.retain_grad()
  printTensor(out6, "output_tensor")

  out1.register_hook(hook1)
  out2.register_hook(hook2)
  out3.register_hook(hook3)
  out4.register_hook(hook4)
  out5.register_hook(hook5)
  out6.register_hook(hook6)

  loss_fcn = nn.MSELoss()

  loss_tensor = loss_fcn(out6, y)
  printTensor(loss_tensor, "loss_tensor")
  loss_tensor.backward()

  printTensor(grad_out3, "grad_after_k2")
  printTensor(grad_out4, "grad_before_k2")
  printTensor(grad_out6, "grad_before_pool")

  printTensor(net.conv1.weight.grad, "conv1_grad")
  printTensor(net.conv2.weight.grad, "conv2_grad")
  pass

if __name__ == "__main__":
  main()
