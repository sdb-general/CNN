import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
grad_out1 = None
grad_out2 = None
grad_out3 = None
grad_out4 = None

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

class Net(nn.Module):
  def __init__(self):
    super().__init__()
    self.fc1 = nn.Linear(80, 40, bias=False)
    self.fc2 = nn.Linear(40, 10, bias=False)

  def forward(self, x):
    x = F.relu(self.fc1(x))
    x = self.fc2(x)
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
  printTensor(net.fc1.weight, "fc1")
  printTensor(net.fc2.weight, "fc2")

  # 8 images, 3 channels, 32 * 32
  x = torch.randn([2,1,80,1], requires_grad=True)
  x = torch.flatten(x,1) # flatten all dims except batch
  printTensor(x, "input_tensor")

  y = torch.randn([2,10])
  printTensor(y, "y_correct")

  out1 = net.fc1(x)
  out2 = F.relu(out1)
  out3 = net.fc2(out2)
  out4 = F.relu(out3)

  printTensor(out4, "output_tensor")
  out1.register_hook(hook1)
  out2.register_hook(hook2)
  out3.register_hook(hook3)
  out4.register_hook(hook4)

  loss_fcn = nn.MSELoss()

  loss_tensor = loss_fcn(out4, y)
  printTensor(loss_tensor, "loss_tensor")
  loss_tensor.backward()

  printTensor(grad_out1, "grad_out1")
  printTensor(grad_out2, "grad_out2")
  printTensor(grad_out3, "grad_out3")
  printTensor(grad_out4, "grad_out4")

  printTensor(net.fc1.weight.grad, "fc1_grad")
  printTensor(net.fc2.weight.grad, "fc2_grad")
  pass

if __name__ == "__main__":
  main()
