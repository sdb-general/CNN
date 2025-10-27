import torch

torch.manual_seed(0)

def main():

  convolution = torch.nn.Conv2d(3,6,5,bias=False)
  print(f"Kernel. Shape {convolution.weight.shape}, Total size {len(convolution.weight.flatten().tolist())}")
  print( convolution.weight.flatten().tolist() )

  # 8 images, 3 channels, 32 * 32
  x = torch.randn([8,3,32,32])
  print(f"\ninput tensor. Shape: {x.shape}, Total size {len(x.flatten().tolist())}")
  print( x.flatten().tolist() )

  convolved = convolution(x)
  print(f"\noutput tensor. Shape: {convolved.shape}, Total size {len(convolved.flatten().tolist())}")
  print( convolved.flatten().tolist() )

  maxpool = torch.nn.MaxPool2d(2,2)
  maxpooled = maxpool(convolved)
  maxpooled = maxpool(maxpooled) # do it again
  print(f"\nTwice maxpooled tensor. Shape: {maxpooled.shape}, Total size {len(maxpooled.flatten().tolist())}")
  print(f"Shape after flattening: {torch.flatten(maxpooled, 1).shape}")
  print( maxpooled.flatten().tolist() )

  flattened = torch.flatten(maxpooled, 1)
  linear = torch.nn.Linear( flattened.shape[1], 150, bias=False )
  print(f"\nLinear matrix trafo. Shape: {linear.weight.shape}, total size {len(linear.weight.flatten().tolist())}")
  print( linear.weight.flatten().tolist() )

  # apply the linear trafo
  linearised = linear(flattened)
  print(f"\nlinearised tensor. Shape: {linearised.shape}, Total size {len(linearised.flatten().tolist())}")
  print( linearised.flatten().tolist() )




if __name__ == "__main__":
  main()