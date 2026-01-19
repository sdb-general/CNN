#include "CIFARImage.h"
#include <iostream>
#include "Tensor.h"
#include "Convolution.h"
#include "Linear.h"
#include "ReLU.h"
#include "Loss.h"
#include "Pool.h"
#include "Utils.h"

/*
  We have begun with writing each image one after another, r then g then b

  We need to copy over to device. 

  Best if we had each channel in one massive array first

*/

int main() {
  // // assumes top level
  // CIFAR::Image images(10000);
  // bool success = CIFAR::ReadFromFile( (char*)"./cifar-10-binary/cifar-10-batches-bin/data_batch_1.bin", images );
  // images.ConvertToFloat();

  // Tensor<float> data(10000, 32, 32, 3);
  // data.CopyToDevice(images.f_data);

  // assert(data._num_images == 10000);

  // Tensor<float> labels(10000, 10, 1, 1);
  // labels.CopyToDevice(images.f_labels);

  // Convolution2D<float> k1(3,6,5, true); k1.RandomFill();
  // Convolution2D<float> k2(6,16,5, true); k2.RandomFill();
  // Linear2D<float> linear1(400,120); linear1.RandomFill();
  // Linear2D<float> linear2(120,84);  linear2.RandomFill();
  // Linear2D<float> linear3(84,10);   linear3.RandomFill();
  // data._batch_size = 32;
  // labels._batch_size = 32;

  // Tensor<float> data_mini_batch  = data.GetMiniBatch(0);
  // Tensor<float> label_mini_batch = labels.GetMiniBatch(0);

  // // giving it all these different arrays so we can reuse them
  // // when it comes to actual training time
  // Tensor<float> output1 = k1(data_mini_batch);
  // Tensor<float> output2 = MaxPool2D(output1);
  // Tensor<float> output3 = k2(output2);
  // Tensor<float> output4 = MaxPool2D(output3);
  // Tensor<float> output5 = linear1(output4);
  // Tensor<float> output6 = linear2(output5);
  // Tensor<float> output7 = linear3(output6);
  // ReLU(output7);

  // Tensor<float> tensor_loss = MSELossDeriv(output7, label_mini_batch);
  // tensor_loss.CopyToHost();
  // // Tensor<float> loss7 = linear3.Backward(output6, tensor_loss);

  // auto loss = MSELoss(output7, label_mini_batch);
  // std::cout << "Loss was " << loss << "\n";

  // data.Clear();
  // labels.Clear();
  // k1.Clear();
  // k2.Clear();
  // linear1.Clear();
  // linear2.Clear();
  // linear3.Clear();
  // output1.Clear();
  // output2.Clear();
  // output3.Clear();
  // output4.Clear();
  // output5.Clear();
  // output6.Clear();
  // output7.Clear();

  // tensor_loss.Clear();
  // // loss7.Clear();

  // return 0;
}
