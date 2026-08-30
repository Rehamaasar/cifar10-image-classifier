# CIFAR-10 Image Classifier with PyTorch

A convolutional neural network (CNN) built with PyTorch for image classification on the CIFAR-10 dataset.

This project explores the progression from a basic fully connected neural network to a CNN with data augmentation, resulting in improved classification performance.

## Results

| Model | Test Accuracy |
|---|---:|
| Fully Connected Neural Network | ~44% |
| CNN - 5 Epochs | 70.50% |
| CNN + Data Augmentation - 5 Epochs | 68.10% |
| CNN + Data Augmentation - 15 Epochs | **74.52%** |

## Model Architecture

The final CNN uses:

- Convolutional layer: 3 → 32 channels
- ReLU activation
- Max pooling
- Convolutional layer: 32 → 64 channels
- ReLU activation
- Max pooling
- Flatten layer
- Fully connected layer: 4096 → 128
- ReLU activation
- Output layer: 128 → 10 classes

## Data Augmentation

The training pipeline uses:

- Random horizontal flipping
- Random cropping with padding
- Tensor conversion

Augmentation helps the model generalize by exposing it to modified versions of the training images.

## CIFAR-10 Classes

The model predicts one of 10 classes:

- Airplane
- Automobile
- Bird
- Cat
- Deer
- Dog
- Frog
- Horse
- Ship
- Truck

## Project Structure

```text
cifar10-image-classifier/
├── examples/
│   └── my_image.jpg
├── train.py
├── predict.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository and install the dependencies:

```bash
pip install -r requirements.txt
```

## Training

Run:

```bash
python train.py
```

The CIFAR-10 dataset is downloaded automatically by torchvision.

The trained model is saved locally as:

```text
cifar10_cnn.pth
```

## Custom Image Prediction

Place an image inside the `examples` directory.

Then run:

```bash
python predict.py
```

The image is resized to 32×32 pixels before being passed to the CNN.

Because the model was trained on CIFAR-10, predictions on high-resolution real-world images may be less accurate than predictions on CIFAR-10 test images.

## What I Learned

Through this project I practiced:

- PyTorch tensors
- Neural networks
- Convolutional neural networks
- Forward propagation
- Loss calculation
- Backpropagation
- Gradient-based optimization
- Training and evaluation loops
- Data augmentation
- Saving and loading model weights
- Image preprocessing
- Inference on unseen images

## Best Result

**74.52% test accuracy on CIFAR-10**