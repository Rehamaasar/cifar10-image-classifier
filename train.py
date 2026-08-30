import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader



# -----------------------------
# 1. Convert images to tensors
# -----------------------------

train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor()
])

test_transform = transforms.ToTensor()


# -----------------------------
# 2. Training dataset
# -----------------------------

train_dataset = datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
   transform=train_transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

print("Number of training images:", len(train_dataset))

image, label = train_dataset[0]

print("Image shape:", image.shape)
print("Label:", label)


# -----------------------------
# 3. CNN model
# -----------------------------

class ImageClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(

            nn.Conv2d(
                in_channels=3,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Flatten(),

            nn.Linear(
                64 * 8 * 8,
                128
            ),

            nn.ReLU(),

            nn.Linear(
                128,
                10
            )
        )

    def forward(self, x):
        return self.network(x)


# -----------------------------
# 4. Create model
# -----------------------------

model = ImageClassifier()

print(model)


# -----------------------------
# 5. Loss function
# -----------------------------

loss_function = nn.CrossEntropyLoss()


# -----------------------------
# 6. Optimizer
# -----------------------------

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# -----------------------------
# 7. Training
# -----------------------------

for epoch in range(15):

    total_loss = 0

    for images, labels in train_loader:

        predictions = model(images)

        loss = loss_function(
            predictions,
            labels
        )

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)

    print(
        f"Epoch {epoch + 1}, "
        f"Loss: {average_loss:.4f}"
    )


# -----------------------------
# Save trained model
# -----------------------------

torch.save(
    model.state_dict(),
    "cifar10_cnn.pth"
)

print("Model saved!")

# -----------------------------
# 8. Test dataset
# -----------------------------

test_dataset = datasets.CIFAR10(
    root="./data",
    train=False,
    download=True,
    transform=test_transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)


# -----------------------------
# 9. Evaluate model
# -----------------------------

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        predictions = model(images)

        predicted_classes = predictions.argmax(
            dim=1
        )

        total += labels.size(0)

        correct += (
            predicted_classes == labels
        ).sum().item()


accuracy = 100 * correct / total

print(
    f"Test Accuracy: {accuracy:.2f}%"
)

class_names = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck"
]

# Get one batch from the test dataset
images, labels = next(iter(test_loader))

# Predict
with torch.no_grad():
    outputs = model(images)
    predictions = outputs.argmax(dim=1)

# Show first image
image = images[0]

# PyTorch stores images as [channels, height, width]
# Matplotlib expects [height, width, channels]
image = image.permute(1, 2, 0)

plt.imshow(image)

plt.title(
    f"Predicted: {class_names[predictions[0]]} | "
    f"Actual: {class_names[labels[0]]}"
)

plt.axis("off")
plt.show()