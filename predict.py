import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image


# -----------------------------
# 1. CNN architecture
# -----------------------------

class ImageClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(

            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Flatten(),

            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),

            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.network(x)


# -----------------------------
# 2. Class names
# -----------------------------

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


# -----------------------------
# 3. Load trained model
# -----------------------------

model = ImageClassifier()

model.load_state_dict(
    torch.load(
        "cifar10_cnn.pth",
        weights_only=True
    )
)

model.eval()


# -----------------------------
# 4. Prepare custom image
# -----------------------------

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor()
])

Image.open("examples/my_image.jpg").convert("RGB")

image_tensor = transform(image)


# -----------------------------
# 5. Add batch dimension
# -----------------------------

image_tensor = image_tensor.unsqueeze(0)


# -----------------------------
# 6. Predict
# -----------------------------

with torch.no_grad():

    output = model(image_tensor)

    predicted_class = output.argmax(dim=1).item()


print(
    "Prediction:",
    class_names[predicted_class]
)