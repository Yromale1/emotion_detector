import os
import torch
import torch.nn as nn
from torchvision import datasets
from torchvision.transforms.v2 import Compose, Resize, RandomHorizontalFlip, Normalize, RandomRotation, RandomResizedCrop, ToImage, ToDtype, Grayscale
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from model import EmotionDetectorCNN
from train import train_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_transform = Compose([
    Resize([128, 128]),
    RandomHorizontalFlip(p=0.5),
    RandomRotation(degrees=30),
    ToImage(), 
    ToDtype(torch.float32, scale=True),
    Grayscale(num_output_channels=1),
    Normalize((0.5,), (0.5,)),
])

test_transform = Compose([
    Resize([128, 128]),
    ToImage(), 
    ToDtype(torch.float32, scale=True),
    Grayscale(num_output_channels=1),
    Normalize((0.5,), (0.5,)),
])

train_data = datasets.ImageFolder("data/train", transform=train_transform)
test_data = datasets.ImageFolder("data/test", transform=test_transform)

labels = train_data.classes

print(train_data)
print(test_data)

# figure = plt.figure(figsize=(8, 8))
# cols, rows = 3, 3
# for i in range(1, cols * rows + 1):
#     sample_idx = torch.randint(len(train_data), size=(1,)).item()
#     img, label = train_data[sample_idx]
#     figure.add_subplot(rows, cols, i)
#     plt.title(labels[label])
#     plt.axis("off")
#     plt.imshow(img[0], cmap="gray")
# plt.show()

train_dataloader = DataLoader(
    train_data,
    batch_size=64,
    shuffle=True,
    num_workers=8,
    pin_memory=True,    
)

test_dataloader = DataLoader(
    test_data,
    batch_size=64,
    shuffle=False,
    num_workers=8,
    pin_memory=True,
)

model = EmotionDetectorCNN(num_classes=len(labels)).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-4)

history = train_model(
    model=model,
    train_loader=train_dataloader,
    val_loader=test_dataloader,
    criterion=criterion,
    optimizer=optimizer,
    device=device,
    epochs=100,    
)

os.makedirs('plots', exist_ok=True)

figure = plt.figure(figsize=(12, 6))

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)

ax1.plot(history['train_loss'], label='Train Loss', linewidth=2)
ax1.plot(history['val_loss'], label='Val Loss', linewidth=2, linestyle='--')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title('Training & Validation Loss')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(history['train_acc'], label='Train Acc', linewidth=2)
ax2.plot(history['val_acc'], label='Val Acc', linewidth=2, linestyle='--')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy (%)')
ax2.set_title('Training & Validation Accuracy')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.savefig('plots/training_history.png', dpi=150, bbox_inches='tight')
print(f"Plot saved to: plots/training_history.png")