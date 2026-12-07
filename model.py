import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================
# Custom CNN Model for Emotion Detection
# ============================================
class EmotionDetectorCNN(nn.Module):
    def __init__(self, num_classes=2):
        """
        Args:
            num_classes: Number of emotion classes
        """
        super().__init__()
        
        # Feature extraction layers
        self.features = nn.Sequential(
            # ConvBlock 1: Low-level features
            nn.Conv2d(1, 32, kernel_size=3, padding=1),  # 128x128 -> 128x128 (padded)
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 128x128 -> 64x64
            
            # ConvBlock 2: Mid-level features
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 64x64 -> 32x32
            
            # ConvBlock 3: Higher-level features
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 32x32 -> 16x16
            
            # ConvBlock 4: Highest-level features
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 16x16 -> 8x8
            
            # ConvBlock 5: Final features before FC
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.5),  # Reduce overfitting
            nn.Linear(512 * 8 * 8, 256),  # FC layer
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        """
        Args:
            x: Input tensor of shape [batch_size, 1, height, width]
        Returns:
            Output logits for classification
        """
        x = self.features(x)
        x = self.classifier(x)
        return x
    