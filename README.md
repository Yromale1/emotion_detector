# Emotion Detector Project

A deep learning-based emotion detection system using CNN for facial expression analysis.

## Features

- **CNN Architecture**: Multi-layer convolutional neural network for emotion classification
- **Face Detection**: OpenCV FaceDetectorYN with Yunet ONNX model
- **Real-time Processing**: Continuous video frame processing pipeline
- **Facial Analysis**: Automatic face detection, cropping, and grayscale conversion

## Project Structure

```
emotion_detector/
├── server.py           # Main application server
├── README.md           # This file
├── models/             # Pre-trained models (if any)
└── data/               # Dataset files
```

## Installation

### Prerequisites

- Python 3.8+
- OpenCV (`cv2`)
- PyTorch (`torch`)
- Torchvision
- ONNX Runtime

### Install Dependencies

```bash
pip install opencv-python torch torchvision onnx-runtime
```

### Install FaceDetector

```bash
curl -L -o ./yunet/face_detection_yunet_2023mar.onnx \
  "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
```

## Usage

### Train model

```bash
python train.py
```

### Run Server

```bash
python server.py
```

### Expected Output

The server will:
1. Open a video capture device
2. Detect faces in each frame
3. Apply emotion detection CNN
4. Display bounding boxes around detected faces

## Architecture

### CNN Model (`EmotionDetectorCNN`)

```
Input: [batch_size, 1, height, width]
├── ConvBlock 1: 1→32 channels (64x64)
├── ConvBlock 2: 32→64 channels (32x32)
├── ConvBlock 3: 64→128 channels (16x16)
├── ConvBlock 4: 128→256 channels (8x8)
└── ConvBlock 5: 256→512 channels
    └── Fully Connected Classifier → num_classes
```

**Key Components:**
- Batch normalization at each layer
- Dropout (p=0.5, p=0.3) for regularization
- ReLU activation functions

### Face Detection Pipeline

```python
1. Read video frame
2. Set input size for detector
3. Rotate frame (90 degrees) 
4. Detect faces using Yunet ONNX model
5. Crop and process each face
6. Convert to grayscale for CNN inference
```

## Configuration

### FaceDetector Parameters

```python
face_detector = cv2.FaceDetectorYN(
    "yunet/face_detection_yunet_2023mar.onnx",
    (1920, 1080),          # Input resolution
    score_threshold=0.5,   # Detection confidence threshold
    nms_threshold=0.3,     # Non-maximum suppression
    top_k=5000            # Maximum faces to keep
)
```

### CNN Model Parameters

```python
model = EmotionDetectorCNN(num_classes=7)  
```

## Troubleshooting

### Common Errors

#### "No faces detected"
- Increase `score_threshold` sensitivity or reduce it

#### OpenCV version compatibility
- FaceDetectorYN requires OpenCV 4.5+

## License

MIT License

## Author

Amory Hervet