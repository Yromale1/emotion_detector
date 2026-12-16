import os
import time
import cv2
import torch
import torch.nn.functional as F
from torchvision.transforms import v2
import ps_drone3

from model import EmotionDetectorCNN

drone = ps_drone3.Drone()
drone.startup()

drone.reset()
while (drone.getBattery()[0]==-1): time.sleep(0.1)
print("Battery: "+str(drone.getBattery()[0])+"% "+str(drone.getBattery()[1]))
drone.useDemoMode(True)

drone.setConfigAllID()                              # Go to multiconfiguration-mode
drone.sdVideo()                                     # Choose lower resolution (try hdVideo())
drone.frontCam()                                    # Choose front view
CDC = drone.ConfigDataCount
while CDC==drone.ConfigDataCount: time.sleep(0.001) # Wait until it is done (after resync)
drone.startVideo()                                  # Start video-function
drone.showVideo()                                   # Display the video

IMC =    drone.VideoImageCount

labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

transform = v2.Compose([
    v2.ToImage(), 
    v2.Resize([128, 128], antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Grayscale(num_output_channels=1),
    v2.Normalize((0.5,), (0.5,)),
])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = EmotionDetectorCNN(num_classes=7).to(device)
checkpoint = torch.load("models/best.pt", weights_only=True)
print(f"Model accuracy: {checkpoint["val_acc"]}")
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

color_map = {'angry':(255,0,0), 'disgust':(100,0,255), 'fear':(255,128,0), 
             'happy':(0,255,0), 'neutral':(128,128,128), 'sad':(0,0,255), 'surprise':(0,255,255)}

face_detector = cv2.FaceDetectorYN.create(
    model="./yunet/face_detection_yunet_2023mar.onnx",
    config="",
    input_size=(1920, 1080),
    score_threshold=0.5,
    nms_threshold=0.3,
    top_k=5000
)

x1 = 0
y1 = 0
x2 = 1920
y2 = 1080

while True:
    try:
        while drone.VideoImageCount==IMC: time.sleep(0.01) 
        IMC = drone.VideoImageCount

        frame = drone.VideoImage

        rows ,cols, _ = frame.shape

        face_detector.setInputSize((cols, rows))

        # M = cv2.getRotationMatrix2D(((cols-1)/2.0,(rows-1)/2.0),90,1)
        # frame = cv2.warpAffine(frame, M, (cols, rows))


        if IMC % 10 == 0:
            _, faces = face_detector.detect(frame)

            if faces is not None:
                for face in faces:
                    x, y, bw, bh = face[:4].astype(int)

                    pad_x = 100
                    pad_y = 150
                    
                    x1 = max(0, x - pad_x)
                    y1 = max(0, y - pad_y)
                    x2 = min(cols, x + bw + pad_x)
                    y2 = min(rows, y + bh + pad_y)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 255, 40), 2)
        
        if frame.size > 0:
            gray_frame = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)

            img_tensor = transform(frame[y1:y2, x1:x2]).to(device)
            
            with torch.no_grad():
                output = model(img_tensor.unsqueeze(0))
                probs = F.softmax(output, dim=1)

                pred = torch.argmax(probs, dim=1).item()
                confidence = probs[0][pred].item()

                predicted_emotion = labels[pred]

                print(f"\nPrediction:")
                print(f"  Emotion: {predicted_emotion}")
                print(f"  Confidence: {confidence:.2%}")

            img_float = img_tensor.cpu() * 2.0 - 1.0
            img_array = img_float.permute(1, 2, 0).detach().numpy()

            if img_array.shape[2] == 1:
                img_display = cv2.cvtColor((img_array * 255).astype('uint8'), cv2.COLOR_GRAY2RGB)
        
            color = color_map.get(predicted_emotion, (255, 255, 0))
            font_scale = 0.6
        
            cv2.putText(frame, f"Emotion: {predicted_emotion}", 
                        (3, int(frame.shape[0] * 0.8)),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 1)
            
            cv2.imshow("Resized image", img_display)
        
            cv2.imshow("Phone Camera", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    except KeyboardInterrupt:
        drone.shutdown()
        cv2.destroyAllWindows()
    except Exception as e:
        print(e)
        drone.shutdown()
        cv2.destroyAllWindows()



drone.shutdown()
cv2.destroyAllWindows()