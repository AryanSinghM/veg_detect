import cv2
import urllib.request
import numpy as np
import torch

# 🔹 1. Load YOLOv5 Model (replace best.pt with your trained weights path)
model = torch.hub.load('ultralytics/yolov5', 'custom', path='best.pt', source='github')

# 🔹 2. ESP32-CAM snapshot URL
url = "http://192.168.215.243/capture"

# 🔹 3. Capture image from ESP32-CAM
img_resp = urllib.request.urlopen(url)
img_np = np.array(bytearray(img_resp.read()), dtype=np.uint8)
frame = cv2.imdecode(img_np, -1)

# 🔹 4. Run YOLOv5 Inference
results = model(frame)

# 🔹 5. Show Results
results.show()  # opens in separate window
# OR use OpenCV display:
cv2.imshow("Detections", results.render()[0])
cv2.waitKey(0)
cv2.destroyAllWindows()
