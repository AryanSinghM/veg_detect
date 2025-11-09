import cv2
from ultralytics import YOLO
import urllib.request
import numpy as np

# Load your trained YOLOv8 model
model = YOLO('yolov8n.pt')

# === IMPORTANT ===
# Replace this URL with the IP address of your ESP32-CAM.
# The URL should be the one for the MJPEG stream.
# stream_url = 'http://192.168.16.243/stream' # <--- CHANGE THIS
stream_url = 'http://192.168.129.253/stream' # <--- CHANGE THIS
cap = cv2.VideoCapture(stream_url)

# Check if the video stream is opened correctly
if not cap.isOpened():
    print(f"Error: Could not open video stream at {stream_url}")
    exit()

print("Successfully connected to ESP32-CAM stream.")

# Loop through the video frames
while True:
    # Read a frame from the stream
    success, frame = cap.read()

    if success:
        # Run YOLOv8 inference on the frame
        results = model(frame, stream=True)

        # Iterate through the results
        for r in results:
            # The 'plot()' method draws the bounding boxes and labels on the frame
            annotated_frame = r.plot()

            # Display the annotated frame
            cv2.imshow("YOLOv8 Live Detection (ESP32-CAM)", annotated_frame)

        # Break the loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    else:
        # If reading the frame fails, it might be a temporary network issue.
        # You can choose to break or continue.
        print("Failed to grab frame. Reconnecting...")
        # Optional: Re-initialize the capture object if the stream drops
        cap.release()
        cap = cv2.VideoCapture(stream_url)
        continue

# Release the video capture object and close the display window
cap.release()
cv2.destroyAllWindows()

print("Video stream ended.")
