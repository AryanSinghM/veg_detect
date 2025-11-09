import cv2
import time
from ultralytics import YOLO

# Load your trained YOLOv8 model
model = YOLO('best01.pt')

# Initialize the webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open video stream.")
    exit()

print("Starting camera... Press 'q' to quit.")

while True:
    success, frame = cap.read()
    if not success:
        break

    # Run YOLO inference on the frame
    results = model(frame, stream=True)

    detected_any = False  # flag to check if any object was detected

    for r in results:
        # If there are detections in this frame
        if len(r.boxes) > 0:
            detected_any = True

            # Get class names of detected objects
            class_ids = r.boxes.cls.tolist()
            class_names = [model.names[int(c)] for c in class_ids]

            # Print detected item names
            print(f"Detected items: {', '.join(class_names)}")

        # Draw bounding boxes on frame
        annotated_frame = r.plot()
        cv2.imshow("YOLOv8 Live Detection", annotated_frame)

    # If something was detected, pause for 3 seconds before continuing
    if detected_any:
        time.sleep(3)

    # Break loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print("Video stream ended.")


    
