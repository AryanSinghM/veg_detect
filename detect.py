import cv2
from ultralytics import YOLO

# Load your trained YOLOv8 model
# Make sure the 'best.pt' file is in the same directory as this script,
# or provide the full path to the file.
model = YOLO('yolov8n.pt')

# Initialize the webcam
# 0 is usually the default camera. If you have multiple cameras, you might need to use 1, 2, etc.
cap = cv2.VideoCapture(0)

# Check if the webcam is opened correctly
if not cap.isOpened():
    print("Error: Could not open video stream.")
    exit()

# Loop through the video frames
while True:
    # Read a frame from the webcam
    success, frame = cap.read()

    if success:
        # Run YOLOv8 inference on the frame
        # The 'stream=True' argument is efficient for video processing
        results = model(frame, stream=True)

        # The results object is a generator. We iterate through it.
        for r in results:
            # The 'plot()' method draws the bounding boxes and labels on the frame
            annotated_frame = r.plot()

            # Display the annotated frame
            cv2.imshow("YOLOv8 Live Detection", annotated_frame)

        # Break the loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    else:
        # Break the loop if the stream has ended
        break

# Release the video capture object and close the display window
cap.release()
cv2.destroyAllWindows()

print("Video stream ended.")