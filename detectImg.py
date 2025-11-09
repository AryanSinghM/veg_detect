# import cv2
# from ultralytics import YOLO
# import os
# from tkinter import Tk
# from tkinter.filedialog import askopenfilename

# # Load your trained YOLOv8 model
# model = YOLO("best01.pt")  # replace with full path if needed

# # Open a file dialog to select an image
# Tk().withdraw()  # Hide the root window
# image_path = askopenfilename(title="Select an image",
#                              filetypes=[("Image files", "*.jpg *.jpeg *.png")])

# if image_path:
#     # Read the image
#     frame = cv2.imread(image_path)

#     # Run YOLO inference
#     results = model(frame)

#     # Draw results on the frame
#     annotated_frame = results[0].plot()

#     # Show the image with detections
#     cv2.imshow("YOLOv8 Detection", annotated_frame)
#     cv2.waitKey(0)  # Wait until a key is pressed
#     cv2.destroyAllWindows()

#     # Optionally, save the result
#     # save_path = os.path.join(os.path.dirname(image_path), "annotated_" + os.path.basename(image_path))
#     # cv2.imwrite(save_path, annotated_frame)
#     print(f"✅ Result saved to: {save_path}")
# else:
#     print("❌ No image selected")


import cv2
from ultralytics import YOLO
import os
from tkinter import Tk
from tkinter.filedialog import askopenfilename

# Load your trained YOLOv8 model
model = YOLO("best02.pt")  # replace with full path if needed

# Confidence threshold
CONF_THRESHOLD = 0.00

# Open file dialog to select an image
Tk().withdraw()  # Hide the root window
image_path = askopenfilename(title="Select an image",
                             filetypes=[("Image files", "*.jpg *.jpeg *.png")])

if image_path:
    # Read the image
    frame = cv2.imread(image_path)

    # Run YOLO inference
    results = model(frame)

    # Get first result (since we passed only one image)
    r = results[0]

    # Filter boxes by confidence
    keep_boxes = []
    for i, box in enumerate(r.boxes):
        conf = float(box.conf)
        if conf >= CONF_THRESHOLD:
            keep_boxes.append(i)

    # Create a new result with only the filtered boxes
    r.boxes = r.boxes[keep_boxes]

    # Draw results on the frame
    annotated_frame = r.plot()

    # Show the image with detections
    cv2.imshow("YOLOv8 Detection (Filtered)", annotated_frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Optionally save the annotated image
    # save_path = os.path.join(os.path.dirname(image_path),
    #                          "annotated_" + os.path.basename(image_path))
    # cv2.imwrite(save_path, annotated_frame)
    # print(f"✅ Result saved to: {save_path}")

else:
    print("❌ No image selected")

