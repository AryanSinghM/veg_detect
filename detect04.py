import io
import cv2
import numpy as np
from datetime import datetime
from ultralytics import YOLO
from pymongo import MongoClient
import tkinter as tk
from tkinter import filedialog
import requests
import os
import sys

# ==============================================================================
# === CONFIGURATION ===
# ==============================================================================
CONFIDENCE_THRESHOLD = 0.60
# ==============================================================================

# --- MONGODB SETUP ---
try:
    client = MongoClient("mongodb+srv://mydatabase_31:data31@fruitsvegesdata.mykbtjm.mongodb.net/?retryWrites=true&w=majority&appName=fruitsvegesdata")
    db = client["smart_checkout_db"]
    detections_collection = db["detections_log"]
    print("✅ MongoDB connected successfully.")
except Exception as e:
    print(f"❌ Error connecting to MongoDB: {e}")
    detections_collection = None

# --- YOLO MODEL LOADING ---
try:
    model = YOLO("best02.pt")
    print("✅ YOLO model loaded successfully.")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None

def process_single_image(esp32_ip):
    """
    Handles selecting one image, finding the best detection, sending the result
    to the ESP32 immediately, and then displaying the annotated image.
    """
    if not model:
        print("❌ Model not loaded. Cannot process image.")
        return False

    print("📂 Please select an image file from the pop-up window...")
    root = tk.Tk()
    root.withdraw()
    image_path = filedialog.askopenfilename(
        title="Select an Image to Detect",
        filetypes=[("Image Files", "*.jpg *.jpeg *.png")]
    )
    
    if not image_path:
        return False

    print(f"Processing image: {os.path.basename(image_path)}")

    try:
        img_original = cv2.imread(image_path)
        if img_original is None:
            print(f"❌ Error: Could not load image from {image_path}")
            return True

        img_display = img_original.copy()
        results = model(img_original)
        
        best_detection_for_lcd = None
        highest_confidence_for_lcd = 0.0
        all_detections_for_log = [] 

        # 1. Iterate through ALL results to find the best detection AND prepare the display image
        for result in results:
            for box in result.boxes:
                class_id = int(box.cls)
                class_name = model.names[class_id]
                confidence = float(box.conf)
                bounding_box_xyxy = box.xyxy[0].tolist()

                all_detections_for_log.append({
                    "class_name": class_name,
                    "confidence": confidence,
                    "bounding_box": bounding_box_xyxy
                })

                x1, y1, x2, y2 = map(int, bounding_box_xyxy)
                color = (0, 255, 0) if confidence > CONFIDENCE_THRESHOLD else (0, 255, 255)
                cv2.rectangle(img_display, (x1, y1), (x2, y2), color, 2)
                label_text = f"{class_name} {confidence:.2f}"
                cv2.putText(img_display, label_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

                if confidence > CONFIDENCE_THRESHOLD and confidence > highest_confidence_for_lcd:
                    highest_confidence_for_lcd = confidence
                    best_detection_for_lcd = {
                        "class_name": class_name,
                        "confidence": confidence
                    }

        # =================================================================================
        # === LOGIC REORDERED: SEND TO LCD AND LOG TO DB *BEFORE* SHOWING IMAGE ===
        # =================================================================================
        
        # 2. Send the BEST detection (above threshold) to ESP32 IMMEDIATELY
        if best_detection_for_lcd:
            name = best_detection_for_lcd['class_name']
            conf = best_detection_for_lcd['confidence']
            
            esp32_url = f"http://{esp32_ip}/"
            display_text = f"{name} ({conf:.0%})"
            payload = {'label': display_text}
            
            print(f"🚀 Sending '{display_text}' to ESP32...")
            requests.post(esp32_url, data=payload, timeout=5)
            print(f"✅ Sent! Check the LCD.")
        else:
            print(f"🤷 No objects found with confidence > {CONFIDENCE_THRESHOLD:.0%}")
            # Send 'Not Found' to LCD if nothing met threshold
            try:
                esp32_url = f"http://{esp32_ip}/"
                payload = {'label': 'Not Found'}
                requests.post(esp32_url, data=payload, timeout=5)
            except requests.exceptions.RequestException as req_err:
                print(f"Could not send 'Not Found' message to ESP32: {req_err}")

        # 3. Log ALL detections to MongoDB
        if all_detections_for_log and detections_collection is not None:
            log_entry = {
                "timestamp": datetime.utcnow(),
                "source": "interactive_loop_display",
                "filename": os.path.basename(image_path),
                "all_detections": all_detections_for_log,
            }
            detections_collection.insert_one(log_entry)
            print("📝 All detections logged to MongoDB.")

        # 4. NOW, display the annotated image and wait for the user to press a key
        cv2.imshow("Detected Objects", img_display)
        print("🖼️ Displaying detected image. Press any key in the image window to continue...")
        cv2.waitKey(0) # This line PAUSES the script until you press a key
        cv2.destroyAllWindows() # Close the image window

    except requests.exceptions.RequestException as req_err:
        print(f"❌ Error communicating with ESP32: {req_err}")
        print("Please check ESP32 connection and IP.")
    except Exception as e:
        print(f"❌ An error occurred during image processing or display: {e}")

    return True

# ==============================================================================
# === SCRIPT EXECUTION STARTS HERE ===
# ==============================================================================
if __name__ == "__main__":
    if model is None:
        sys.exit(1)

    esp32_ip = input("➡️ Please enter the IP address of your ESP32 and press Enter: ")
    if not esp32_ip:
        print("No IP address provided. Exiting.")
        sys.exit(1)

    try:
        while True:
            print("\n" + "="*70)
            should_continue = process_single_image(esp32_ip)
            if not should_continue:
                print("\nNo file was selected. Exiting the program.")
                break
    except KeyboardInterrupt:
        print("\n\n👋 Ctrl+C detected. Shutting down. Goodbye!")
    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}")