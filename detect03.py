import io
import cv2
import numpy as np
from datetime import datetime
from flask import Flask, request, jsonify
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
# Set the minimum confidence required to consider a detection valid.
# 0.60 means 60% confidence.
CONFIDENCE_THRESHOLD = 0.60
# ==============================================================================

app = Flask(__name__)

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
    model = YOLO("best.pt")
    print("✅ YOLO model loaded successfully.")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None

# Note: The Flask server routes below will not be used in the new loop-based workflow,
# but they are kept here in case you need them in the future.
@app.route('/status', methods=['GET'])
def server_status():
    return jsonify({"status": "I am ready!"})

# ... (The rest of the Flask routes can stay here) ...

def process_single_image(esp32_ip):
    """
    Handles selecting one image, finding the best detection above a confidence
    threshold, and sending the result to the ESP32.
    Returns False if the user cancels the file dialog, otherwise True.
    """
    if not model:
        print("❌ Model not loaded. Cannot process image.")
        return False

    # 1. Open file dialog to choose an image
    print("📂 Please select an image file from the pop-up window...")
    root = tk.Tk()
    root.withdraw() # Hide the main tkinter window
    image_path = filedialog.askopenfilename(
        title="Select an Image to Detect",
        filetypes=[("Image Files", "*.jpg *.jpeg *.png")]
    )
    
    if not image_path:
        return False # User canceled the dialog

    print(f"Processing image: {os.path.basename(image_path)}")

    try:
        img = cv2.imread(image_path)
        results = model(img)
        
        best_detection = None
        highest_confidence = 0.0

        # 2. Find the best detection that meets the confidence threshold
        for result in results:
            for box in result.boxes:
                confidence = float(box.conf)
                # Check if this detection is better than our threshold AND our previous best
                if confidence > CONFIDENCE_THRESHOLD and confidence > highest_confidence:
                    highest_confidence = confidence
                    class_id = int(box.cls)
                    class_name = model.names[class_id]
                    best_detection = {
                        "class_name": class_name,
                        "confidence": confidence
                    }

        # 3. If a valid object was found, process it
        if best_detection:
            name = best_detection['class_name']
            conf = best_detection['confidence']
            
            # Log to MongoDB
            if detections_collection is not None:
                log_entry = {
                    "timestamp": datetime.utcnow(),
                    "source": "interactive_loop",
                    "filename": os.path.basename(image_path),
                    "best_detection": best_detection,
                }
                detections_collection.insert_one(log_entry)
            
            # Send result to ESP32
            esp32_url = f"http://{esp32_ip}/"
            # We will send the name and confidence to the LCD
            # Example: "Apple (98%)"
            display_text = f"{name} ({conf:.0%})"
            payload = {'label': display_text}
            
            print(f"🚀 Sending to ESP32...")
            requests.post(esp32_url, data=payload, timeout=5)
            print(f"✅ Sent '{display_text}' to ESP32!")

        else:
            # If no object met the threshold, send a "Not Found" message
            print(f"🤷 No objects found with confidence > {CONFIDENCE_THRESHOLD:.0%}")
            try:
                esp32_url = f"http://{esp32_ip}/"
                payload = {'label': 'Not Found'}
                requests.post(esp32_url, data=payload, timeout=5)
            except requests.exceptions.RequestException:
                print("Could not send 'Not Found' message to ESP32.")

    except Exception as e:
        print(f"❌ An error occurred during processing: {e}")

    return True # Signal to the loop to continue

# ==============================================================================
# === SCRIPT EXECUTION STARTS HERE ===
# ==============================================================================
if __name__ == "__main__":
    if model is None:
        sys.exit(1) # Exit if the model failed to load

    # Get ESP32 IP address once at the start
    esp32_ip = input("➡️ Please enter the IP address of your ESP32 and press Enter: ")
    if not esp32_ip:
        print("No IP address provided. Exiting.")
        sys.exit(1)

    try:
        # This is the main loop
        while True:
            print("\n" + "="*50)
            should_continue = process_single_image(esp32_ip)
            if not should_continue:
                print("\nNo file was selected. Exiting the program.")
                break # Exit loop if user cancels file dialog
    except KeyboardInterrupt:
        # This code runs when you press Ctrl+C
        print("\n\n👋 Ctrl+C detected. Shutting down. Goodbye!")
    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}")