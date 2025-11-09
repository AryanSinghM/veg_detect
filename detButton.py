# app_server.py

import cv2
import numpy as np
from datetime import datetime
from flask import Flask, request, jsonify
from ultralytics import YOLO
from pymongo import MongoClient

app = Flask(__name__)

# --- MONGODB SETUP ---
try:
    client = MongoClient("mongodb+srv://mydatabase_31:data31@fruitsvegesdata.mykbtjm.mongodb.net/?retryWrites=true&w=majority&appName=fruitsvegesdata")
    db = client["smart_checkout_db"]
    detections_collection = db["detections_log"]
    print("MongoDB connected successfully.")
except Exception as e:
    print(f"Error connecting to MongoDB: {e}")
    detections_collection = None

# --- YOLO MODEL SETUP ---
try:
    model = YOLO("best.pt") # Make sure best.pt is in the same folder
    print("YOLO model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

@app.route('/status', methods=['GET'])
def server_status():
    return jsonify({"status": "Server is running and waiting for an image from the ESP32-CAM."})

@app.route("/detect", methods=["POST"])
def detect():
    if not model:
        return jsonify({"error": "Model could not be loaded"}), 500

    # The ESP32 will send the image data in the request body
    if not request.data:
        return jsonify({"error": "No image data in request"}), 400

    try:
        # Read the raw image bytes from the request
        img_bytes = request.data
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            return jsonify({"error": "Could not decode image"}), 400

        # --- Perform Detection ---
        results = model(img)
        detections = []
        class_name = ""

        for result in results:
            for box in result.boxes:
                class_id = int(box.cls)
                class_name = model.names[class_id]
                confidence = float(box.conf)
                bounding_box = box.xyxy[0].tolist()

                detections.append({
                    "class_name": class_name,
                    "confidence": confidence,
                    "bounding_box": bounding_box
                })

        # --- Log to MongoDB ---
        if detections and detections_collection is not None:
            log_entry = {
                "timestamp": datetime.utcnow(),
                "detections": detections,
                "image_size": {"width": img.shape[1], "height": img.shape[0]},
            }
            detections_collection.insert_one(log_entry)
            print(f"Logged {len(detections)} detections to MongoDB.")

        return jsonify(detections)

    except Exception as e:
        return jsonify({"error": f"An error occurred during detection: {str(e)}"}), 500

if __name__ == "__main__":
    # Run the app on all network interfaces so the ESP32 can reach it
    app.run(host="0.0.0.0", port=5000, use_reloader=False)