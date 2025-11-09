import io
import time
from datetime import datetime
from PIL import Image
from flask import Flask, request, jsonify
import torch # Make sure this is installed
from pymongo import MongoClient
from ultralytics import YOLO
import os
import cv2
import numpy as np
import cloudinary
import cloudinary.uploader

# Configure Cloudinary
cloudinary.config(
    cloud_name = "dkrsmfvuc",
    api_key = "789989316855571",
    api_secret = "NC1e8uoto_I4h-e89GA_QLkymXM"
)

# Initialize Flask app
app = Flask(__name__)
    

try:
    model = YOLO('best.pt')
    print("YOLOv8 model loaded successfully!")
except Exception as e:
    print(f"Error loading YOLOv8 model: {e}")
    model = None



# MongoDB Atlas connection
MONGO_URI = "mongodb+srv://Collage_Project:Rahul9335@detectionproject.s3vqo7j.mongodb.net/?retryWrites=true&w=majority&appName=DetectionProject"
client = MongoClient(MONGO_URI)
db = client['project_db']
collection = db['detections']

# Configure Telegram Bot (optional)
TELEGRAM_TOKEN = "8059882263:AAH72yIJYydCWdQaKatrh_74wJebY1GAi6c"
CHAT_ID = "1546705445"

def send_telegram_message(message):
    import requests
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {
        'chat_id': CHAT_ID,
        'text': message
    }
    requests.post(url, data=payload)

@app.route('/status', methods=['GET'])
def server_status():
    return jsonify({"status": "I am ready!"})

@app.route('/detect', methods=['POST'])
def detect_objects():
    if 'image/jpeg' not in request.content_type:
        return jsonify({"error": "Invalid content type"}), 400
    
    # Read image from request
    image_data = request.data
    
    img = Image.open(io.BytesIO(image_data))

    # Perform object detection with your custom model
    # The 'save=True' parameter will save the detection results in a 'runs/detect/exp' folder
    # results = model(img, save=True, conf=0.5)
    results = model(img, conf=0.5)
    print(f"DEBUG: Number of Detections: {len(results[0].boxes)}")
    detection_list = []
    
    for result in results:
        # Get detected objects
        boxes = result.boxes
        for box in boxes:
            class_id = int(box.cls)
            confidence = float(box.conf)
            class_name = model.names[class_id]  # The model.names list will contain your custom class names
            
             # Upload the image to Cloudinary
            upload_result = cloudinary.uploader.upload(io.BytesIO(image_data))
            image_url = upload_result.get("secure_url")
            # Create log entry
            log_entry = {
                "timestamp": datetime.now(),
                "object_name": class_name,
                "confidence": confidence,
                "image_url": image_url # <-- Save the public URL here
            }
            detection_list.append(log_entry)
            
            # Save to MongoDB
            # collection.insert_one(log_entry)
             # Save to MongoDB
            collection.insert_one(log_entry)
            
            # Remove the ObjectId to prevent the JSON serialization error
            del log_entry['_id']

            # Trigger notification if confidence is high
            if confidence > 0.8:
                alert_message = f"🚨 High confidence detection: A {class_name} was detected at {log_entry['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}"
                send_telegram_message(alert_message)
                # test and check if not detected then do not store image at cloudinary

    return jsonify({"status": "success", "detections": detection_list})

if __name__ == '__main__':
    # OLD CODE: app.run(host='0.0.0.0', port=5000)
    
    # NEW CODE: Disable the reloader to prevent duplicate execution
    app.run(host='0.0.0.0', port=5000,use_reloader=False)