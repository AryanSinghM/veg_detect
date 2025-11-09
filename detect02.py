import io
import cv2
import numpy as np
from datetime import datetime  # Import datetime
from flask import Flask, request, jsonify
from ultralytics import YOLO
from pymongo import MongoClient  # Import MongoClient

app = Flask(__name__)

# --- MONGODB SETUP ---
try:
    # Connect to your local MongoDB instance
    # client = MongoClient("mongodb://localhost:27017/")
    client = MongoClient("mongodb+srv://mydatabase_31:data31@fruitsvegesdata.mykbtjm.mongodb.net/?retryWrites=true&w=majority&appName=fruitsvegesdata")
    
    # Select the database. If it doesn't exist, it will be created.
    db = client["smart_checkout_db"]
    
    # Select the collection. If it doesn't exist, it will be created.
    detections_collection = db["detections_log"]
    
    print("MongoDB connected successfully.")
except Exception as e:
    print(f"Error connecting to MongoDB: {e}")
    detections_collection = None
# --- END MONGODB SETUP ---


# Load your custom-trained YOLO model
try:
    model = YOLO("best02.pt")
    print("YOLO model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

@app.route('/status', methods=['GET'])
def server_status():
    return jsonify({"status": "I am ready!"})

@app.route("/detect", methods=["POST"])
def detect():
    if not model:
        return jsonify({"error": "Model could not be loaded"}), 500

    if 'image' not in request.files:
        return jsonify({"error": "No image file provided"}), 400

    file = request.files['image']
    
    try:
        img_bytes = file.read()
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        results = model(img)
        detections = []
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

        # --- LOG TO MONGODB ---
        # Check if there were any detections and the DB connection is alive
        if detections and detections_collection is not None:
            # Create a document to insert
            log_entry = {
                "timestamp": datetime.utcnow(),
                "detections": detections,
                "class_name": class_name,
                "image_size": {"width": img.shape[1], "height": img.shape[0]},
            }
            # Insert the document into the collection
            detections_collection.insert_one(log_entry)
        # --- END LOGGING ---


        # if detections and detections_collection is not None:
        #     for result in results:
        #         for box in result.boxes:
        #             class_id = int(box.cls)
        #             class_name = model.names[class_id]
        #             confidence = float(box.conf)
        #             bounding_box = box.xyxy[0].tolist()

        #             log_entry = {
        #                 "timestamp": datetime.utcnow(),
        #                 "class_name": class_name,
        #                 "detections": detections,
        #                 "image_size": {"width": img.shape[1], "height": img.shape[0]},
        #             }
        #             detections_collection.insert_one(log_entry)
        

        return jsonify(detections)

    except Exception as e:
        return jsonify({"error": f"An error occurred during detection: {str(e)}"}), 500

# if __name__ == "__main__":
#     app.run(host="0.0.0.0", port=5000, debug=True)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, use_reloader=False)
