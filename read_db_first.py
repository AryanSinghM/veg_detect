from pymongo import MongoClient
from pprint import pprint

# --- MONGODB SETUP ---
try:
    client = MongoClient("mongodb+srv://mydatabase_31:data31@fruitsvegesdata.mykbtjm.mongodb.net/?retryWrites=true&w=majority&appName=fruitsvegesdata")
    db = client["smart_checkout_db"]
    detections_collection = db["detections_log"]
    print("MongoDB connected successfully.")
except Exception as e:
    print(f"Error connecting to MongoDB: {e}")
    exit()

# --- FETCH AND PRINT FIRST DETECTION OF EACH RECORD ---
try:
    all_records = detections_collection.find({})
    
    print("\n--- First Detection of Each Log ---")
    
    count = 0
    for doc in all_records:
        # Check if the 'detections' key exists and the list is not empty
        if doc.get("detections"):
            # Get only the first item from the detections list using index [0]
            first_detection = doc["detections"][0]
            
            # Print the relevant information in a clean format
            print(f"Log ID: {doc['_id']}")
            print(f"Timestamp: {doc['timestamp']}")
            print("First Detected Item:")
            # Use pprint to nicely format just the first detection dictionary
            pprint(first_detection)
            print("-" * 25) # Separator
            
            count += 1
            
    if count == 0:
        print("No documents found in the collection.")
    else:
        print(f"\nProcessed {count} documents.")

except Exception as e:
    print(f"An error occurred while fetching data: {e}")

finally:
    client.close()
    print("\nConnection to MongoDB closed.")