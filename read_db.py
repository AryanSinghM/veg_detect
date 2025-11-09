from pymongo import MongoClient
from pprint import pprint # Import pprint for nice formatting

# --- MONGODB SETUP ---
try:
    # Connect to your local MongoDB instance
    client = MongoClient("mongodb+srv://mydatabase_31:data31@fruitsvegesdata.mykbtjm.mongodb.net/?retryWrites=true&w=majority&appName=fruitsvegesdata")
    
    # Select the database
    db = client["smart_checkout_db"]
    
    # Select the collection
    detections_collection = db["detections_log"]
    
    print("MongoDB connected successfully.")
except Exception as e:
    print(f"Error connecting to MongoDB: {e}")
    exit() # Exit the script if connection fails

# --- FETCH AND PRINT DATA ---
try:
    # Use the find() method to get all documents in the collection.
    # find({}) is equivalent to SELECT * in SQL.
    all_detections = detections_collection.find({})
    
    print("\n--- All Detection Logs ---")
    
    # Iterate through each document found and print it
    count = 0
    for doc in all_detections:
        pprint(doc)
        print("-" * 20) # Add a separator for readability
        count += 1
        
    if count == 0:
        print("No documents found in the collection.")
    else:
        print(f"\nFound {count} documents.")

except Exception as e:
    print(f"An error occurred while fetching data: {e}")

finally:
    # It's good practice to close the connection when you're done
    client.close()
    print("\nConnection to MongoDB closed.")