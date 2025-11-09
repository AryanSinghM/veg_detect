import os
import shutil
import math

# Paths
source_folder = r"C:\Users\aryan singh\Music\Fruits_vegetables_dataset\roboflow-06\train\images"
train_folder = r"C:\Users\aryan singh\Music\Fruits_vegetables_dataset\roboflow-06\train_75\images"
val_folder = r"C:\Users\aryan singh\Music\Fruits_vegetables_dataset\roboflow-06\val_20\images"
test_folder = r"C:\Users\aryan singh\Music\Fruits_vegetables_dataset\roboflow-06\test_5\images"

# Create folders if they don't exist
for folder in [train_folder, val_folder, test_folder]:
    os.makedirs(folder, exist_ok=True)

# Get sorted list of images
images = sorted([f for f in os.listdir(source_folder) if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
total_images = len(images)

# Determine chunk size
chunk_size = 20  # You can adjust to make splits approximate, or divide total_images into 20-image chunks

for i, img in enumerate(images):
    index_in_chunk = i % chunk_size

    # Assign based on percentages in chunk
    if index_in_chunk < math.ceil(0.75 * chunk_size):   # 75%
        dest_folder = train_folder
    elif index_in_chunk < math.ceil(0.95 * chunk_size): # next 20%
        dest_folder = val_folder
    else:                                              # remaining 5%
        dest_folder = test_folder

    # Copy image
    shutil.copy(os.path.join(source_folder, img), os.path.join(dest_folder, img))

print("✅ Images split successfully!")

