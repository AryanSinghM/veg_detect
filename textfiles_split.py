import os
import shutil
import math

# Paths
source_folder = r"C:\Users\aryan singh\Music\Fruits_vegetables_dataset\roboflow-06\train\labels"
train_folder = r"C:\Users\aryan singh\Music\Fruits_vegetables_dataset\roboflow-06\train_75\labels"
val_folder = r"C:\Users\aryan singh\Music\Fruits_vegetables_dataset\roboflow-06\val_20\labels"
test_folder = r"C:\Users\aryan singh\Music\Fruits_vegetables_dataset\roboflow-06\test_5\labels"

# Create folders if they don't exist
for folder in [train_folder, val_folder, test_folder]:
    os.makedirs(folder, exist_ok=True)

# Get sorted list of text files
files = sorted([f for f in os.listdir(source_folder) if f.lower().endswith('.txt')])
total_files = len(files)

# Decide chunk size (e.g., 20 files per repeating pattern)
chunk_size = 20

for i, file in enumerate(files):
    index_in_chunk = i % chunk_size

    # Assign based on percentages
    if index_in_chunk < math.ceil(0.75 * chunk_size):   # 75%
        dest_folder = train_folder
    elif index_in_chunk < math.ceil(0.95 * chunk_size): # next 20%
        dest_folder = val_folder
    else:                                              # remaining 5%
        dest_folder = test_folder

    # Copy file
    shutil.copy(os.path.join(source_folder, file), os.path.join(dest_folder, file))

print("✅ Text files split successfully!")
