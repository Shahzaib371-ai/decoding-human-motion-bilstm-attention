
import os
import zipfile
import urllib.request
import numpy as np
import torch

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

ZIP_PATH = os.path.join(DATA_DIR, "UCI_HAR.zip")

# Official UCI dataset download
DOWNLOAD_URL = (
    "https://archive.ics.uci.edu/static/public/240/"
    "human+activity+recognition+using+smartphones.zip"
)

# ==========================================
# 2. FIND DATASET
# ==========================================

def find_dataset(root):

    for current, dirs, files in os.walk(root):

        file_names = {f.lower() for f in files}

        # Standard UCI HAR structure
        train_dir = os.path.join(current, "train")
        test_dir = os.path.join(current, "test")

        if (
            os.path.isfile(os.path.join(train_dir, "X_train.txt"))
            and os.path.isfile(os.path.join(train_dir, "y_train.txt"))
            and os.path.isfile(os.path.join(test_dir, "X_test.txt"))
            and os.path.isfile(os.path.join(test_dir, "y_test.txt"))
        ):
            return train_dir, test_dir

        # Alternative: all files in the same folder
        if {
            "x_train.txt",
            "y_train.txt",
            "x_test.txt",
            "y_test.txt"
        }.issubset(file_names):

            return current, current

    return None


# ==========================================
# 3. EXTRACT ALL ZIP FILES
# ==========================================

def extract_zips(root):

    processed = set()

    while True:

        new_zip_found = False

        for current, dirs, files in os.walk(root):

            for filename in files:

                if filename.lower().endswith(".zip"):

                    zip_file = os.path.join(current, filename)

                    if zip_file in processed:
                        continue

                    processed.add(zip_file)

                    output_folder = os.path.join(
                        current,
                        os.path.splitext(filename)[0] + "_extracted"
                    )

                    os.makedirs(output_folder, exist_ok=True)

                    try:

                        with zipfile.ZipFile(zip_file, "r") as z:
                            z.extractall(output_folder)

                        print("Extracted:", filename)
                        new_zip_found = True

                    except zipfile.BadZipFile:

                        print("Skipping invalid ZIP:", filename)

        if not new_zip_found:
            break


# ==========================================
# 4. SEARCH EXISTING DATASET
# ==========================================

dataset = find_dataset(BASE_DIR)

# ==========================================
# 5. DOWNLOAD DATASET IF NOT FOUND
# ==========================================

if dataset is None:

    print("Dataset not found.")
    print("Downloading official UCI HAR dataset...")

    try:

        urllib.request.urlretrieve(DOWNLOAD_URL, ZIP_PATH)

        print("Download completed.")

        with zipfile.ZipFile(ZIP_PATH, "r") as z:
            z.extractall(DATA_DIR)

        print("Main ZIP extracted.")

        extract_zips(DATA_DIR)

        dataset = find_dataset(DATA_DIR)

    except Exception as e:

        raise RuntimeError(
            "Dataset download/extraction failed. "
            "Check your internet connection and try again. "
            + str(e)
        )


# ==========================================
# 6. VERIFY DATASET
# ==========================================

if dataset is None:

    raise RuntimeError(
        "Could not locate valid UCI HAR training and testing files. "
        "Please check the downloaded dataset."
    )

train_dir, test_dir = dataset

print("\nDataset successfully located!")
print("Training folder:", train_dir)
print("Testing folder:", test_dir)


# ==========================================
# 7. LOAD TRAINING DATA
# ==========================================

X_train = np.loadtxt(
    os.path.join(train_dir, "X_train.txt"),
    dtype=np.float32
)

y_train = np.loadtxt(
    os.path.join(train_dir, "y_train.txt"),
    dtype=np.int64
)

# ==========================================
# 8. LOAD TESTING DATA
# ==========================================

X_test = np.loadtxt(
    os.path.join(test_dir, "X_test.txt"),
    dtype=np.float32
)

y_test = np.loadtxt(
    os.path.join(test_dir, "y_test.txt"),
    dtype=np.int64
)


# ==========================================
# 9. CHECK DATA
# ==========================================

assert X_train.shape[0] == len(y_train)
assert X_test.shape[0] == len(y_test)

assert X_train.shape[1] == X_test.shape[1]

# Convert labels from 1-6 to 0-5
y_train = y_train - 1
y_test = y_test - 1

assert np.all((y_train >= 0) & (y_train < 6))
assert np.all((y_test >= 0) & (y_test < 6))


# ==========================================
# 10. CONVERT TO PYTORCH TENSORS
# ==========================================

X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)

X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.long)


# ==========================================
# 11. SAVE PREPARED DATASET
# ==========================================

prepared_data = {

    "X_train": X_train,
    "y_train": y_train,

    "X_test": X_test,
    "y_test": y_test,

    "input_size": X_train.shape[1],
    "num_classes": 6

}

save_path = os.path.join(
    RESULTS_DIR,
    "prepared_har_dataset.pt"
)

torch.save(prepared_data, save_path)


# ==========================================
# 12. DISPLAY RESULTS
# ==========================================

print("\n======================================")
print("       TASK 1 COMPLETED SUCCESSFULLY")
print("======================================")

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("Number of features:", X_train.shape[1])
print("Number of activities:", 6)

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

print("\nSaved dataset:", save_path)

print("\nAll dataset files loaded successfully!")
