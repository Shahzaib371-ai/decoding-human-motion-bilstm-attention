
import os
import sys
import subprocess
import csv
import torch
import numpy as np
from torch.utils.data import TensorDataset, DataLoader

# ==================================================
# 1. PROJECT PATHS
# ==================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
EXTRACTED_DIR = os.path.join(BASE_DIR, "data", "extracted")

MODEL_PATH = os.path.join(RESULTS_DIR, "best_model.pth")
TASK1_PATH = os.path.join(BASE_DIR, "Task1.py")

os.makedirs(RESULTS_DIR, exist_ok=True)

# ==================================================
# 2. IMPORT TASK 2 FUNCTIONS AND MODEL
# ==================================================

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from Task2 import HARNet, find_dataset_folder, load_har_data

# ==================================================
# 3. FIND DATASET AUTOMATICALLY
# ==================================================

print("\nChecking HAR dataset...")

try:
    dataset_path = find_dataset_folder(EXTRACTED_DIR)

except (FileNotFoundError, RuntimeError):
    print("\nDataset not found. Running Task1.py...")

    if not os.path.isfile(TASK1_PATH):
        raise FileNotFoundError(
            "Task1.py not found. Put Task1.py in the same folder."
        )

    subprocess.run(
        [sys.executable, TASK1_PATH],
        cwd=BASE_DIR,
        check=True
    )

    dataset_path = find_dataset_folder(EXTRACTED_DIR)

print("Dataset found:", dataset_path)

# ==================================================
# 4. CHECK TRAINED MODEL
# ==================================================

if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(
        "Trained model not found. Run Task3.py first "
        "and allow training to finish."
    )

# ==================================================
# 5. SELECT DEVICE
# ==================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nUsing device:", device)

# ==================================================
# 6. LOAD OFFICIAL TEST DATA
# ==================================================

print("\nLoading official test dataset...")

X_test, y_test = load_har_data(dataset_path, "test")

X_test = X_test.float()
y_test = y_test.long()

print("Test input shape:", tuple(X_test.shape))
print("Test label shape:", tuple(y_test.shape))

if X_test.ndim != 3 or tuple(X_test.shape[1:]) != (128, 9):
    raise ValueError(
        "Incorrect input shape. Expected (N, 128, 9)."
    )

if len(X_test) == 0:
    raise ValueError("Test dataset is empty.")

if len(X_test) != len(y_test):
    raise ValueError("Test inputs and labels have different lengths.")

if torch.any(y_test < 0) or torch.any(y_test >= 6):
    raise ValueError("Labels must be between 0 and 5.")

# ==================================================
# 7. ACTIVITY NAMES
# ==================================================

activity_names = [
    "Walking",
    "Walking Upstairs",
    "Walking Downstairs",
    "Sitting",
    "Standing",
    "Laying"
]

NUM_CLASSES = 6

# ==================================================
# 8. LOAD BEST TRAINED MODEL
# ==================================================

print("\nLoading trained model...")

model = HARNet().to(device)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Best model loaded successfully!")

if "epoch" in checkpoint:
    print("Best checkpoint epoch:", checkpoint["epoch"])

if "validation_accuracy" in checkpoint:
    print(
        "Best validation accuracy:",
        f"{checkpoint['validation_accuracy']:.2f}%"
    )

# ==================================================
# 9. CREATE TEST DATALOADER
# ==================================================

test_dataset = TensorDataset(X_test, y_test)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)

# ==================================================
# 10. PREDICT EVERY TEST WINDOW
# ==================================================

print("\nPredicting all test windows...")

predictions_list = []
actual_list = []

with torch.no_grad():

    for inputs, labels in test_loader:

        inputs = inputs.to(device)

        logits, attention = model(inputs)

        predictions = torch.argmax(logits, dim=1)

        predictions_list.extend(
            predictions.cpu().numpy().tolist()
        )

        actual_list.extend(
            labels.numpy().tolist()
        )

y_pred = np.asarray(predictions_list, dtype=np.int64)
y_true = np.asarray(actual_list, dtype=np.int64)

print("Total predictions:", len(y_pred))

if len(y_pred) != len(y_true):
    raise RuntimeError("Prediction count does not match test labels.")

# ==================================================
# 11. MANUAL TEST ACCURACY
# ==================================================

correct = np.sum(y_true == y_pred)
total = len(y_true)

test_accuracy = (correct / total) * 100

print("\n======================================")
print("TEST ACCURACY")
print("======================================")

print("Correct predictions:", correct)
print("Total test windows:", total)
print(f"Test Accuracy: {test_accuracy:.2f}%")

# ==================================================
# 12. MANUAL CONFUSION MATRIX
# Rows = Actual, Columns = Predicted
# ==================================================

confusion_matrix = np.zeros(
    (NUM_CLASSES, NUM_CLASSES),
    dtype=np.int64
)

for actual, predicted in zip(y_true, y_pred):

    if not (0 <= actual < NUM_CLASSES):
        raise ValueError("Invalid actual class label.")

    if not (0 <= predicted < NUM_CLASSES):
        raise ValueError("Invalid predicted class label.")

    confusion_matrix[actual, predicted] += 1

print("\n======================================")
print("CONFUSION MATRIX (6 x 6)")
print("======================================")

print("Rows = Actual; Columns = Predicted")
print(confusion_matrix)

# ==================================================
# 13. MANUAL PER-CLASS ACCURACY
# ==================================================

print("\n======================================")
print("PER-CLASS ACCURACY")
print("======================================")

per_class_accuracy = []

for i in range(NUM_CLASSES):

    class_total = np.sum(confusion_matrix[i, :])
    class_correct = confusion_matrix[i, i]

    if class_total > 0:
        accuracy = (class_correct / class_total) * 100
    else:
        accuracy = 0.0

    per_class_accuracy.append(accuracy)

    print(
        f"{activity_names[i]}: "
        f"{accuracy:.2f}% "
        f"({class_correct}/{class_total})"
    )

# ==================================================
# 14. SAVE TEST RESULTS IN TEXT FILE
# ==================================================

report_path = os.path.join(
    RESULTS_DIR, "test_results.txt"
)

with open(report_path, "w", encoding="utf-8") as file:

    file.write("TASK 4 - TEST RESULTS\n")
    file.write("============================\n\n")

    file.write(f"Total test windows: {total}\n")
    file.write(f"Correct predictions: {correct}\n")
    file.write(f"Test accuracy: {test_accuracy:.2f}%\n\n")

    file.write("CONFUSION MATRIX\n")
    file.write("Rows = Actual; Columns = Predicted\n")
    file.write(np.array2string(confusion_matrix))

    file.write("\n\nPER-CLASS ACCURACY\n")

    for i in range(NUM_CLASSES):

        class_correct = confusion_matrix[i, i]
        class_total = np.sum(confusion_matrix[i, :])

        file.write(
            f"{activity_names[i]}: "
            f"{per_class_accuracy[i]:.2f}% "
            f"({class_correct}/{class_total})\n"
        )

# ==================================================
# 15. SAVE PER-CLASS RESULTS IN CSV
# ==================================================

csv_path = os.path.join(
    RESULTS_DIR, "per_class_accuracy.csv"
)

with open(csv_path, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Activity",
        "Correct Predictions",
        "Total Samples",
        "Accuracy (%)"
    ])

    for i in range(NUM_CLASSES):

        class_correct = confusion_matrix[i, i]
        class_total = np.sum(confusion_matrix[i, :])

        writer.writerow([
            activity_names[i],
            class_correct,
            class_total,
            f"{per_class_accuracy[i]:.2f}"
        ])

# ==================================================
# 16. SAVE CONFUSION MATRIX IN CSV
# ==================================================

matrix_path = os.path.join(
    RESULTS_DIR, "confusion_matrix.csv"
)

with open(matrix_path, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow(["Actual / Predicted"] + activity_names)

    for i in range(NUM_CLASSES):

        writer.writerow(
            [activity_names[i]] + confusion_matrix[i].tolist()
        )

# ==================================================
# 17. FINAL RESULTS
# ==================================================

print("\n======================================")
print("TASK 4 COMPLETED SUCCESSFULLY")
print("======================================")

print(f"Test Accuracy: {test_accuracy:.2f}%")

print("\nFiles generated:")
print("1. results/test_results.txt")
print("2. results/per_class_accuracy.csv")
print("3. results/confusion_matrix.csv")
