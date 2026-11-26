
import os
import sys
import subprocess
import csv
import torch
import numpy as np
import matplotlib.pyplot as plt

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
            "Task1.py not found in the project folder."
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
        "best_model.pth not found. Run Task3.py first."
    )

# ==================================================
# 5. SELECT DEVICE
# ==================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nUsing device:", device)

# ==================================================
# 6. ACTIVITY NAMES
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
TIME_STEPS = 128

# ==================================================
# 7. LOAD OFFICIAL TEST DATA
# ==================================================

print("\nLoading test dataset...")

X_test, y_test = load_har_data(dataset_path, "test")

X_test = X_test.float()
y_test = y_test.long()

print("Test input shape:", tuple(X_test.shape))
print("Test label shape:", tuple(y_test.shape))

if X_test.ndim != 3 or tuple(X_test.shape[1:]) != (128, 9):
    raise ValueError(
        "Expected test input shape (N, 128, 9)."
    )

if len(X_test) == 0:
    raise ValueError("Test dataset is empty.")

if torch.any(y_test < 0) or torch.any(y_test >= NUM_CLASSES):
    raise ValueError("Invalid activity labels.")

# ==================================================
# 8. LOAD TRAINED MODEL
# ==================================================

print("\nLoading best trained model...")

model = HARNet().to(device)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Model loaded successfully!")

if "epoch" in checkpoint:
    print("Best checkpoint epoch:", checkpoint["epoch"])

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
# 10. GET PREDICTIONS AND ATTENTION WEIGHTS
# ==================================================

print("\nPredicting test windows and collecting attention...")

all_predictions = []
all_actual = []
all_attention = []

with torch.no_grad():

    for inputs, labels in test_loader:

        inputs = inputs.to(device)

        logits, attention = model(inputs)

        predictions = torch.argmax(logits, dim=1)

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_actual.extend(
            labels.numpy()
        )

        all_attention.extend(
            attention.cpu().numpy()
        )

y_pred = np.asarray(all_predictions, dtype=np.int64)
y_true = np.asarray(all_actual, dtype=np.int64)
attention_weights = np.asarray(all_attention, dtype=np.float64)

print("Total predictions:", len(y_pred))
print("Attention shape:", attention_weights.shape)

if attention_weights.shape != (len(y_true), TIME_STEPS):
    raise ValueError(
        "Attention weights must have shape (N, 128)."
    )

# ==================================================
# 11. CHECK ATTENTION WEIGHTS
# ==================================================

if not np.all(np.isfinite(attention_weights)):
    raise ValueError("Attention weights contain invalid values.")

if not np.allclose(
    attention_weights.sum(axis=1),
    1.0,
    atol=1e-4
):
    raise ValueError(
        "Attention weights do not sum to approximately 1."
    )

# ==================================================
# 12. CREATE TIME AXIS
# ==================================================

time_steps = np.arange(TIME_STEPS)

# UCI HAR signals are sampled at 50 Hz.
time_seconds = time_steps / 50.0

# ==================================================
# TASK 5.1
# ONE CORRECTLY CLASSIFIED WINDOW PER ACTIVITY
# ==================================================

print("\n======================================")
print("TASK 5.1 - INDIVIDUAL ATTENTION PLOTS")
print("======================================")

# Raw input channel order:
# 0 = total_acc_x
# 1 = total_acc_y
# 2 = total_acc_z
# 3 = body_acc_x
# 4 = body_acc_y
# 5 = body_acc_z
# 6 = body_gyro_x
# 7 = body_gyro_y
# 8 = body_gyro_z

body_acc_channels = [3, 4, 5]

body_acc_names = [
    "Body Acceleration X",
    "Body Acceleration Y",
    "Body Acceleration Z"
]

correctly_classified = (y_true == y_pred)

for class_index in range(NUM_CLASSES):

    # Find correctly classified windows of this activity
    correct_indices = np.where(
        (y_true == class_index) &
        correctly_classified
    )[0]

    if len(correct_indices) == 0:
        print(
            f"No correctly classified test window found for "
            f"{activity_names[class_index]}."
        )
        continue

    # Select the first correctly classified window
    selected_index = correct_indices[0]

    signal = X_test[selected_index].numpy()
    alpha = attention_weights[selected_index]

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(12, 7),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1]}
    )

    # Plot three body acceleration signals
    for channel, name in zip(
        body_acc_channels,
        body_acc_names
    ):

        axes[0].plot(
            time_seconds,
            signal[:, channel],
            label=name
        )

    axes[0].set_title(
        f"{activity_names[class_index]} - Body Acceleration"
    )

    axes[0].set_ylabel("Acceleration")
    axes[0].legend()
    axes[0].grid(True)

    # Plot attention weights underneath
    axes[1].plot(
        time_seconds,
        alpha,
        label="Attention Weight",
        linewidth=2
    )

    axes[1].fill_between(
        time_seconds,
        alpha,
        alpha.min(),
        alpha=0.25
    )

    axes[1].set_title("Attention Weights")
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Attention")
    axes[1].grid(True)

    fig.suptitle(
        f"Task 5.1 - {activity_names[class_index]} "
        f"(Correctly Classified)",
        fontsize=14
    )

    plt.tight_layout()

    figure_path = os.path.join(
        RESULTS_DIR,
        f"attention_{activity_names[class_index].lower().replace(' ', '_')}.png"
    )

    plt.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        f"Saved: {figure_path}"
    )

# ==================================================
# TASK 5.2
# AVERAGE ATTENTION CURVES FOR SIX ACTIVITIES
# ==================================================

print("\n======================================")
print("TASK 5.2 - AVERAGE ATTENTION CURVES")
print("======================================")

average_attention = []
activity_counts = []

plt.figure(figsize=(12, 7))

for class_index in range(NUM_CLASSES):

    # Select all test windows belonging to this activity
    class_indices = np.where(
        y_true == class_index
    )[0]

    if len(class_indices) == 0:
        raise ValueError(
            f"No test windows found for {activity_names[class_index]}."
        )

    # Get attention weights for all windows of this activity
    class_attention = attention_weights[class_indices]

    # Calculate mean attention at each time step
    mean_attention = np.mean(
        class_attention,
        axis=0
    )

    average_attention.append(mean_attention)
    activity_counts.append(len(class_indices))

    # Plot average attention curve
    plt.plot(
        time_seconds,
        mean_attention,
        linewidth=2,
        label=activity_names[class_index]
    )

    print(
        f"{activity_names[class_index]}: "
        f"{len(class_indices)} test windows"
    )

plt.title("Average Attention Weights for Six Activities")
plt.xlabel("Time (seconds)")
plt.ylabel("Average Attention Weight")
plt.legend()
plt.grid(True)

plt.tight_layout()

average_plot_path = os.path.join(
    RESULTS_DIR,
    "average_attention_all_activities.png"
)

plt.savefig(
    average_plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved:", average_plot_path)

# ==================================================
# TASK 5.3
# MEAN OF MAXIMUM ATTENTION WEIGHTS
# ==================================================

print("\n======================================")
print("TASK 5.3 - ATTENTION PEAKINESS")
print("======================================")

mean_max_attention = []

for class_index in range(NUM_CLASSES):

    class_indices = np.where(
        y_true == class_index
    )[0]

    class_attention = attention_weights[class_indices]

    # Maximum attention value for each test window
    maximum_values = np.max(
        class_attention,
        axis=1
    )

    # Mean of maximum attention values
    mean_maximum = np.mean(maximum_values)

    mean_max_attention.append(mean_maximum)

    print(
        f"{activity_names[class_index]}: "
        f"{mean_maximum:.6f}"
    )

# ==================================================
# 13. SAVE TASK 5.3 RESULTS IN CSV
# ==================================================

csv_path = os.path.join(
    RESULTS_DIR,
    "attention_peakiness.csv"
)

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Activity",
        "Total Test Windows",
        "Mean Maximum Attention",
        "Reference Flat Attention"
    ])

    for i in range(NUM_CLASSES):

        writer.writerow([
            activity_names[i],
            activity_counts[i],
            f"{mean_max_attention[i]:.6f}",
            f"{1/128:.6f}"
        ])

print("\nSaved:", csv_path)

# ==================================================
# 14. SAVE AVERAGE ATTENTION VALUES IN CSV
# ==================================================

average_csv_path = os.path.join(
    RESULTS_DIR,
    "average_attention_values.csv"
)

with open(
    average_csv_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Time Step",
        "Time (Seconds)"
    ] + activity_names)

    for t in range(TIME_STEPS):

        writer.writerow(
            [t, f"{time_seconds[t]:.4f}"] +
            [
                f"{average_attention[c][t]:.8f}"
                for c in range(NUM_CLASSES)
            ]
        )

print("Saved:", average_csv_path)

# ==================================================
# 15. FINAL RESULTS
# ==================================================

print("\n======================================")
print("TASK 5 COMPLETED SUCCESSFULLY")
print("======================================")

print("\nGenerated files:")

print("1. Six individual activity attention plots")
print("2. average_attention_all_activities.png")
print("3. attention_peakiness.csv")
print("4. average_attention_values.csv")

print("\nFlat attention reference:", f"{1/128:.6f}")

print("\nAll Task 5 operations completed.")
