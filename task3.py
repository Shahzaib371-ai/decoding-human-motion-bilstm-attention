
import os
import csv
import random
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import TensorDataset, DataLoader, random_split


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(RESULTS_DIR, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

INPUT_SIZE = 9
HIDDEN_SIZE = 64
NUM_CLASSES = 6
TIME_STEPS = 128

BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 0.001
VALIDATION_RATIO = 0.10

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("Device:", DEVICE)


# ==========================================
# 2. FIND DATASET
# ==========================================

CHANNELS = [
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z"
]


def find_dataset_folder(root):

    if not os.path.isdir(root):
        return None

    for current, dirs, files in os.walk(root):

        train_folder = os.path.join(current, "train")
        test_folder = os.path.join(current, "test")

        train_signals = os.path.join(
            train_folder, "Inertial Signals"
        )

        test_signals = os.path.join(
            test_folder, "Inertial Signals"
        )

        train_files = [
            os.path.join(
                train_signals, name + "_train.txt"
            )
            for name in CHANNELS
        ]

        test_files = [
            os.path.join(
                test_signals, name + "_test.txt"
            )
            for name in CHANNELS
        ]

        if (
            all(os.path.isfile(f) for f in train_files)
            and all(os.path.isfile(f) for f in test_files)
            and os.path.isfile(
                os.path.join(train_folder, "y_train.txt")
            )
            and os.path.isfile(
                os.path.join(test_folder, "y_test.txt")
            )
        ):
            return current

    return None


# ==========================================
# 3. LOAD RAW SENSOR DATA
# ==========================================

def load_har_data(dataset_path, split):

    signal_folder = os.path.join(
        dataset_path,
        split,
        "Inertial Signals"
    )

    signals = []

    for channel in CHANNELS:

        filename = channel + "_" + split + ".txt"

        filepath = os.path.join(
            signal_folder, filename
        )

        data = np.loadtxt(
            filepath,
            dtype=np.float32
        )

        signals.append(data)

    # Shape: samples x 128 x 9
    X = np.stack(signals, axis=2)

    label_path = os.path.join(
        dataset_path,
        split,
        "y_" + split + ".txt"
    )

    y = np.loadtxt(
        label_path,
        dtype=np.int64
    )

    # Labels 1-6 become 0-5
    y = y - 1

    assert X.shape[1] == TIME_STEPS
    assert X.shape[2] == INPUT_SIZE
    assert len(X) == len(y)

    return (
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long)
    )


print("\nSearching for dataset...")

dataset_path = find_dataset_folder(BASE_DIR)

if dataset_path is None:
    dataset_path = find_dataset_folder(DATA_DIR)

if dataset_path is None:
    raise FileNotFoundError(
        "UCI HAR raw Inertial Signals dataset not found. "
        "Run Task1.py/verify dataset extraction first."
    )

print("Dataset found:", dataset_path)


# Load training data only
X_train, y_train = load_har_data(
    dataset_path, "train"
)

print("Raw training data:", X_train.shape)
print("Training labels:", y_train.shape)


# ==========================================
# 4. CREATE TRAINING AND VALIDATION SPLIT
# ==========================================

dataset = TensorDataset(X_train, y_train)

validation_size = int(
    len(dataset) * VALIDATION_RATIO
)

training_size = len(dataset) - validation_size

generator = torch.Generator().manual_seed(SEED)

train_dataset, val_dataset = random_split(
    dataset,
    [training_size, validation_size],
    generator=generator
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("\nTraining samples:", training_size)
print("Validation samples:", validation_size)


# ==========================================
# 5. CUSTOM LSTM CELL
# ==========================================

class LSTMCell(nn.Module):

    def __init__(self, input_size, hidden_size):

        super().__init__()

        self.hidden_size = hidden_size

        self.linear = nn.Linear(
            input_size + hidden_size,
            hidden_size * 4
        )

    def forward(self, x, state):

        h, c = state

        combined = torch.cat((x, h), dim=1)

        gates = self.linear(combined)

        i, f, g, o = gates.chunk(4, dim=1)

        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)

        c = f * c + i * g

        h = o * torch.tanh(c)

        return h, c


# ==========================================
# 6. LSTM NETWORK
# ==========================================

class LSTM(nn.Module):

    def __init__(self, input_size, hidden_size):

        super().__init__()

        self.hidden_size = hidden_size

        self.cell = LSTMCell(
            input_size, hidden_size
        )

    def forward(self, x):

        batch_size, seq_len, _ = x.shape

        h = x.new_zeros(
            batch_size, self.hidden_size
        )

        c = x.new_zeros(
            batch_size, self.hidden_size
        )

        outputs = []

        for t in range(seq_len):

            h, c = self.cell(
                x[:, t, :], (h, c)
            )

            outputs.append(h)

        return torch.stack(outputs, dim=1)


# ==========================================
# 7. BIDIRECTIONAL LSTM
# ==========================================

class BiLSTM(nn.Module):

    def __init__(self, input_size, hidden_size):

        super().__init__()

        self.forward_lstm = LSTM(
            input_size, hidden_size
        )

        self.backward_lstm = LSTM(
            input_size, hidden_size
        )

    def forward(self, x):

        forward_output = self.forward_lstm(x)

        reversed_input = torch.flip(
            x, dims=[1]
        )

        backward_output = self.backward_lstm(
            reversed_input
        )

        backward_output = torch.flip(
            backward_output, dims=[1]
        )

        return torch.cat(
            (forward_output, backward_output),
            dim=2
        )


# ==========================================
# 8. ATTENTION
# ==========================================

class Attention(nn.Module):

    def __init__(self, hidden_size):

        super().__init__()

        self.score = nn.Linear(
            hidden_size, 1
        )

    def forward(self, x):

        scores = self.score(x).squeeze(-1)

        alpha = torch.softmax(
            scores, dim=1
        )

        context = torch.sum(
            x * alpha.unsqueeze(-1),
            dim=1
        )

        return context, alpha


# ==========================================
# 9. HAR MODEL
# ==========================================

class HARNet(nn.Module):

    def __init__(self):

        super().__init__()

        self.bilstm = BiLSTM(
            INPUT_SIZE, HIDDEN_SIZE
        )

        self.attention = Attention(
            HIDDEN_SIZE * 2
        )

        self.classifier = nn.Sequential(

            nn.Linear(HIDDEN_SIZE * 2, 64),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(64, NUM_CLASSES)

        )

    def forward(self, x):

        features = self.bilstm(x)

        context, alpha = self.attention(features)

        logits = self.classifier(context)

        return logits, alpha


# ==========================================
# 10. INITIALIZE MODEL
# ==========================================

model = HARNet().to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

best_val_loss = float("inf")

history = {
    "train_loss": [],
    "val_loss": [],
    "train_accuracy": [],
    "val_accuracy": []
}


# ==========================================
# 11. TRAINING FUNCTION
# ==========================================

def train_one_epoch():

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:

        inputs = inputs.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs, attention = model(inputs)

        loss = criterion(outputs, labels)

        loss.backward()

        # Prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total_loss += loss.item() * labels.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

    average_loss = total_loss / total

    accuracy = 100.0 * correct / total

    return average_loss, accuracy


# ==========================================
# 12. VALIDATION FUNCTION
# ==========================================

def validate():

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for inputs, labels in val_loader:

            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs, attention = model(inputs)

            loss = criterion(outputs, labels)

            total_loss += (
                loss.item() * labels.size(0)
            )

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    average_loss = total_loss / total

    accuracy = 100.0 * correct / total

    return average_loss, accuracy


# ==========================================
# 13. TRAINING LOOP
# ==========================================

print("\n====================================")
print("STARTING HAR MODEL TRAINING")
print("====================================")

checkpoint_path = os.path.join(
    RESULTS_DIR, "best_model.pth"
)

for epoch in range(EPOCHS):

    train_loss, train_acc = train_one_epoch()

    val_loss, val_acc = validate()

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)

    history["train_accuracy"].append(train_acc)
    history["val_accuracy"].append(val_acc)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"| Train Loss: {train_loss:.4f} "
        f"| Train Acc: {train_acc:.2f}% "
        f"| Val Loss: {val_loss:.4f} "
        f"| Val Acc: {val_acc:.2f}%"
    )

    # Save best model
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save({

            "model_state_dict": model.state_dict(),

            "optimizer_state_dict": optimizer.state_dict(),

            "epoch": epoch + 1,

            "best_val_loss": best_val_loss,

            "val_accuracy": val_acc,

            "input_size": INPUT_SIZE,

            "hidden_size": HIDDEN_SIZE,

            "num_classes": NUM_CLASSES,

            "time_steps": TIME_STEPS

        }, checkpoint_path)

        print("Best model saved!")


# ==========================================
# 14. SAVE TRAINING HISTORY
# ==========================================

csv_path = os.path.join(
    RESULTS_DIR, "training_history.csv"
)

with open(csv_path, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Epoch",
        "Training Loss",
        "Validation Loss",
        "Training Accuracy",
        "Validation Accuracy"
    ])

    for i in range(EPOCHS):

        writer.writerow([
            i + 1,
            history["train_loss"][i],
            history["val_loss"][i],
            history["train_accuracy"][i],
            history["val_accuracy"][i]
        ])


# ==========================================
# 15. PLOT TRAINING CURVES
# ==========================================

epochs_range = range(1, EPOCHS + 1)

plt.figure(figsize=(12, 5))

# Loss graph
plt.subplot(1, 2, 1)

plt.plot(
    epochs_range,
    history["train_loss"],
    label="Training Loss"
)

plt.plot(
    epochs_range,
    history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.grid(True)

# Accuracy graph
plt.subplot(1, 2, 2)

plt.plot(
    epochs_range,
    history["train_accuracy"],
    label="Training Accuracy"
)

plt.plot(
    epochs_range,
    history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Training and Validation Accuracy")
plt.legend()
plt.grid(True)

plt.tight_layout()

graph_path = os.path.join(
    RESULTS_DIR, "training_curves.png"
)

plt.savefig(graph_path, dpi=300)

plt.close()


# ==========================================
# 16. FINAL RESULTS
# ==========================================

print("\n====================================")
print("TASK 3 COMPLETED SUCCESSFULLY")
print("====================================")

print("Best validation loss:", best_val_loss)

print("Best model:", checkpoint_path)

print("Training history:", csv_path)

print("Training graphs:", graph_path)

print("\nFinal training accuracy:",
      f"{history['train_accuracy'][-1]:.2f}%")

print("Final validation accuracy:",
      f"{history['val_accuracy'][-1]:.2f}%")

print("\nAll Task 3 files saved successfully!")
