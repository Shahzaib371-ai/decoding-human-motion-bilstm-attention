
import os
import numpy as np
import torch
import torch.nn as nn

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

INPUT_SIZE = 9
HIDDEN_SIZE = 64
TIME_STEPS = 128
NUM_CLASSES = 6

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

# ==========================================
# 2. FIND UCI HAR DATASET
# ==========================================

def find_dataset_folder(root):

    for current, dirs, files in os.walk(root):

        train_folder = os.path.join(current, "train")
        test_folder = os.path.join(current, "test")

        train_signals = os.path.join(
            train_folder, "Inertial Signals"
        )

        test_signals = os.path.join(
            test_folder, "Inertial Signals"
        )

        required_train = [
            os.path.join(train_signals, name + "_train.txt")
            for name in CHANNELS
        ]

        required_test = [
            os.path.join(test_signals, name + "_test.txt")
            for name in CHANNELS
        ]

        train_label = os.path.join(train_folder, "y_train.txt")
        test_label = os.path.join(test_folder, "y_test.txt")

        if (
            all(os.path.isfile(f) for f in required_train)
            and all(os.path.isfile(f) for f in required_test)
            and os.path.isfile(train_label)
            and os.path.isfile(test_label)
        ):
            return current

    return None


# ==========================================
# 3. LOAD RAW SENSOR DATA
# ==========================================

def load_har_data(dataset_path, split="train"):

    signal_folder = os.path.join(
        dataset_path,
        split,
        "Inertial Signals"
    )

    signals = []

    for channel in CHANNELS:

        filename = f"{channel}_{split}.txt"

        filepath = os.path.join(
            signal_folder,
            filename
        )

        data = np.loadtxt(
            filepath,
            dtype=np.float32
        )

        signals.append(data)

    # Shape: (samples, 128, 9)
    X = np.stack(signals, axis=2)

    label_path = os.path.join(
        dataset_path,
        split,
        f"y_{split}.txt"
    )

    y = np.loadtxt(
        label_path,
        dtype=np.int64
    )

    # Convert labels 1-6 to 0-5
    y = y - 1

    assert X.shape[1] == TIME_STEPS
    assert X.shape[2] == INPUT_SIZE
    assert len(X) == len(y)

    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.long)

    return X, y


# ==========================================
# 4. CUSTOM RNN CELL
# ==========================================

class RNNCell(nn.Module):

    def __init__(self, input_size, hidden_size):

        super().__init__()

        self.input_layer = nn.Linear(
            input_size, hidden_size
        )

        self.hidden_layer = nn.Linear(
            hidden_size, hidden_size
        )

    def forward(self, x, h):

        h = torch.tanh(
            self.input_layer(x)
            + self.hidden_layer(h)
        )

        return h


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
                x[:, t, :],
                (h, c)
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

        output = torch.cat(
            (forward_output, backward_output),
            dim=2
        )

        return output


# ==========================================
# 8. ATTENTION MECHANISM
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
# 9. COMPLETE HAR MODEL
# ==========================================

class HARNet(nn.Module):

    def __init__(self):

        super().__init__()

        self.bilstm = BiLSTM(
            INPUT_SIZE,
            HIDDEN_SIZE
        )

        self.attention = Attention(
            HIDDEN_SIZE * 2
        )

        self.classifier = nn.Sequential(

            nn.Linear(
                HIDDEN_SIZE * 2, 64
            ),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(
                64, NUM_CLASSES
            )

        )

    def forward(self, x):

        # BiLSTM feature extraction
        features = self.bilstm(x)

        # Attention calculation
        context, alpha = self.attention(features)

        # Six activity predictions
        logits = self.classifier(context)

        return logits, alpha


# ==========================================
# 10. LOAD DATASET
# ==========================================

print("\nSearching for UCI HAR dataset...")

dataset_path = find_dataset_folder(BASE_DIR)

if dataset_path is None:

    dataset_path = find_dataset_folder(DATA_DIR)

if dataset_path is None:

    raise FileNotFoundError(
        "Raw UCI HAR Inertial Signals dataset not found. "
        "Make sure the extracted dataset contains train and "
        "test folders with Inertial Signals."
    )

print("Dataset found:", dataset_path)

# Load training data
X_train, y_train = load_har_data(
    dataset_path, "train"
)

# Load testing data
X_test, y_test = load_har_data(
    dataset_path, "test"
)

print("\nDataset loaded successfully!")

# ==========================================
# 11. CREATE MODEL
# ==========================================

model = HARNet().to(DEVICE)

# Test one batch
sample = X_train[:4].to(DEVICE)

model.eval()

with torch.no_grad():

    logits, attention_weights = model(sample)

    probabilities = torch.softmax(
        logits, dim=1
    )

# ==========================================
# 12. DISPLAY INFORMATION
# ==========================================

print("\n========== TASK 2 COMPLETED ==========")

print("Device:", DEVICE)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("Input features:", INPUT_SIZE)
print("Time steps:", TIME_STEPS)
print("Activities:", NUM_CLASSES)

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)

print("\nModel output shape:", logits.shape)

print(
    "Attention weights shape:",
    attention_weights.shape
)

print("\nPredicted probabilities:")
print(probabilities.cpu().numpy())

print("\nModel architecture:")
print(model)

print("\nTask 2 completed successfully!")
