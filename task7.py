
import streamlit as st
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from Task2 import HARNet, find_dataset_folder, load_har_data

# -------------------- SETTINGS --------------------

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "results" / "best_model.pth"

ACTIVITIES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING"
]

SIGNAL_NAMES = [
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

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------- PAGE SETTINGS --------------------

st.set_page_config(
    page_title="UCI HAR Activity Recognition",
    page_icon="🏃",
    layout="wide"
)

st.title("Human Activity Recognition")
st.subheader("BiLSTM with Attention Mechanism")

st.write(
    "Select a test window from the UCI HAR dataset or upload "
    "a CSV file containing 128 time steps and 9 signal channels."
)

# -------------------- LOAD TRAINED MODEL --------------------

@st.cache_resource
def load_trained_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    model = HARNet().to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model


# -------------------- LOAD OFFICIAL TEST DATA --------------------

@st.cache_data
def load_test_dataset():
    dataset_path = find_dataset_folder(ROOT)

    if dataset_path is None:
        raise FileNotFoundError(
            "UCI HAR Dataset folder was not found. "
            "Check data/extracted/UCI HAR Dataset."
        )

    X_test, y_test = load_har_data(dataset_path, "test")

    return X_test, y_test


# -------------------- PREDICTION --------------------

def predict_activity(model, signal_data):

    # Input shape: (128, 9)
    signal_data = np.asarray(signal_data, dtype=np.float32)

    if signal_data.shape != (128, 9):
        raise ValueError(
            f"Expected input shape (128, 9), "
            f"but received {signal_data.shape}."
        )

    # Add batch dimension: (1, 128, 9)
    input_tensor = torch.tensor(
        signal_data,
        dtype=torch.float32
    ).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits, attention = model(input_tensor)

        probabilities = torch.softmax(logits, dim=1)

    probabilities = probabilities.cpu().numpy()[0]
    attention = attention.cpu().numpy()[0]

    predicted_class = int(np.argmax(probabilities))

    return predicted_class, probabilities, attention


# -------------------- SIGNAL PLOT --------------------

def plot_signals(signal_data):

    fig, axes = plt.subplots(
        9, 1,
        figsize=(12, 15),
        sharex=True
    )

    time_steps = np.arange(128)

    for i in range(9):
        axes[i].plot(time_steps, signal_data[:, i])
        axes[i].set_ylabel(SIGNAL_NAMES[i], fontsize=8)
        axes[i].grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time Steps")

    fig.suptitle("Input Sensor Signals", fontsize=15)
    fig.tight_layout()

    return fig


# -------------------- PROBABILITY PLOT --------------------

def plot_probabilities(probabilities):

    fig, ax = plt.subplots(figsize=(10, 5))

    percentages = probabilities * 100

    bars = ax.bar(
        ACTIVITIES,
        percentages
    )

    ax.set_title("Prediction Probability for Each Activity")
    ax.set_ylabel("Probability (%)")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.3)

    for bar, value in zip(bars, percentages):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{value:.2f}%",
            ha="center",
            fontsize=8
        )

    fig.tight_layout()

    return fig


# -------------------- ATTENTION PLOT --------------------

def plot_attention(attention):

    fig, ax = plt.subplots(figsize=(12, 4))

    time_steps = np.arange(128)

    ax.plot(
        time_steps,
        attention,
        linewidth=1.5
    )

    ax.fill_between(
        time_steps,
        attention,
        alpha=0.2
    )

    ax.set_title("Attention Weights Over Time")
    ax.set_xlabel("Time Steps")
    ax.set_ylabel("Attention Weight")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    return fig


# -------------------- INPUT SELECTION --------------------

st.sidebar.header("Input Selection")

input_method = st.sidebar.radio(
    "Choose input method:",
    [
        "Select UCI HAR Test Window",
        "Upload CSV File"
    ]
)

signal_data = None
true_label = None
sample_description = ""

try:
    model = load_trained_model()

    if input_method == "Select UCI HAR Test Window":

        X_test, y_test = load_test_dataset()

        st.sidebar.success(
            f"Test dataset loaded: {len(X_test)} windows"
        )

        sample_index = st.sidebar.number_input(
            "Select test window index:",
            min_value=0,
            max_value=len(X_test) - 1,
            value=0,
            step=1
        )

        signal_data = X_test[int(sample_index)]
        true_label = int(y_test[int(sample_index)])

        sample_description = f"Official test window #{int(sample_index)}"

    else:

        uploaded_file = st.sidebar.file_uploader(
            "Upload CSV file",
            type=["csv"]
        )

        if uploaded_file is not None:

            try:
                uploaded_df = pd.read_csv(
                    uploaded_file,
                    header=None
                )

                # Support CSV files that contain a header row.
                if uploaded_df.shape != (128, 9):
                    uploaded_file.seek(0)
                    uploaded_df = pd.read_csv(uploaded_file)

                if uploaded_df.shape != (128, 9):
                    st.error(
                        "Invalid CSV shape. Your file must contain "
                        "exactly 128 rows and 9 columns."
                    )
                    st.stop()

                signal_data = uploaded_df.to_numpy(
                    dtype=np.float32
                )

                if not np.isfinite(signal_data).all():
                    st.error(
                        "CSV contains missing or non-numeric values."
                    )
                    st.stop()

                sample_description = uploaded_file.name

            except Exception as error:
                st.error(f"Could not read CSV file: {error}")
                st.stop()

    # -------------------- DISPLAY RESULTS --------------------

    if signal_data is not None:

        predicted_class, probabilities, attention = predict_activity(
            model,
            signal_data
        )

        st.divider()

        st.header("Prediction Results")

        st.write(f"**Input:** {sample_description}")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Predicted Activity",
                ACTIVITIES[predicted_class]
            )

        with col2:
            st.metric(
                "Prediction Confidence",
                f"{probabilities[predicted_class] * 100:.2f}%"
            )

        if true_label is not None:
            st.write(
                f"**Actual Activity:** {ACTIVITIES[true_label]}"
            )

            if predicted_class == true_label:
                st.success("The prediction is correct.")
            else:
                st.warning("The prediction is incorrect.")

        # -------------------- SIGNALS --------------------

        st.divider()
        st.header("1. Input Sensor Signals")

        st.pyplot(
            plot_signals(signal_data),
            use_container_width=True
        )

        # -------------------- PROBABILITIES --------------------

        st.divider()
        st.header("2. Activity Probabilities")

        probability_df = pd.DataFrame({
            "Activity": ACTIVITIES,
            "Probability (%)": probabilities * 100
        })

        st.dataframe(
            probability_df,
            use_container_width=True,
            hide_index=True
        )

        st.pyplot(
            plot_probabilities(probabilities),
            use_container_width=True
        )

        # -------------------- ATTENTION --------------------

        st.divider()
        st.header("3. Attention Weights")

        st.write(
            "The attention weights show how much importance "
            "the trained network assigns to each time step."
        )

        st.pyplot(
            plot_attention(attention),
            use_container_width=True
        )

        # -------------------- ATTENTION VALIDATION --------------------

        st.write(
            f"**Sum of attention weights:** {attention.sum():.6f}"
        )

        # -------------------- DOWNLOAD RESULTS --------------------

        results_df = pd.DataFrame({
            "Activity": ACTIVITIES,
            "Probability": probabilities
        })

        st.download_button(
            label="Download Prediction Results",
            data=results_df.to_csv(index=False),
            file_name="prediction_results.csv",
            mime="text/csv"
        )

except Exception as error:
    st.error(f"Application error: {error}")

    st.info(
        "Check that Task2.py, results/best_model.pth, "
        "and the extracted UCI HAR dataset are available."
    )
