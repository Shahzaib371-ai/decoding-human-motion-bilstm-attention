
import os
import csv
import numpy as np

# ==================================================
# 1. PROJECT PATHS
# ==================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

CONFUSION_PATH = os.path.join(
    RESULTS_DIR, "confusion_matrix.csv"
)

ATTENTION_PATH = os.path.join(
    RESULTS_DIR, "attention_peakiness.csv"
)

ANALYSIS_PATH = os.path.join(
    RESULTS_DIR, "analysis.md"
)

os.makedirs(RESULTS_DIR, exist_ok=True)

# ==================================================
# 2. ACTIVITY NAMES
# ==================================================

activity_names = [
    "Walking",
    "Walking Upstairs",
    "Walking Downstairs",
    "Sitting",
    "Standing",
    "Laying"
]

moving_activities = [
    "Walking",
    "Walking Upstairs",
    "Walking Downstairs"
]

still_activities = [
    "Sitting",
    "Standing",
    "Laying"
]

NUM_CLASSES = 6

# ==================================================
# 3. CHECK REQUIRED FILES
# ==================================================

if not os.path.isfile(CONFUSION_PATH):
    raise FileNotFoundError(
        "confusion_matrix.csv not found. "
        "Run Task4.py first."
    )

if not os.path.isfile(ATTENTION_PATH):
    raise FileNotFoundError(
        "attention_peakiness.csv not found. "
        "Run Task5.py first."
    )

# ==================================================
# 4. LOAD CONFUSION MATRIX
# ==================================================

print("\nLoading confusion matrix...")

confusion_matrix = np.zeros(
    (NUM_CLASSES, NUM_CLASSES),
    dtype=np.int64
)

with open(
    CONFUSION_PATH,
    "r",
    encoding="utf-8"
) as file:

    reader = csv.reader(file)

    header = next(reader)

    for i, row in enumerate(reader):

        if i >= NUM_CLASSES:
            break

        if len(row) < NUM_CLASSES + 1:
            raise ValueError(
                "Incorrect confusion_matrix.csv format."
            )

        confusion_matrix[i] = [
            int(value) for value in row[1:NUM_CLASSES + 1]
        ]

print("Confusion matrix loaded successfully.")

print("\nConfusion Matrix:")
print(confusion_matrix)

# ==================================================
# 5. FIND TWO MOST CONFUSED ACTIVITIES
# ==================================================

print("\nFinding most confused activities...")

# Copy matrix and remove diagonal values
# Diagonal values represent correct predictions.

off_diagonal = confusion_matrix.copy()

np.fill_diagonal(off_diagonal, 0)

# Find largest off-diagonal value
actual_index, predicted_index = np.unravel_index(
    np.argmax(off_diagonal),
    off_diagonal.shape
)

maximum_confusion = off_diagonal[
    actual_index,
    predicted_index
]

actual_activity = activity_names[actual_index]
predicted_activity = activity_names[predicted_index]

print("\nMost confused activity pair:")
print("Actual activity:", actual_activity)
print("Predicted activity:", predicted_activity)
print("Number of incorrect predictions:", maximum_confusion)

# ==================================================
# 6. LOAD ATTENTION PEAKINESS RESULTS
# ==================================================

print("\nLoading attention peakiness results...")

attention_results = {}

with open(
    ATTENTION_PATH,
    "r",
    encoding="utf-8"
) as file:

    reader = csv.DictReader(file)

    required_columns = [
        "Activity",
        "Mean Maximum Attention"
    ]

    for column in required_columns:
        if column not in reader.fieldnames:
            raise ValueError(
                f"Missing column in attention_peakiness.csv: {column}"
            )

    for row in reader:

        activity = row["Activity"].strip()

        value = float(
            row["Mean Maximum Attention"]
        )

        attention_results[activity] = value

print("Attention results loaded successfully.")

# Check that all six activities are available
for activity in activity_names:

    if activity not in attention_results:
        raise ValueError(
            f"Attention result missing for {activity}."
        )

# ==================================================
# 7. CALCULATE MOVING AND STILL ATTENTION
# ==================================================

moving_values = [
    attention_results[name]
    for name in moving_activities
]

still_values = [
    attention_results[name]
    for name in still_activities
]

moving_average = np.mean(moving_values)
still_average = np.mean(still_values)

print("\nAttention peakiness comparison:")

print(
    "Moving activities average:",
    f"{moving_average:.6f}"
)

print(
    "Still activities average:",
    f"{still_average:.6f}"
)

# Determine which group has more peaked attention
if moving_average > still_average:

    attention_comparison = "MOVING"

    attention_explanation = (
        "Moving activities have higher mean maximum attention. "
        "This suggests that the model concentrates more attention "
        "on particular time steps during movement. These time steps "
        "may contain useful movement information, such as steps "
        "or changes in acceleration."
    )

elif still_average > moving_average:

    attention_comparison = "STILL"

    attention_explanation = (
        "Still activities have higher mean maximum attention. "
        "This suggests that the model concentrates more attention "
        "on particular time steps when identifying still activities. "
        "These time steps may contain useful posture or orientation "
        "information."
    )

else:

    attention_comparison = "EQUALLY PEAKED"

    attention_explanation = (
        "Moving and still activities have equal average mean maximum "
        "attention. Therefore, neither group has higher attention "
        "peakiness based on this comparison."
    )

# ==================================================
# 8. GENERATE ATTENTION RESULTS TABLE
# ==================================================

attention_table = ""

for activity in activity_names:

    attention_table += (
        f"| {activity} | "
        f"{attention_results[activity]:.6f} |\n"
    )

# ==================================================
# 9. GENERATE ANALYSIS REPORT
# ==================================================

print("\nGenerating Task 6 analysis report...")

analysis = f"""# Task 6 – Analysis

## 6.1 Why is the validation set chosen by person rather than by picking random windows?

The validation set is chosen by person to test whether the model can recognise activities performed by people it has not seen during training.

In the UCI HAR dataset, neighbouring windows overlap by 50%. Therefore, two nearby windows can contain many of the same sensor readings. If windows are randomly divided, very similar data may appear in both the training and validation sets.

This can cause data leakage and make validation accuracy look higher than the model's real ability to generalise. Splitting by person reduces this problem because the validation data comes from different participants.

## 6.2 Which two activities are confused most often? Why are they hard to separate from a waist-worn phone?

According to the confusion matrix generated in Task 4, the most confused activity pair is:

- Actual activity: **{actual_activity}**
- Predicted activity: **{predicted_activity}**
- Incorrect predictions: **{maximum_confusion}**

These activities are difficult to separate because their waist-worn sensor signals may have similar acceleration patterns.

A phone worn at the waist measures movement around the waist rather than the movement of every body part. Therefore, activities with similar waist acceleration patterns can be difficult for the model to distinguish.

The Task 1.3 signal plots should be used to confirm the specific similarities between these two activities.

## 6.3 LAYING is usually recognised almost perfectly. Which of the 9 signals makes it easy, and why?

The total acceleration X, Y, and Z signals are especially useful for recognising LAYING because they contain the gravity component.

When a person changes from standing to lying down, the phone's orientation relative to gravity changes. This produces a different pattern across the three acceleration axes.

The body acceleration signals and gyroscope signals can also help. During LAYING, body movement and rotation are usually limited.

The model uses all nine signals together, so the total acceleration signals should not be described as the only reason without a separate feature-importance experiment.

## 6.4 Is the attention more peaked for moving or for still activities?

The attention peakiness results are:

| Activity | Mean Maximum Attention |
|---|---:|
{attention_table}
| **Moving activities average** | **{moving_average:.6f}** |
| **Still activities average** | **{still_average:.6f}** |

The attention is more peaked for **{attention_comparison}** activities.

{attention_explanation}

A higher maximum attention value means that a larger share of the attention is assigned to one or a few time steps. A lower maximum value means that attention is more spread across the window.

The reference value for perfectly flat attention is approximately 0.0078.

## 6.5 Why is a bidirectional LSTM allowed here, and in what kind of task would it not be allowed?

A bidirectional LSTM is allowed because each HAR input is a complete 128-time-step window.

The model receives the entire window before making its activity prediction. Therefore, it can read the sensor signals from beginning to end and from end to beginning.

A bidirectional LSTM would not be suitable for a strictly real-time prediction task where future sensor readings are not available.

For example, an online activity detection system must make predictions using only the readings received up to the current moment. A unidirectional LSTM is more suitable for that situation.

## 6.6 Why does an LSTM keep information over 128 steps better than a plain RNN? What problem does gradient clipping guard against?

An LSTM has a cell state that can carry information across many time steps.

Its update equation is:

\\[
c_t = f_t \\odot c_{{t-1}} + i_t \\odot g_t
\\]

The forget gate controls how much previous information is kept. The input gate controls how much new information is added.

When the forget gate keeps important information, the cell state can carry it forward through many of the 128 time steps. This helps the LSTM learn long-term patterns.

A plain RNN repeatedly updates its hidden state and can have difficulty preserving information over long sequences.

During training, gradients may become extremely small (vanishing gradients) or extremely large (exploding gradients).

Gradient clipping limits the gradient magnitude to reduce the risk of exploding gradients and unstable parameter updates. It does not solve every vanishing-gradient problem.

---

## Reference results

- Most confused activities: {actual_activity} and {predicted_activity}
- Incorrect predictions for this pair: {maximum_confusion}
- Moving attention average: {moving_average:.6f}
- Still attention average: {still_average:.6f}
- More peaked attention: {attention_comparison}
- Flat attention reference: {1/128:.6f}

"""

# ==================================================
# 10. SAVE ANALYSIS.MD
# ==================================================

with open(
    ANALYSIS_PATH,
    "w",
    encoding="utf-8"
) as file:

    file.write(analysis)

print("\n======================================")
print("TASK 6 COMPLETED SUCCESSFULLY")
print("======================================")

print("\nAnalysis report saved at:")
print(ANALYSIS_PATH)

print("\nMost confused activities:")
print(actual_activity, "->", predicted_activity)

print("Incorrect predictions:", maximum_confusion)

print("\nMoving attention average:", f"{moving_average:.6f}")
print("Still attention average:", f"{still_average:.6f}")

print("\nMore peaked attention:", attention_comparison)

print("\nOpen results/analysis.md to read your report.")
