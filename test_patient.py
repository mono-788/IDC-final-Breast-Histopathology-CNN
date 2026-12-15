import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from PIL import Image
from matplotlib.colors import ListedColormap

# Load trained model
model = tf.keras.models.load_model("IDC_final_model.keras")

# Load all patients data
patients_df = pd.read_csv("patients.csv")

# Get available patient IDs
patient_ids = sorted(
    patients_df["patient"].astype(str).unique()
)

# Select patient
print("Available Patient IDs:")
print(patient_ids)

selected_patient = input("Enter Patient ID: ")

# Get selected patient's images
patient_df = patients_df[
    patients_df["patient"].astype(str) == selected_patient
].copy()

if patient_df.empty:
    raise ValueError("Patient ID not found!")

print("Selected Patient:", selected_patient)
print("Total Images:", len(patient_df))

# Prediction threshold
threshold = 0.5

print("Model loaded successfully!")
print("Patient data loaded successfully!")
def load_patient_images(patient_df):

    images = []

    for path in patient_df["path"]:

        image = Image.open(path).convert("RGB")

        image = image.resize((96, 96))

        image = np.asarray(image, dtype="float32") / 255.0

        images.append(image)

    return np.array(images)


X_patient = load_patient_images(patient_df)

print("Images shape:", X_patient.shape)

# Predict probabilities
prob = model.predict(
    X_patient,
    batch_size=64,
    verbose=1
).ravel()

# Apply threshold
pred = (prob >= threshold).astype(int)

print("Predictions completed!")
print("IDC patches:", (pred == 1).sum())
print("Non-IDC patches:", (pred == 0).sum())

# Extract x and y coordinates from image paths
xy = patient_df["path"].str.extract(
    r"_x(\d+)_y(\d+)_class"
).astype(int)

gx = (xy[0] // 50).values
gy = (xy[1] // 50).values

# Shift coordinates to start from zero
gx = gx - gx.min()
gy = gy - gy.min()

# Determine map dimensions
shape = (gy.max() + 1, gx.max() + 1)

print("Map shape:", shape)

# Get actual labels
labels = patient_df["label"].astype(int).values

# Create actual map
actual = np.full(shape, np.nan)
actual[gy, gx] = labels

# Compare actual labels with predictions
result = np.where(
    labels == 1,
    np.where(pred == 1, 3, 2),
    np.where(pred == 1, 1, 0)
)

# Create predicted map
predicted = np.full(shape, np.nan)
predicted[gy, gx] = result

print("Actual map shape:", actual.shape)
print("Predicted map shape:", predicted.shape)

# Colors for actual map
actual_cmap = ListedColormap(["blue", "lime"])
actual_cmap.set_bad("white")

# Colors for predicted map
pred_cmap = ListedColormap(["blue", "yellow", "red", "lime"])
pred_cmap.set_bad("white")

# Create figure
fig, ax = plt.subplots(1, 2, figsize=(16, 8))

# Calculate IDC percentages
actual_percentage = labels.mean() * 100
predicted_percentage = pred.mean() * 100
# Draw actual map
ax[0].imshow(actual, cmap=actual_cmap, vmin=0, vmax=1)
ax[0].set_title(f"Actual IDC: {actual_percentage:.1f}%")

# Draw predicted map
ax[1].imshow(predicted, cmap=pred_cmap, vmin=0, vmax=3)
ax[1].set_title(f"Predicted IDC: {predicted_percentage:.1f}%")

# Hide axes
for a in ax:
    a.axis("off")

plt.tight_layout()
plt.show()
# Print map explanation
print("Left: green = IDC, blue = non-IDC")
print("Right: green = TP, red = FN (missed IDC), yellow = FP (false alarm), blue = TN | White = no patch")

# Calculate counts
tp = ((pred == 1) & (labels == 1)).sum()
fp = ((pred == 1) & (labels == 0)).sum()
fn = ((pred == 0) & (labels == 1)).sum()
tn = ((pred == 0) & (labels == 0)).sum()

# Print results
print(
    f"Patches: {len(patient_df)} | "
    f"TP: {tp} | FP: {fp} | "
    f"FN: {fn} | TN: {tn}"
)