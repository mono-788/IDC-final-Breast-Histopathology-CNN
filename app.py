
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import zipfile
import gdown

from pathlib import Path
from PIL import Image
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap


# Prediction threshold
threshold = 0.5

# Google Drive file ID
DRIVE_FILE_ID = "1PSEVI59d03laKlPsIx0asphRa6J7XoIQ"


# Load trained model
@st.cache_resource
def load_model():

    return tf.keras.models.load_model("IDC_final_model.keras")


model = load_model()


# App title
st.title("Breast Histopathology IDC Classification")

st.write("Upload a histopathology image to predict IDC.")


# --------------------------------------------------
# Individual Image Classification
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image")

    # Preprocessing
    image = image.resize((96, 96))

    img_array = tf.keras.preprocessing.image.img_to_array(image)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Prediction
    probability = model.predict(
        img_array,
        verbose=0
    )[0][0]

    predicted_label = int(probability >= threshold)

    # Display result
    st.subheader("Prediction Results")

    if predicted_label == 1:
        st.error("Prediction: IDC")
    else:
        st.success("Prediction: Non-IDC")

    st.write(f"IDC Probability: {probability:.3f}")


# --------------------------------------------------
# Load Patient Data from Google Drive
# --------------------------------------------------

@st.cache_data(show_spinner=False)
def load_patient_data():

    zip_path = Path("patient_images.zip")
    csv_path = Path("patients.csv")
    images_path = Path("images")

    # Download and extract dataset if needed
    if not csv_path.exists() or not images_path.exists():

        if not zip_path.exists():

            with st.spinner("Downloading patient dataset..."):

                downloaded_file = gdown.download(
                    id=DRIVE_FILE_ID,
                    output=str(zip_path),
                    quiet=False
                )

                if downloaded_file is None:
                    raise RuntimeError(
                        "Could not download the dataset from Google Drive."
                    )

        with st.spinner("Extracting patient dataset..."):

            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(".")

    # Check required files
    if not csv_path.exists():
        raise FileNotFoundError("patients.csv was not found.")

    if not images_path.exists():
        raise FileNotFoundError("images folder was not found.")

    patients_df = pd.read_csv(csv_path)

    return patients_df


# --------------------------------------------------
# Load and preprocess patient images
# --------------------------------------------------

def load_patient_images(patient_df):

    images = []

    for path in patient_df["path"]:

        image = Image.open(path).convert("RGB")

        image = image.resize((96, 96))

        image = np.asarray(
            image,
            dtype="float32"
        ) / 255.0

        images.append(image)

    return np.array(images)


# --------------------------------------------------
# Patient Map
# --------------------------------------------------

st.header("Patient Map")

# Initialize session state
if "patient_map_loaded" not in st.session_state:
    st.session_state.patient_map_loaded = False


# Load patient data only when requested
if st.button("Load Patient Map Data"):

    st.session_state.patient_map_loaded = True


if st.session_state.patient_map_loaded:

    try:

        with st.spinner("Loading patient data..."):

            patients_df = load_patient_data()

        # Get available patient IDs
        patient_ids = sorted(
            patients_df["patient"].astype(str).unique()
        )

        st.success("Patient data loaded successfully.")

        # Select patient
        selected_patient = st.selectbox(
            "Select Patient ID",
            ["Choose a patient"] + patient_ids
        )

        if selected_patient == "Choose a patient":

            st.info("Please select a patient to view the map.")

        else:

            # Get selected patient's images
            patient_df = patients_df[
                patients_df["patient"].astype(str) == selected_patient
            ].copy()

            st.write(f"Selected Patient: {selected_patient}")
            st.write(f"Total Images: {len(patient_df)}")

            if st.button("Show Patient Map"):

                if patient_df.empty:

                    st.warning("No images found for this patient.")

                else:

                    # Load patient image patches
                    X_patient = load_patient_images(patient_df)

                    # Predict probabilities
                    prob = model.predict(
                        X_patient,
                        batch_size=64,
                        verbose=0
                    ).ravel()

                    # Apply threshold
                    pred = (prob >= threshold).astype(int)

                    # Extract x and y coordinates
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

                    # Colors for actual map
                    actual_cmap = ListedColormap(["blue", "lime"])
                    actual_cmap.set_bad("white")

                    # Colors for predicted map
                    pred_cmap = ListedColormap(
                        ["blue", "yellow", "red", "lime"]
                    )
                    pred_cmap.set_bad("white")

                    # Calculate IDC percentages
                    actual_percentage = labels.mean() * 100
                    predicted_percentage = pred.mean() * 100

                    # Create figure
                    fig, ax = plt.subplots(
                        1,
                        2,
                        figsize=(16, 8)
                    )

                    # Draw actual map
                    ax[0].imshow(
                        actual,
                        cmap=actual_cmap,
                        vmin=0,
                        vmax=1
                    )

                    ax[0].set_title(
                        f"Actual IDC: {actual_percentage:.1f}%"
                    )

                    actual_legend = [
                        Patch(facecolor="blue", label="Non-IDC"),
                        Patch(facecolor="lime", label="IDC")
                    ]

                    ax[0].legend(
                        handles=actual_legend,
                        loc="upper right"
                    )

                    # Draw predicted map
                    ax[1].imshow(
                        predicted,
                        cmap=pred_cmap,
                        vmin=0,
                        vmax=3
                    )

                    ax[1].set_title(
                        f"Predicted IDC: {predicted_percentage:.1f}%"
                    )

                    pred_legend = [
                        Patch(facecolor="blue", label="TN"),
                        Patch(facecolor="yellow", label="FP"),
                        Patch(facecolor="red", label="FN"),
                        Patch(facecolor="lime", label="TP")
                    ]

                    ax[1].legend(
                        handles=pred_legend,
                        loc="upper right"
                    )

                    # Hide axes
                    for a in ax:
                        a.axis("off")

                    plt.tight_layout()

                    # Display maps
                    st.pyplot(fig)

                    plt.close(fig)

                    # Calculate prediction results
                    tp = ((pred == 1) & (labels == 1)).sum()
                    fp = ((pred == 1) & (labels == 0)).sum()
                    fn = ((pred == 0) & (labels == 1)).sum()
                    tn = ((pred == 0) & (labels == 0)).sum()

                    # Display results
                    st.subheader("Patient Map Results")

                    col1, col2, col3, col4 = st.columns(4)

                    col1.metric("TP", int(tp))
                    col2.metric("FP", int(fp))
                    col3.metric("FN", int(fn))
                    col4.metric("TN", int(tn))

                    st.write(f"Total Patches: {len(patient_df)}")

    except Exception as e:

        st.error(f"Could not load Patient Map data: {e}")
