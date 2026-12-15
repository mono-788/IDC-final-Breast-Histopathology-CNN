# Breast Histopathology IDC Classification

A Deep Learning project for classifying breast histopathology image patches to identify Invasive Ductal Carcinoma (IDC). The project includes a trained Convolutional Neural Network (CNN), an interactive Streamlit web application, and a REST API built with FastAPI.

## 1. Project Overview

This project focuses on developing and deploying a Convolutional Neural Network (CNN) model to classify breast histopathology image patches into two categories:

- **Non-IDC (Class 0):** Image patches that do not contain Invasive Ductal Carcinoma.
- **IDC (Class 1):** Image patches containing Invasive Ductal Carcinoma.

The trained model is integrated into a web application that supports individual image classification and patient-level patch visualization.

The project also provides a REST API using FastAPI to perform predictions on uploaded images.

## 2. About the Dataset

### Context

Invasive Ductal Carcinoma (IDC) is the most common subtype of breast cancer.

Identifying and delineating IDC regions within whole-mount breast histopathology slides is an important step in automated breast cancer image analysis.

### Dataset Content

The original dataset consists of 162 whole-mount breast cancer specimen images scanned at 40× magnification.

A total of 277,524 image patches, each measuring 50 × 50 pixels, were extracted from these slides.

The original dataset contains two classes:

| Class | Description | Number of Patches |
|---|---|---:|
| 0 | IDC Negative (Non-IDC) | 198,738 |
| 1 | IDC Positive (IDC) | 78,786 |
| **Total** | | **277,524** |

### Dataset Source

The dataset is publicly available on Kaggle:

[Breast Histopathology Images – Kaggle](https://www.kaggle.com/datasets/paultimothymooney/breast-histopathology-images)

### Image Naming Convention

Each image filename follows this format:

`u_xX_yY_classC.png`

Example:

`10253_idx5_x1351_y1101_class0.png`

The filename components represent:

- `u`: Patient identifier (e.g., `10253_idx5`).
- `X`: X-coordinate of the patch location in the original slide.
- `Y`: Y-coordinate of the patch location in the original slide.
- `C`: Class label:
  - `0`: Non-IDC.
  - `1`: IDC.

## 3. Dataset Preparation

The following preprocessing and preparation steps were performed:

1. Image paths, patient IDs, and labels were organized into a Pandas DataFrame.
2. Duplicate image detection was performed using SHA-256 hashing.
3. No exact duplicate images were detected in the dataset.
4. Data splitting was performed at the patient level to prevent patient overlap between training, validation, and test sets.
5. Original 50 × 50 image patches were resized to 96 × 96 pixels.
6. Pixel values were normalized to the range [0, 1].

## 4. Model Information

| Property | Description |
|---|---|
| Model Architecture | Convolutional Neural Network (CNN) |
| Framework | TensorFlow / Keras |
| Input Image Size | 96 × 96 pixels |
| Input Channels | 3 (RGB) |
| Preprocessing | Resizing and normalization |
| Output | Binary classification |
| Classification Threshold | 0.5 |
| Saved Model Format | `.keras` |

The trained model is saved as:

`IDC_final_model.keras`

## 5. Project Features

### A. Individual Image Classification

The Streamlit application allows users to:

- Upload a breast histopathology image.
- Display the uploaded image.
- Automatically preprocess the image.
- Predict whether the image belongs to IDC or Non-IDC.
- Display the predicted class and IDC probability.

### B. Patient Map Visualization

The application also provides a Patient Map feature for visualizing image patches belonging to a selected patient.

Users can:

- Select a patient using their unique patient ID.
- View the actual distribution of IDC and Non-IDC patches.
- View the model's predicted patch distribution.
- Compare actual and predicted classifications.
- Visualize:
  - True Positives (TP).
  - True Negatives (TN).
  - False Positives (FP).
  - False Negatives (FN).
- View patch-level classification statistics.

**Note:** The Patient Map visualizes individual image patch predictions. It does not provide a patient-level medical diagnosis.

### C. REST API

A FastAPI application is provided for image classification through HTTP requests.

The API accepts an uploaded image and returns:

- Predicted class (IDC or Non-IDC).
- IDC probability.
- Classification threshold.

#### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Checks whether the API is running. |
| POST | `/predict` | Accepts an image and returns its classification prediction. |

#### Example API Response

```json
{
  "prediction": "IDC",
  "probability": 0.87,
  "threshold": 0.5
}
```

The values above are illustrative examples.

Interactive API documentation is available through Swagger UI at:

`http://127.0.0.1:8000/docs`

## 6. Deployment Dataset

A selected subset of patient images was prepared for demonstrating the deployment application and Patient Map functionality.

The deployment dataset contains:

- 30 selected patients.
- 33,734 image patches.
- Patient IDs.
- Image paths.
- Image labels.
- Histopathology image patches.

The selected patient images are provided separately from the original Kaggle dataset.

### Deployment Dataset Download

[Download Patient Images and CSV](https://drive.google.com/file/d/1PSEVI59d03laKlPsIx0asphRa6J7XoIQ/view?usp=sharing)

After downloading the ZIP file, extract its contents into the project directory.

Make sure the extracted files include:

- `patients.csv`
- `images/` directory containing individual patient folders.

**Important:** The Google Drive file must be accessible using the "Anyone with the link – Viewer" permission.

## 7. Technologies Used

- Python 3.12
- TensorFlow
- Keras
- NumPy
- Pandas
- Pillow (PIL)
- Matplotlib
- Streamlit
- FastAPI
- Uvicorn

## 8. Project Structure

### GitHub Repository Structure

The GitHub repository contains the application code, trained model, and configuration files.

```text
IDC_Deployment/
│
├── app.py
├── api.py
├── test_patient.py
│
├── IDC_final_model.keras
│
├── requirements.txt
├── README.md
└── .gitignore
```

The deployment images and CSV file are downloaded separately from Google Drive.

### Structure After Downloading the Deployment Dataset

After downloading and extracting the ZIP file into the project directory, the structure should look like this:

```text
IDC_Deployment/
│
├── app.py
├── api.py
├── test_patient.py
├── IDC_final_model.keras
├── requirements.txt
├── README.md
├── .gitignore
│
├── patients.csv
│
└── images/
    ├── 16568/
    ├── 9381/
    ├── 15513/
    └── ...
```

The `images/` directory contains patient-specific folders, each identified by a unique patient ID.

## 9. Installation and Setup

### Requirements

- Python 3.12
- pip

Using a virtual environment is recommended to avoid dependency conflicts with other Python projects.

### Step 1: Clone the Repository

Replace the placeholder with your actual GitHub repository URL:

```bash
git clone YOUR_GITHUB_REPOSITORY_LINK
```

### Step 2: Navigate to the Project Directory

```bash
cd IDC_Deployment
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

For Windows Command Prompt:

```cmd
venv\Scripts\activate.bat
```

### Step 5: Install Dependencies

The `requirements.txt` file contains the Python libraries and their required versions for running the project.

Install them using:

```bash
python -m pip install -r requirements.txt
```

### Step 6: Download and Extract the Deployment Dataset

Download the deployment dataset using the Google Drive link provided in Section 6.

Extract the ZIP file into the project directory.

Make sure the following paths exist:

```text
IDC_Deployment/
├── patients.csv
└── images/
```

## 10. Running the Application

### A. Streamlit Web Application

Run the following command:

```bash
streamlit run app.py
```

Open the application in your browser:

`http://localhost:8501`

### B. FastAPI Application

Run:

```bash
python -m uvicorn api:app --reload
```

Open the API documentation:

`http://127.0.0.1:8000/docs`

Use the `/predict` endpoint to upload and classify an image.

## 11. Disclaimer

This project is developed for academic and research purposes only.

The model's predictions should not be considered a medical diagnosis or a substitute for professional medical evaluation.