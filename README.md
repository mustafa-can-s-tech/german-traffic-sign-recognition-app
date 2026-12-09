# 🚦 Traffic Sign Recognition

[![License: CC BY-NC-ND 4.0](https://img.shields.io/badge/License-CC%20BY--NC--ND%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-nd/4.0/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.18%2B-FF6F00.svg)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-3.6%2B-D00000.svg)](https://keras.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B.svg)](https://streamlit.io/)

A deep learning-based web application that classifies **43 German traffic signs** using a Convolutional Neural Network (CNN) trained on the **GTSRB (German Traffic Sign Recognition Benchmark)** dataset. Built with **TensorFlow/Keras** and **Streamlit**, the application features a dark glassmorphic interface supporting both **image uploads** and **real-time camera capture** with camera-switching controls.

---

## 🎯 Key Features

- **43 Traffic Sign Classes:** Classifies speed limits (`20 km/h` to `120 km/h`), prohibitory signs, mandatory directions, and danger warnings.
- **Interactive Dual Input Modes:**
  - 🖼️ **Upload Image:** Drag-and-drop or upload clear traffic sign photos in `JPG`, `JPEG`, `PNG`, or `PPM` formats (up to 200 MB) with automatic EXIF orientation correction.
  - 📷 **Live Camera:** Activate a smartphone or desktop camera with built-in front/rear camera switching (`stCameraInputSwitchButton`) for real-time traffic sign capture.
- **Top-3 Probability Breakdown:** Displays the predicted traffic sign class, primary confidence percentage, and color-coded probability bars for the top 3 predictions.
- **Region of Interest (ROI) Training Pipeline:** Model trained on cropped (`Roi.X1`, `Roi.Y1`, `Roi.X2`, `Roi.Y2`) and normalized `32x32` RGB sign regions to suppress background clutter and boost real-world accuracy.

---

## 🛠️ Tech Stack

- **Deep Learning:** TensorFlow (`>=2.18.0`), Keras (`>=3.6.0`)
- **Computer Vision & Image Processing:** OpenCV (`opencv-python-headless>=4.10.0`), Pillow (`>=10.4.0`), NumPy (`>=1.26.0`)
- **Data Analysis & Visualization (Notebook):** Pandas, Matplotlib, Seaborn, `summarytools` (`dfSummary`), `ydata-profiling` (`ProfileReport`)
- **Web Interface & Deployment:** Streamlit (`>=1.40.0`), Streamlit Community Cloud

---

## 📂 Repository Structure

```text
german-traffic-sign-recognition-app/
├── app.py                      # Streamlit web application (Upload Image & Live Camera)
├── Capstone.ipynb              # Jupyter Notebook with EDA, ROI preprocessing, CNN training, and evaluation
├── traffic_sign_model.keras    # Trained CNN model (Keras 3 format, used by app.py)
├── traffic_sign_model.h5       # Trained CNN model (HDF5 backup format)
├── requirements.txt            # Python dependencies for Streamlit Cloud deployment
├── LICENSE                     # Creative Commons CC BY-NC-ND 4.0 License
└── README.md                   # Project documentation
```

---

## 🧠 Model Architecture & Training Pipeline

1. **Exploratory Data Analysis (`Capstone.ipynb`):** Automated dataset profiling and summary statistics using `dfSummary` and `ProfileReport` across `Train.csv`, `Test.csv`, and `Meta.csv`.
2. **Preprocessing:** Bounding boxes (`Roi.X1`, `Roi.Y1`, `Roi.X2`, `Roi.Y2`) are cropped from each training and test image, converted to RGB, resized to `32x32`, and normalized to `[0, 1]`.
3. **Sequential CNN Architecture (`32x32x3` input):**
   - **Conv Block 1:** `Conv2D(32, 3x3, relu, same)` → `BatchNormalization` → `Conv2D(32, 3x3, relu, same)` → `BatchNormalization` → `MaxPooling2D(2x2)` → `Dropout(0.25)`
   - **Conv Block 2:** `Conv2D(64, 3x3, relu, same)` → `BatchNormalization` → `Conv2D(64, 3x3, relu, same)` → `BatchNormalization` → `MaxPooling2D(2x2)` → `Dropout(0.25)`
   - **Conv Block 3:** `Conv2D(128, 3x3, relu, same)` → `BatchNormalization` → `MaxPooling2D(2x2)` → `Dropout(0.25)`
   - **Classifier Head:** `Flatten` → `Dense(256, relu)` → `BatchNormalization` → `Dropout(0.5)` → `Dense(43, softmax)`
4. **Compilation & Optimization:** Compiled with `Adam` optimizer and `sparse_categorical_crossentropy` loss (`accuracy` metric), utilizing `EarlyStopping` and `ReduceLROnPlateau` callbacks.

---

## 📊 Dataset

- **Dataset:** [GTSRB - German Traffic Sign Recognition Benchmark (Kaggle)](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign)
- **Training Set:** 39,209 images across 43 traffic sign classes
- **Test Set:** 12,630 images

---

## 🚀 Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/mustafa-can-s-tech/german-traffic-sign-recognition-app.git
   cd german-traffic-sign-recognition-app
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit application:**
   ```bash
   streamlit run app.py
   ```

---

## 👤 Author

**Mustafa Can Seyhan**

- GitHub: ([Mustafa Can Seyhan](https://github.com/mustafa-can-s-tech))
- Kaggle: ([Mustafa Can Seyhan](https://www.kaggle.com/mustafacanseyhan))
- Hugging Face: ([Mustafa Can Seyhan](https://huggingface.co/mustafa-can-s-tech))
- Medium: ([Mustafa Can Seyhan](https://medium.com/@seyhanmustafacan16))
- LinkedIn: ([Mustafa Can Seyhan](https://www.linkedin.com/in/mustafa-can-s-tech))

---

## 📄 License

[![License: CC BY-NC-ND 4.0](https://img.shields.io/badge/License-CC%20BY--NC--ND%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-nd/4.0/)

Copyright © 2026 Mustafa Can Seyhan. All rights reserved.

This project is licensed under the **Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0)** License:
- **Attribution:** You must give appropriate credit, provide a link to the license, and indicate if changes were made.
- **NonCommercial:** You may not use the material for commercial purposes.
- **NoDerivatives:** If you remix, transform, or build upon the material, you may not distribute the modified material.

See the [LICENSE](LICENSE) file or [Creative Commons Legal Code](https://creativecommons.org/licenses/by-nc-nd/4.0/legalcode) for full details.
