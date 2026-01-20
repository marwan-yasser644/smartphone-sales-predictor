# 📱 Smartphone Sales / Quantity Predictor

This project predicts the **expected sales quantity** of a smartphone based on its specifications and market information. It uses a **Keras neural network model** along with a preprocessing pipeline for numeric and categorical features.

## Project Structure

smartphone-sales-predictor/
│
├─ app.py # Streamlit app for interactive prediction
├─ train_model.py # Script to train the Keras model
├─ salary_predictor.keras # Trained Keras model (generated after training)
├─ salary_preprocessor.joblib # Preprocessor (StandardScaler + OneHotEncoder)
├─ requirements.txt # Required Python libraries
└─ README.md # Project documentation


## 1️⃣ train_model.py – Training the Model

This script is used to train the neural network model:

1. Loads the dataset `smartphone_sales_dataset.csv`.
2. Splits features into:
   - **Categorical**: `Brand`, `OS`
   - **Numerical**: `RAM_GB`, `Storage_GB`, `Screen_Size`, `Price_USD`, `Battery_mAh`, `Rating`
3. Preprocesses features using:
   - `StandardScaler` for numerical columns
   - `OneHotEncoder` for categorical columns
4. Transforms the target `Quantity_Sold` using `log1p` for stability.
5. Builds a **Keras Sequential model**:
   - Input layer matching processed features
   - Two hidden layers (128 → 64 neurons, ReLU activation)
   - Output layer predicts log-scaled quantity
6. Compiles with **Adam optimizer** and **MSE loss**
7. Trains for 100 epochs, batch size 32
8. Saves:
   - `salary_predictor.keras` → trained model
   - `salary_preprocessor.joblib` → preprocessing pipeline

## 2️⃣ app.py – Streamlit Interactive App

This file creates a **web interface** for predicting smartphone sales:

1. Loads the trained model and preprocessor.
2. Collects user input:
   - Brand, OS, RAM, Storage
   - Screen size, Price, Battery, Customer Rating
   - Current/expected Quantity Sold
3. Preprocesses input data.
4. Predicts the **expected Quantity Sold**.
5. Displays prediction interactively.

**Run the app:**

```bash
streamlit run app.py




3️⃣ Notes

Make sure salary_predictor.keras and salary_preprocessor.joblib are in the same folder as app.py.

Predictions are in the same unit as the training target (units sold).

Input columns must match the training dataset exactly.



