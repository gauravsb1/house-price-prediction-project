# House Price Prediction System

## Project Overview

This project predicts California housing prices using Machine Learning.

The complete workflow includes:

* Data Loading
* Stratified Train-Test Split
* Data Cleaning Pipeline
* Missing Value Imputation
* Feature Scaling
* One-Hot Encoding
* Random Forest Regression
* Model Persistence using Joblib
* Inference on New Data

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* Joblib

---

## Project Workflow

Raw Housing Data

↓

Data Preprocessing Pipeline

↓

Random Forest Model Training

↓

Save Model and Pipeline

↓

Load Model

↓

Predict New House Prices

---

## Features

### Numerical Processing

* Missing value handling using SimpleImputer
* Feature scaling using StandardScaler

### Categorical Processing

* OneHotEncoder for categorical features

### Model

* RandomForestRegressor

### Deployment Ready

* Model saved using Joblib
* Pipeline saved using Joblib
* Separate inference workflow

---

## Files

main.py → Training and Inference

housing.csv → Dataset

model.pkl → Saved Model

pipeline.pkl → Saved Pipeline

input.csv → Input Data

output.csv → Predictions

---

## How To Run

Train Model:

python main.py

Run Inference:

python main.py

Predictions are saved in:

output.csv

---


