# Customer Churn Prediction using ANN

An end-to-end Deep Learning project that predicts whether a bank customer is likely to leave (churn) using an **Artificial Neural Network (ANN)**.

## Project Overview

Customer churn is a major challenge for banks and subscription-based businesses. Retaining an existing customer is significantly more cost-effective than acquiring a new one. This project builds, trains, and evaluates a binary classification neural network to identify at-risk customers based on their demographic and financial profiles.

## Features & Workflow

1. **Data Preprocessing**
   - Handling missing values and dropping irrelevant columns (e.g., RowNumber, CustomerId, Surname)
   - Encoding categorical features (Label Encoding / One-Hot Encoding for Geography and Gender)
   - Feature scaling using `StandardScaler`
   - Train-test split
2. **Model Architecture (ANN)**
   - Sequential model built with TensorFlow / Keras
   - Input layer matching preprocessed feature dimensions
   - Hidden dense layers with ReLU activation
   - Output layer with Sigmoid activation for binary classification
3. **Training & Evaluation**
   - Loss function: `binary_crossentropy`
   - Optimizer: `Adam`
   - Evaluation metrics: Accuracy, Confusion Matrix, Classification Report, and ROC-AUC
4. **Deployment *(optional — remove if not applicable)***
   - Saved model (`.h5` / `.keras`) and preprocessing artifacts (`.pkl`)
   - Interactive web app built with Streamlit

## Tech Stack

- **Language:** Python
- **Deep Learning:** TensorFlow / Keras
- **Data Processing:** Pandas, NumPy, Scikit-learn
- **Visualization:** Matplotlib, Seaborn
- **Web App *(optional)*:** Streamlit

## Project Structure

```text
ANN_Customer_Churn_Prediction/
├── data/
│   └── Churn_Modelling.csv       # Dataset
├── notebooks/
│   └── experiments.ipynb         # EDA, preprocessing & model training
├── app.py                        # Streamlit app (if applicable)
├── model.h5                      # Trained ANN model
├── requirements.txt              # Project dependencies

git clone [https://github.com/Ajmal-khan123/ANN_Customer_Churn_Prediction.git](https://github.com/Ajmal-khan123/ANN_Customer_Churn_Prediction.git)
cd ANN_Customer_Churn_Prediction
└── README.md

pip install -r requirements.txt
