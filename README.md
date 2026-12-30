
# Titanic Survival Prediction and Exploratory Data Analytics

## Project Overview
This project predicts the survival of Titanic passengers using Machine Learning and performs Exploratory Data Analysis (EDA) on the Titanic dataset.

## Objectives
- Analyze the Titanic dataset.
- Identify and handle missing values.
- Perform data preprocessing.
- Visualize passenger information using graphs.
- Train a Random Forest classification model.
- Evaluate model performance.
- Predict passenger survival through an interactive Streamlit application.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit

## Machine Learning Model
Random Forest Classifier was used with feature selection.

### Model Performance
- Accuracy: 82.12%
- Precision: 78.46%
- Recall: 73.91%
- F1 Score: 76.12%

## Project Structure
- app.py – Data analysis and visualization
- model.py – Machine Learning model training
- streamlit_app.py – Interactive web application
- data/train.csv – Titanic dataset
- screenshots/ – Project screenshots
- titanic_model.pkl – Trained model
- requirements.txt – Required libraries

## How to Run the Project

Install dependencies:

pip install -r requirements.txt

Run the Streamlit application:

streamlit run streamlit_app.py

## Dataset
Titanic passenger dataset containing passenger details and survival information.

## Conclusion
The project demonstrates data preprocessing, exploratory data analysis, feature selection, machine learning classification, model evaluation, and interactive prediction using Streamlit.
