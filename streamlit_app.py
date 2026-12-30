
import streamlit as st
import pandas as pd

# Page Configuration
st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="wide"
)

# Load Dataset
df = pd.read_csv("data/train.csv")

# Main Heading
st.title("🚢 Titanic Survival Prediction")
st.subheader("Exploratory Data Analysis and Machine Learning")

st.write(
    "This application analyzes the Titanic dataset "
    "and predicts passenger survival using a Random Forest Classifier."
)

st.divider()

# Dataset Overview
st.header("Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Passengers", len(df))

with col2:
    st.metric("Total Features", len(df.columns))

with col3:
    st.metric("Survival Rate", f"{df['Survived'].mean() * 100:.2f}%")

st.divider()

# Dataset Preview
st.header("Dataset Preview")
st.dataframe(df.head(10), use_container_width=True)

# Dataset Information
st.header("Dataset Information")

col1, col2 = st.columns(2)

with col1:
    st.write("**Dataset Shape:**")
    st.write(df.shape)

with col2:
    st.write("**Missing Values:**")
    st.write(df.isnull().sum())

# Statistical Summary
st.header("Statistical Summary")
st.write(df.describe())


# Exploratory Data Analysis

import matplotlib.pyplot as plt
import seaborn as sns

st.divider()
st.header("Exploratory Data Analysis")

# Age Distribution
st.subheader("1. Age Distribution")

fig1, ax1 = plt.subplots(figsize=(8, 4))
sns.histplot(df["Age"].dropna(), bins=30, kde=True, ax=ax1)
ax1.set_title("Distribution of Passenger Ages")
ax1.set_xlabel("Age")
ax1.set_ylabel("Number of Passengers")

st.pyplot(fig1)
plt.close(fig1)

st.write(
    "Most passengers were young adults, while fewer passengers "
    "were infants or elderly."
)

# Fare Distribution
st.subheader("2. Fare Distribution")

fig2, ax2 = plt.subplots(figsize=(8, 4))
sns.histplot(df["Fare"], bins=30, kde=True, ax=ax2)
ax2.set_title("Distribution of Passenger Fares")
ax2.set_xlabel("Fare")
ax2.set_ylabel("Number of Passengers")

st.pyplot(fig2)
plt.close(fig2)

st.write(
    "Most passengers paid lower ticket fares, while a smaller "
    "number of passengers paid very high fares."
)

# Survival by Gender
st.subheader("3. Survival by Gender")

fig3, ax3 = plt.subplots(figsize=(8, 4))
sns.countplot(data=df, x="Sex", hue="Survived", ax=ax3)
ax3.set_title("Survival Count by Gender")
ax3.set_xlabel("Gender")
ax3.set_ylabel("Number of Passengers")
ax3.legend(title="Survived", labels=["Not Survived", "Survived"])

st.pyplot(fig3)
plt.close(fig3)

st.write(
    "Female passengers had a significantly higher survival rate "
    "than male passengers."
)

# Survival by Passenger Class
st.subheader("4. Survival by Passenger Class")

fig4, ax4 = plt.subplots(figsize=(8, 4))
sns.countplot(data=df, x="Pclass", hue="Survived", ax=ax4)
ax4.set_title("Survival Count by Passenger Class")
ax4.set_xlabel("Passenger Class")
ax4.set_ylabel("Number of Passengers")
ax4.set_xticks([0, 1, 2])
ax4.set_xticklabels(["1st Class", "2nd Class", "3rd Class"])
ax4.legend(title="Survived", labels=["Not Survived", "Survived"])

st.pyplot(fig4)
plt.close(fig4)

st.write(
    "First-class passengers had better survival chances, "
    "while third-class passengers had the lowest survival rate."
)


# Model Evaluation Section

import joblib
from sklearn.metrics import accuracy_score, precision_score
from sklearn.metrics import recall_score, f1_score, confusion_matrix

st.divider()
st.header("Machine Learning Model Evaluation")

# Load Saved Model
saved_data = joblib.load("titanic_model.pkl")
model = saved_data["model"]

# Prepare Test Data
from sklearn.model_selection import train_test_split

processed_df = df.drop_duplicates().copy()
processed_df["Age"] = processed_df["Age"].fillna(processed_df["Age"].median())
processed_df["Embarked"] = processed_df["Embarked"].fillna(processed_df["Embarked"].mode()[0])
processed_df = processed_df.drop(columns=["Cabin"])

X = processed_df[["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]]
y = processed_df["Survived"]

X = pd.get_dummies(X, columns=["Sex", "Embarked"], drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

selected_features = saved_data["selected_features"]
X_test_selected = X_test[selected_features]

y_pred = model.predict(X_test_selected)

# Display Metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", f"{accuracy_score(y_test, y_pred)*100:.2f}%")
col2.metric("Precision", f"{precision_score(y_test, y_pred)*100:.2f}%")
col3.metric("Recall", f"{recall_score(y_test, y_pred)*100:.2f}%")
col4.metric("F1 Score", f"{f1_score(y_test, y_pred)*100:.2f}%")

# Confusion Matrix
st.subheader("Confusion Matrix")

cm = confusion_matrix(y_test, y_pred)
st.write(cm)


# Passenger Survival Prediction

st.divider()
st.header("🚢 Passenger Survival Prediction")
st.write("Enter passenger details to predict survival.")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        pclass = st.selectbox("Passenger Class", [1, 2, 3])
        sex = st.selectbox("Gender", ["Male", "Female"])
        age = st.number_input("Age", min_value=0.0, max_value=100.0, value=25.0)
        sibsp = st.number_input("Siblings/Spouses Aboard", min_value=0, max_value=10, value=0)

    with col2:
        parch = st.number_input("Parents/Children Aboard", min_value=0, max_value=10, value=0)
        fare = st.number_input("Ticket Fare", min_value=0.0, value=30.0)
        embarked = st.selectbox("Port of Embarkation", ["S", "C", "Q"])

    submitted = st.form_submit_button("Predict Survival")

if submitted:

    input_df = pd.DataFrame([{
        "Pclass": pclass,
        "Age": age,
        "SibSp": sibsp,
        "Parch": parch,
        "Fare": fare,
        "Sex_male": sex == "Male",
        "Embarked_Q": embarked == "Q",
        "Embarked_S": embarked == "S"
    }])

    input_selected = input_df[selected_features]

    prediction = model.predict(input_selected)[0]

    if prediction == 1:
        st.success("The passenger is likely to survive! 🎉")
    else:
        st.error("The passenger is unlikely to survive.")
