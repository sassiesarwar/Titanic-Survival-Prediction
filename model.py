
import pandas as pd

# Load Dataset
df = pd.read_csv("data/train.csv")

# Remove duplicate rows
df = df.drop_duplicates()

# Handle Missing Values
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Drop Cabin column
df = df.drop(columns=["Cabin"])

# Select Features
X = df[["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]]

# Select Target
y = df["Survived"]

# Encode Categorical Features
X = pd.get_dummies(X, columns=["Sex", "Embarked"], drop_first=True)

print("Features prepared successfully!")

print("\nFeature Columns:")
print(X.columns.tolist())

print("\nFeature Dataset Shape:")
print(X.shape)

print("\nTarget Dataset Shape:")
print(y.shape)

print("\nFirst 5 Rows:")
print(X.head())


# Train-Test Split

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTraining and Testing Data Created!")

print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)

print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)


# Feature Selection using Random Forest

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel

# Create Feature Selection Model
selector_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Select Important Features
selector = SelectFromModel(selector_model, threshold="median")

selector.fit(X_train, y_train)

# Transform Training and Testing Data
X_train_selected = selector.transform(X_train)
X_test_selected = selector.transform(X_test)

# Display Selected Features
selected_features = X_train.columns[selector.get_support()]

print("\nSelected Features:")
print(selected_features.tolist())

print("\nSelected Training Data Shape:")
print(X_train_selected.shape)

print("\nSelected Testing Data Shape:")
print(X_test_selected.shape)


# Random Forest Classifier Training

# Create Random Forest Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train the Model
model.fit(X_train_selected, y_train)

print("\nRandom Forest Model Trained Successfully!")

print("Number of Trees:", model.n_estimators)
print("Training Completed!")


# Model Evaluation

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt

# Make Predictions
y_pred = model.predict(X_test_selected)

# Calculate Evaluation Metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\nModel Evaluation Results")

print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Display Confusion Matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Not Survived", "Survived"]
)

display.plot(cmap="Blues")
plt.title("Random Forest Confusion Matrix")
plt.tight_layout()
plt.savefig("screenshots/09_confusion_matrix.png")
plt.show()


# Save Trained Model

import joblib

joblib.dump(
    {
        "model": model,
        "selected_features": selected_features.tolist()
    },
    "titanic_model.pkl"
)

print("\nTrained Model Saved Successfully!")
