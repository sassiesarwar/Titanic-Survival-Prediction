
import pandas as pd

df = pd.read_csv("data/train.csv")

print("Dataset loaded successfully!")

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())


# Data Preprocessing

# Remove duplicate rows
df = df.drop_duplicates()

# Fill missing Age values with median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Fill missing Embarked values with mode
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Drop Cabin column because it has too many missing values
df = df.drop(columns=["Cabin"])

print("\nAfter Preprocessing:")
print(df.isnull().sum())

print("\nUpdated Dataset Shape:")
print(df.shape)


# Exploratory Data Analysis (EDA)

import matplotlib.pyplot as plt
import seaborn as sns

# Age Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Age"], bins=30, kde=True)

plt.title("Distribution of Passenger Ages")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")

plt.tight_layout()
plt.savefig("screenshots/05_age_distribution.png")
plt.show()


# Fare Distribution

plt.figure(figsize=(8, 5))
sns.histplot(df["Fare"], bins=30, kde=True)

plt.title("Distribution of Passenger Fares")
plt.xlabel("Fare")
plt.ylabel("Number of Passengers")

plt.tight_layout()
plt.savefig("screenshots/06_fare_distribution.png")
plt.show()


# Survival by Gender

plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Sex", hue="Survived")

plt.title("Survival Count by Gender")
plt.xlabel("Gender")
plt.ylabel("Number of Passengers")

plt.xticks(ticks=[0, 1], labels=["Female", "Male"])
plt.legend(title="Survived", labels=["Not Survived", "Survived"])

plt.tight_layout()
plt.savefig("screenshots/07_survival_by_gender.png")
plt.show()


# Survival by Passenger Class

plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Pclass", hue="Survived")

plt.title("Survival Count by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Number of Passengers")

plt.xticks(ticks=[0, 1, 2], labels=["1st Class", "2nd Class", "3rd Class"])
plt.legend(title="Survived", labels=["Not Survived", "Survived"])

plt.tight_layout()
plt.savefig("screenshots/08_survival_by_class.png")
plt.show()
