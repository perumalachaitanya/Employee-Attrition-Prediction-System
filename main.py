# ================================
# STEP 1: IMPORT LIBRARIES
# ================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ================================
# STEP 2: LOAD REAL DATASET
# ================================
data = pd.read_csv("data/WA_Fn-UseC_-HR-Employee-Attrition.csv")

print("\nDataset Loaded Successfully!")
print(data.head())

# ================================
# STEP 3: DATA CLEANING
# ================================
# Drop unnecessary columns
data.drop(['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours'], axis=1, inplace=True)

# ================================
# STEP 4: ENCODE CATEGORICAL DATA
# ================================
label_encoders = {}

for col in data.select_dtypes(include='object').columns:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    label_encoders[col] = le

# ================================
# STEP 5: CREATE OUTPUT FOLDERS
# ================================
os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)

# ================================
# STEP 6: EDA
# ================================
sns.countplot(x='Attrition', data=data)
plt.title("Attrition Distribution")
plt.savefig("outputs/attrition_distribution.png")
plt.close()

plt.figure(figsize=(10,6))
sns.heatmap(data.corr(), cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.savefig("outputs/correlation_heatmap_real.png")
plt.close()

# ================================
# STEP 7: FEATURE & TARGET
# ================================
X = data.drop('Attrition', axis=1)
y = data['Attrition']

# ================================
# STEP 8: TRAIN TEST SPLIT
# ================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ================================
# STEP 9: MODEL TRAINING
# ================================
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# ================================
# STEP 10: EVALUATION
# ================================
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)

# ================================
# STEP 11: CONFUSION MATRIX PLOT
# ================================
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['No Attrition','Attrition'],
            yticklabels=['No Attrition','Attrition'])
plt.title("Confusion Matrix")
plt.savefig("outputs/confusion_matrix_real.png")
plt.close()

# ================================
# STEP 12: FEATURE IMPORTANCE
# ================================
feature_importance = pd.Series(model.feature_importances_, index=X.columns)
feature_importance = feature_importance.sort_values(ascending=False)

print("\nTop Features:\n", feature_importance.head(10))

plt.figure(figsize=(8,6))
sns.barplot(x=feature_importance.head(10), y=feature_importance.head(10).index)
plt.title("Top 10 Important Features")
plt.savefig("outputs/feature_importance_real.png")
plt.close()

# ================================
# STEP 13: SAVE MODEL
# ================================
joblib.dump(model, "models/attrition_model.pkl")

print("\n✅ Real Dataset Model Built Successfully!")