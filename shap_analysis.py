import shap
import pandas as pd
import joblib

# Load data & model
data = pd.read_csv("data/WA_Fn-UseC_-HR-Employee-Attrition.csv")
model = joblib.load("models/attrition_model.pkl")

# Preprocess same as training
data.drop(['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours'], axis=1, inplace=True)

# Encode categorical
from sklearn.preprocessing import LabelEncoder
for col in data.select_dtypes(include='object').columns:
    data[col] = LabelEncoder().fit_transform(data[col])

X = data.drop("Attrition", axis=1)

# SHAP
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

# Summary plot
shap.summary_plot(shap_values, X)