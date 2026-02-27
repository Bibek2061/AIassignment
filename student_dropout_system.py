
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve, classification_report
)
from sklearn.linear_model import LogisticRegression

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

import matplotlib.pyplot as plt


# =========================
# 1) LOAD DATASET
# =========================
# Put your dataset path here:
DATASET_PATH = "dataset.csv"   # change this to your file name/path

df = pd.read_csv(DATASET_PATH)

print("\n Dataset Loaded Successfully!")
print("Shape:", df.shape)
print(df.head())


# =========================
# 2) TARGET COLUMN SETUP
# =========================
# Kaggle dataset has "Target" column with values: Dropout, Enrolled, Graduate
# We'll convert to binary:
# Dropout -> 1, others -> 0
if "Target" in df.columns:
    df["Dropout"] = (df["Target"].astype(str).str.lower() == "dropout").astype(int)
    df.drop(columns=["Target"], inplace=True)
    target_col = "Dropout"
else:
    # If your dataset already has Dropout column (0/1)
    target_col = "Dropout"

X = df.drop(columns=[target_col])
y = df[target_col]


# =========================
# 3) IDENTIFY NUMERIC & CATEGORICAL FEATURES
# =========================
numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

print("\nNumeric Features:", len(numeric_features))
print("Categorical Features:", len(categorical_features))


# =========================
# 4) TRAIN/VAL/TEST SPLIT
# =========================
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
)

print("\n✅ Split Completed:")
print("Train:", X_train.shape, " Val:", X_val.shape, " Test:", X_test.shape)


# =========================
# 5) PREPROCESSOR
# =========================
preprocessor = ColumnTransformer(
    transformers=[
        ("num", MinMaxScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)


# =========================
# 6) BASELINE MODEL (NO SMOTE)
# =========================
baseline_model = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("clf", LogisticRegression(max_iter=2000))
])

baseline_model.fit(X_train, y_train)
y_pred_base = baseline_model.predict(X_test)
y_prob_base = baseline_model.predict_proba(X_test)[:, 1]

print("\n==============================")
print(" Logistic Regression (No SMOTE)")
print("==============================")
print("Accuracy :", accuracy_score(y_test, y_pred_base))
print("Precision:", precision_score(y_test, y_pred_base))
print("Recall   :", recall_score(y_test, y_pred_base))
print("F1-Score :", f1_score(y_test, y_pred_base))
print("ROC-AUC  :", roc_auc_score(y_test, y_prob_base))
print("\nClassification Report:\n", classification_report(y_test, y_pred_base))


# =========================
# 7) MODEL WITH SMOTE
# =========================
smote_model = ImbPipeline(steps=[
    ("preprocess", preprocessor),
    ("smote", SMOTE(random_state=42)),
    ("clf", LogisticRegression(max_iter=2000))
])

smote_model.fit(X_train, y_train)
y_pred_smote = smote_model.predict(X_test)
y_prob_smote = smote_model.predict_proba(X_test)[:, 1]

print("\n==============================")
print(" Logistic Regression + SMOTE")
print("==============================")
print("Accuracy :", accuracy_score(y_test, y_pred_smote))
print("Precision:", precision_score(y_test, y_pred_smote))
print("Recall   :", recall_score(y_test, y_pred_smote))
print("F1-Score :", f1_score(y_test, y_pred_smote))
print("ROC-AUC  :", roc_auc_score(y_test, y_prob_smote))
print("\nClassification Report:\n", classification_report(y_test, y_pred_smote))


# =========================
# 8) CONFUSION MATRIX PLOT
# =========================
cm = confusion_matrix(y_test, y_pred_smote)
plt.figure(figsize=(5, 4))
plt.imshow(cm)
plt.title("Confusion Matrix (LogReg + SMOTE)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks([0, 1], ["Continue", "Dropout"])
plt.yticks([0, 1], ["Continue", "Dropout"])

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.show()


# =========================
# 9) ROC CURVE
# =========================
fpr, tpr, _ = roc_curve(y_test, y_prob_smote)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label="LogReg + SMOTE (AUC = {:.3f})".format(roc_auc_score(y_test, y_prob_smote)))
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()


# =========================
# 10) OPTIONAL: HYPERPARAMETER TUNING (GRID SEARCH)
# =========================
# Uncomment if you want tuning
print("\n" + "="*60)
print(" HYPERPARAMETER TUNING RESULTS (GridSearchCV)")
print("="*60)

# Parameter grid (according to your pipeline structure)
param_grid = {
    "clf__C": [0.01, 0.1, 1, 10],
    "clf__penalty": ["l2"],
    "clf__solver": ["lbfgs"]
}

grid = GridSearchCV(
    smote_model,            # SMOTE pipeline
    param_grid=param_grid,
    scoring="f1",           # Focus on Dropout class
    cv=5,
    n_jobs=-1
)

grid.fit(X_train, y_train)

# Extract results
results_df = pd.DataFrame(grid.cv_results_)

tuning_results = results_df[[
    "param_clf__C",
    "mean_test_score",
    "std_test_score"
]].rename(columns={
    "param_clf__C": "C Value",
    "mean_test_score": "Mean F1-Score (5-Fold CV)",
    "std_test_score": "Std Dev F1-Score"
}).sort_values(by="Mean F1-Score (5-Fold CV)", ascending=False)

print(tuning_results.to_string(index=False))

print("\n--- Best Hyperparameters found by GridSearchCV ---")
print(grid.best_params_)
print(f"Best F1-score during tuning: {grid.best_score_:.4f}")
print("="*60)


# =========================
# 11) SAVE FINAL MODEL
# =========================
import joblib
joblib.dump(smote_model, "student_dropout_model.pkl")
print("\n Model saved as: student_dropout_model.pkl")










