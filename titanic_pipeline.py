#!/usr/bin/env python
# coding: utf-8

# In[13]:


#!/usr/bin/env python3
"""
titanic_logreg.py
Clean, runnable script version of the Titanic Logistic Regression baseline.

Usage:
    python titanic_logreg.py

Expect the dataset folder structure:
    titanic/train.csv
    titanic/test.csv

Outputs:
    - submission.csv
    - titanic_logreg_pipeline.joblib
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay

# ---------------------------
# Helper functions


def extract_title(df, name_col="Name"):
    """Extract title from Name column (e.g. 'Mr', 'Mrs', 'Miss', 'Rare')"""
    titles = df[name_col].astype(str).str.extract(
        r' ([A-Za-z]+)\.', expand=False).fillna("")
    titles = titles.replace({
        "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs",
        "Lady": "Rare", "Countess": "Rare", "Capt": "Rare", "Col": "Rare", "Don": "Rare",
        "Dr": "Rare", "Major": "Rare", "Rev": "Rare", "Sir": "Rare", "Jonkheer": "Rare", "Dona": "Rare"
    })
    allowed = ["Mr", "Mrs", "Miss", "Master"]
    titles = titles.where(titles.isin(allowed), other="Rare")
    return titles


def prepare_base_features(df):
    """Create FamilySize, IsAlone, Title and normalize column names."""
    df = df.copy()
    df.columns = df.columns.str.strip()
    df["SibSp"] = df.get("SibSp", 0).fillna(0).astype(int)
    df["Parch"] = df.get("Parch", 0).fillna(0).astype(int)
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    if "Name" in df.columns:
        df["Title"] = extract_title(df, name_col="Name")
    else:
        df["Title"] = "Rare"
    return df


def get_feature_names_from_column_transformer(column_transformer):
    """Return feature names after ColumnTransformer (approximate)."""
    feature_names = []
    for name, transformer, cols in column_transformer.transformers_:
        if name == "remainder":
            continue
        # If transformer is a Pipeline and contains a OneHotEncoder
        if hasattr(transformer, "named_steps") and "onehot" in transformer.named_steps:
            ohe = transformer.named_steps["onehot"]
            try:
                cat_names = ohe.get_feature_names_out(cols)
            except Exception:
                cat_names = ohe.get_feature_names(cols)
            feature_names.extend(list(cat_names))
        else:
            feature_names.extend(list(cols))
    return feature_names

# ---------------------------


def main():
    # Paths - update if needed
    train_path = os.path.join("titanic", "train.csv")
    test_path = os.path.join("titanic", "test.csv")

    if not os.path.exists(train_path):
        print(
            f"ERROR: training file not found at {train_path}", file=sys.stderr)
        sys.exit(1)
    if not os.path.exists(test_path):
        print(f"ERROR: test file not found at {test_path}", file=sys.stderr)
        sys.exit(1)

    # Load data
    df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # Basic feature creation and normalization
    df = prepare_base_features(df)
    test_df = prepare_base_features(test_df)

    # Drop Cabin (baseline)
    for frame in (df, test_df):
        if "Cabin" in frame.columns:
            frame.drop(columns=["Cabin"], inplace=True)

    # Define feature lists
    numeric_features = ["Pclass", "Age", "Fare", "FamilySize", "IsAlone"]
    categorical_features = ["Sex", "Embarked", "Title"]

    # Prepare X and y
    if "Survived" not in df.columns:
        raise ValueError("Training CSV must contain 'Survived' column.")
    X = df[numeric_features + categorical_features].copy()
    y = df["Survived"].copy()

    # Train/test split for local evaluation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Build preprocessing pipelines
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first"))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ], remainder="drop")

    # Full pipeline
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("clf", LogisticRegression(max_iter=1000, random_state=42))
    ])

    # Fit pipeline
    print("Fitting pipeline on training data...")
    pipeline.fit(X_train, y_train)

    # Evaluate on hold-out test set
    print("Evaluating on hold-out test set...")
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy (hold-out): {acc:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=[
                           "Not Survived", "Survived"]).plot()
    plt.title("Confusion Matrix - Logistic Regression (hold-out)")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", bbox_inches="tight")
    plt.close()
    print("Saved confusion_matrix.png")

    # Optional: coefficients / odds ratios
    try:
        feat_names = get_feature_names_from_column_transformer(preprocessor)
        coefs = pipeline.named_steps["clf"].coef_[0]
        odds_ratios = np.exp(coefs)
        coef_table = pd.Series(
            odds_ratios, index=feat_names).sort_values(ascending=False)
        print("\nOdds Ratios (top):\n", coef_table.head(15))
    except Exception as e:
        print("Could not extract coefficient names automatically:", e)

    # Save fitted pipeline
    joblib_path = "titanic_logreg_pipeline.joblib"
    joblib.dump(pipeline, joblib_path)
    print(f"\nSaved pipeline to {joblib_path}")

    # ---------- Robust Kaggle submission block ----------
    print("\n--- Preparing Kaggle test set for submission ---")
    print("test_df shape:", getattr(test_df, "shape", None))
    print("test_df columns:", list(test_df.columns))

    expected_cols = numeric_features + categorical_features
    missing_cols = [c for c in expected_cols if c not in test_df.columns]
    if missing_cols:
        print("Warning: the following expected raw columns are missing in test_df:", missing_cols)

    # Reindex to ensure expected columns exist (missing will be NaN and imputed by pipeline)
    X_kaggle_raw = test_df.reindex(columns=expected_cols).copy()
    print("X_kaggle_raw shape:", X_kaggle_raw.shape)
    print("X_kaggle_raw columns:", list(X_kaggle_raw.columns))

    # Predict (pipeline will impute / encode)
    try:
        print("Predicting on Kaggle test set...")
        y_kaggle_pred = pipeline.predict(X_kaggle_raw)
        print("Prediction done, length:", len(y_kaggle_pred))
    except Exception as e:
        print("ERROR during prediction on test set:", repr(e))
        raise

    # Build submission DataFrame, fallback to index if PassengerId missing
    if "PassengerId" in test_df.columns:
        passenger_ids = test_df["PassengerId"]
    else:
        print("Warning: 'PassengerId' not found in test_df — using index as PassengerId fallback.")
        passenger_ids = test_df.index + 1

    submission = pd.DataFrame({
        "PassengerId": passenger_ids,
        "Survived": y_kaggle_pred.astype(int)
    })

    submission_path = "submission.csv"
    submission.to_csv(submission_path, index=False)
    print(
        f"Saved submission.csv with shape: {submission.shape} at: {os.path.abspath(submission_path)}")
    # ----------------------------------------------------


if __name__ == "__main__":
    main()


# In[ ]:
