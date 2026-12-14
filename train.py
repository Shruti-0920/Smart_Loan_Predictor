
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # save figures without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "loan_approval_dataset.csv"
RANDOM_STATE = 42

CATEGORICAL_COLS = ["education", "self_employed"]
NUMERIC_COLS = [
    "no_of_dependents",
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
]
TARGET = "loan_status"


def load_and_clean(path: Path) -> pd.DataFrame:
    """Load the CSV and apply row-wise cleaning (no statistics learned from data)."""
    if not path.exists():
        sys.exit(f"ERROR: dataset not found at {path}")

    df = pd.read_csv(path)

    # The CSV headers and string values contain leading spaces
    df.columns = df.columns.str.strip()

    # loan_id is only an identifier - never a model feature
    df = df.drop(columns=["loan_id"])

    for col in CATEGORICAL_COLS + [TARGET]:
        df[col] = df[col].astype(str).str.strip()

    # A few residential asset values are negative (data-entry errors) -> clamp to 0
    df["residential_assets_value"] = df["residential_assets_value"].clip(lower=0)

    missing = [c for c in NUMERIC_COLS + CATEGORICAL_COLS + [TARGET] if c not in df.columns]
    if missing:
        sys.exit(f"ERROR: dataset is missing expected columns: {missing}")
    if df.isna().any().any():
        sys.exit("ERROR: dataset contains missing values; please clean them first.")

    return df


def encode(df: pd.DataFrame, encoders: dict) -> pd.DataFrame:
    """Apply already-fitted encoders (never re-fits)."""
    out = df.copy()
    out["education"] = encoders["education"].transform(out["education"])
    out["self_employed"] = encoders["self_employed"].transform(out["self_employed"])
    out[TARGET] = encoders["target"].transform(out[TARGET])
    return out


def main() -> None:
    print("Starting program...")

    # ---------------- LOAD + CLEAN ----------------
    df = load_and_clean(DATA_FILE)
    print(f"Dataset loaded successfully! Shape after cleaning: {df.shape}")

    # ---------------- SPLIT FIRST (before fitting any encoder) ----------------
    # Same order as the dataset columns (loan_id and loan_status removed)
    feature_cols = [c for c in df.columns if c != TARGET]
    X_raw = df[feature_cols]
    y_raw = df[TARGET]

    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
        X_raw,
        y_raw,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_raw,
    )

    # ---------------- FIT ENCODERS ON TRAINING DATA ONLY ----------------
    le_education = LabelEncoder().fit(X_train_raw["education"])
    le_self_employed = LabelEncoder().fit(X_train_raw["self_employed"])
    le_target = LabelEncoder().fit(y_train_raw)
    encoders = {
        "education": le_education,
        "self_employed": le_self_employed,
        "target": le_target,
    }

    target_mapping = {cls: int(code) for cls, code in zip(le_target.classes_, le_target.transform(le_target.classes_))}
    print("\nTARGET CLASS MAPPING:", target_mapping)
    if target_mapping != {"Approved": 0, "Rejected": 1}:
        sys.exit(f"ERROR: unexpected target mapping {target_mapping}; expected Approved=0, Rejected=1")
    print("Education mapping:", dict(zip(le_education.classes_, le_education.transform(le_education.classes_))))
    print("Self-employed mapping:", dict(zip(le_self_employed.classes_, le_self_employed.transform(le_self_employed.classes_))))

    train_df = encode(pd.concat([X_train_raw, y_train_raw], axis=1), encoders)
    test_df = encode(pd.concat([X_test_raw, y_test_raw], axis=1), encoders)

    X_train, y_train = train_df[feature_cols], train_df[TARGET]
    X_test, y_test = test_df[feature_cols], test_df[TARGET]
    print("Preprocessing done!")
    print(f"Train rows: {len(X_train)} | Test rows: {len(X_test)}")

    # ---------------- MODEL (unchanged Random Forest settings) ----------------
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    print("Model training completed!")

    # ---------------- SAVE ARTIFACTS ----------------
    full_encoded = encode(df, encoders)[feature_cols + [TARGET]]  # reference data for DiCE

    # min / max observed in the cleaned dataset, plus the granularity of the values
    # ("step" = greatest common divisor of all observed values, e.g. 100000 for rupee columns)
    feature_ranges = {
        col: {
            "min": int(full_encoded[col].min()),
            "max": int(full_encoded[col].max()),
            "step": int(np.gcd.reduce(full_encoded[col].astype("int64").to_numpy())),
        }
        for col in NUMERIC_COLS
    }

    joblib.dump(model, BASE_DIR / "model.pkl")
    joblib.dump(encoders, BASE_DIR / "encoders.pkl")
    joblib.dump(feature_cols, BASE_DIR / "columns.pkl")
    joblib.dump(full_encoded, BASE_DIR / "dice_data.pkl")
    with open(BASE_DIR / "feature_ranges.json", "w", encoding="utf-8") as f:
        json.dump(feature_ranges, f, indent=2)
    print("Model, encoders, column order, DiCE data and feature ranges saved successfully!")

    print("\nFEATURE RANGES (cleaned dataset):")
    for col, r in feature_ranges.items():
        print(f"  {col:26s} min={r['min']:>12,}  max={r['max']:>12,}  step={r['step']:>8,}")

    # ---------------- EVALUATION (held-out test set) ----------------
    y_pred = model.predict(X_test)
    target_names = [str(c) for c in le_target.classes_]  # ['Approved', 'Rejected']

    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, labels=[0, 1], zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    report_text = classification_report(y_test, y_pred, target_names=target_names, digits=4, zero_division=0)

    print(f"\nAccuracy: {accuracy:.4f}")
    for i, name in enumerate(target_names):
        print(f"{name:9s} precision={precision[i]:.4f} recall={recall[i]:.4f} f1={f1[i]:.4f} support={int(support[i])}")
    print("\nCLASSIFICATION REPORT:\n" + report_text)
    print("CONFUSION MATRIX (rows = actual, cols = predicted):")
    print(pd.DataFrame(cm, index=[f"actual_{n}" for n in target_names], columns=[f"pred_{n}" for n in target_names]))

    metrics = {
        "accuracy": float(accuracy),
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(target_names)
        },
        "confusion_matrix": cm.tolist(),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }
    with open(BASE_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(BASE_DIR / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)

    # ---------------- CONFUSION MATRIX IMAGE ----------------
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=target_names, yticklabels=target_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(BASE_DIR / "confusion_matrix.png")
    plt.close()

    print("Confusion matrix saved as image!")
    print("Training completed successfully")


if __name__ == "__main__":
    main()