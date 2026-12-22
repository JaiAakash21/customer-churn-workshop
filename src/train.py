from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.cluster import KMeans


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "Telco-Customer-Churn.csv"
ARTIFACTS = ROOT / "artifacts"


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError("Dataset missing. Run: python src/download_data.py")
    df = pd.read_csv(DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.drop(columns=["customerID"])
    df["ChurnFlag"] = (df["Churn"] == "Yes").astype(int)
    df = df.drop(columns=["Churn"])
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    service_cols = [
        "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    out["ServiceCount"] = sum((out[c] == "Yes").astype(int) for c in service_cols)
    out["MonthlyToTotalRatio"] = out["MonthlyCharges"] / (out["TotalCharges"].fillna(0) + 1)
    return out


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]), numeric),
            ("cat", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]), categorical),
        ],
        remainder="drop",
    )


def build_models(preprocessor: ColumnTransformer) -> dict[str, Pipeline]:
    logistic = LogisticRegression(max_iter=1500, class_weight="balanced")
    forest = RandomForestClassifier(
        n_estimators=350, min_samples_leaf=2, class_weight="balanced",
        random_state=42, n_jobs=-1,
    )
    models = {
        "Logistic Regression": Pipeline([
            ("prep", preprocessor),
            ("model", logistic),
        ]),
        "Random Forest": Pipeline([
            ("prep", preprocessor),
            ("model", forest),
        ]),
        "Gradient Boosting": Pipeline([
            ("prep", preprocessor),
            ("model", GradientBoostingClassifier(random_state=42)),
        ]),
        "Voting Ensemble": Pipeline([
            ("prep", preprocessor),
            ("model", VotingClassifier(
                estimators=[("logistic", logistic), ("forest", forest)],
                voting="soft",
            )),
        ]),
    }
    return models


def save_eda(df: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.countplot(data=df, x="ChurnFlag", ax=axes[0], palette="Set2", hue="ChurnFlag", legend=False)
    axes[0].set_title("Churn distribution")
    axes[0].set_xlabel("Churned (0 = No, 1 = Yes)")
    sns.boxplot(data=df, x="ChurnFlag", y="MonthlyCharges", ax=axes[1], hue="ChurnFlag", palette="Set2", legend=False)
    axes[1].set_title("Monthly charges by churn status")
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "eda.png", dpi=160)
    plt.close(fig)


def save_confusion_matrix(y_true, y_pred) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Best model confusion matrix")
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "confusion_matrix.png", dpi=160)
    plt.close(fig)


def run() -> dict:
    ARTIFACTS.mkdir(exist_ok=True)
    df = add_features(load_data())
    save_eda(df)

    y = df.pop("ChurnFlag")
    df = df.drop(columns=["Churn"] if "Churn" in df else [])
    X_train, X_test, y_train, y_test = train_test_split(
        df, y, test_size=0.2, stratify=y, random_state=42
    )
    models = build_models(make_preprocessor(X_train))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {"f1": "f1", "roc_auc": "roc_auc", "precision": "precision", "recall": "recall"}
    results = {}
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted[name] = model
        cv_result = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        results[name] = {
            "test_precision": round(precision_score(y_test, pred), 4),
            "test_recall": round(recall_score(y_test, pred), 4),
            "test_f1": round(f1_score(y_test, pred), 4),
            "test_roc_auc": round(roc_auc_score(y_test, proba), 4),
            "test_pr_auc": round(average_precision_score(y_test, proba), 4),
            "cv_f1_mean": round(cv_result["test_f1"].mean(), 4),
            "cv_f1_std": round(cv_result["test_f1"].std(), 4),
        }

    best_name = max(results, key=lambda n: results[n]["test_f1"])
    best_model = fitted[best_name]
    best_pred = best_model.predict(X_test)
    save_confusion_matrix(y_test, best_pred)

    cluster_features = ["tenure", "MonthlyCharges", "TotalCharges", "ServiceCount"]
    cluster_df = df[cluster_features].copy()
    cluster_df = cluster_df.fillna(cluster_df.median())
    cluster_input = StandardScaler().fit_transform(cluster_df)
    kmeans = KMeans(n_clusters=4, n_init=20, random_state=42)
    clusters = kmeans.fit_predict(cluster_input)
    cluster_summary = df.assign(Cluster=clusters, Churn=y).groupby("Cluster").agg(
        customers=("Cluster", "size"),
        churn_rate=("Churn", "mean"),
        avg_tenure=("tenure", "mean"),
        avg_monthly_charges=("MonthlyCharges", "mean"),
    ).round(3)
    cluster_summary["recommended_action"] = [
        "Loyalty rewards and annual-plan upgrade",
        "Onboarding support and service education",
        "Targeted discount or contract migration",
        "Technical support and personalized bundle",
    ][: len(cluster_summary)]

    joblib.dump(best_model, ARTIFACTS / "churn_model.joblib")
    joblib.dump(kmeans, ARTIFACTS / "kmeans.joblib")
    cluster_summary.to_csv(ARTIFACTS / "cluster_summary.csv")
    metrics = {
        "dataset_rows": int(len(df)),
        "dataset_columns": int(df.shape[1]),
        "churn_rate": round(float(y.mean()), 4),
        "best_model": best_name,
        "models": results,
        "best_model_classification_report": classification_report(y_test, best_pred, output_dict=True),
        "cluster_silhouette_score": round(float(silhouette_score(cluster_input, clusters)), 4),
    }
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({"best_model": best_name, "metrics": results[best_name], "silhouette": metrics["cluster_silhouette_score"]}, indent=2))
    return metrics


if __name__ == "__main__":
    run()
