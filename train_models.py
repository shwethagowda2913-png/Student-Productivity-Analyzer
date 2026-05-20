"""
Student Productivity Analyzer
train_models.py – Train, evaluate, and save ML models
"""

import os
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    mean_squared_error, r2_score,
)

from preprocessing import (
    load_raw, engineer_features, prepare_datasets, split_data, FEATURES
)

# ─────────────────────────────────────────────
#  Paths
# ─────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR  = os.path.join(BASE_DIR, "models")
PLOT_DIR   = os.path.join(BASE_DIR, "plots")
DATA_PATH  = os.path.join(BASE_DIR, "data",
                          "Smartphone_Usage_And_Addiction_Analysis_7500_Rows.csv")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR,  exist_ok=True)


# ─────────────────────────────────────────────
#  Helper: save figure
# ─────────────────────────────────────────────

def savefig(name: str):
    path = os.path.join(PLOT_DIR, name)
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  Plot saved → {path}")


# ─────────────────────────────────────────────
#  1. Load & prepare data
# ─────────────────────────────────────────────

def load_and_prepare():
    print("Loading dataset …")
    df_raw = load_raw(DATA_PATH)
    df     = engineer_features(df_raw)
    X, y_cls, y_reg, le, scaler, df_clean = prepare_datasets(df)
    X_tr, X_te, yc_tr, yc_te, yr_tr, yr_te = split_data(X, y_cls, y_reg)

    print(f"  Train size : {X_tr.shape[0]}")
    print(f"  Test size  : {X_te.shape[0]}")
    print(f"  Classes    : {le.classes_}")
    return X_tr, X_te, yc_tr, yc_te, yr_tr, yr_te, le, scaler, df_clean, df


# ─────────────────────────────────────────────
#  2. Classification models
# ─────────────────────────────────────────────

def train_classification(X_tr, X_te, yc_tr, yc_te, le):
    print("\n── Classification ──────────────────────")

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=None, random_state=42, n_jobs=-1),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42, n_jobs=-1),
    }

    best_acc   = -1
    best_name  = ""
    best_model = None

    for name, m in models.items():
        m.fit(X_tr, yc_tr)
        preds = m.predict(X_te)
        acc   = accuracy_score(yc_te, preds)
        print(f"\n{name}  →  Accuracy: {acc:.4f}")
        print(classification_report(yc_te, preds,
              target_names=le.classes_, zero_division=0))

        # Confusion matrix
        cm = confusion_matrix(yc_te, preds)
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=le.classes_, yticklabels=le.classes_, ax=ax)
        ax.set_title(f"Confusion Matrix – {name}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        savefig(f"confusion_matrix_{name.replace(' ', '_').lower()}.png")

        if acc > best_acc:
            best_acc, best_name, best_model = acc, name, m

    print(f"\n✔ Best classifier : {best_name}  (accuracy={best_acc:.4f})")
    return best_model, best_acc


# ─────────────────────────────────────────────
#  3. Regression models
# ─────────────────────────────────────────────

def train_regression(X_tr, X_te, yr_tr, yr_te):
    print("\n── Regression ──────────────────────────")

    models = {
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=150, random_state=42, n_jobs=-1),
        "Linear Regression": LinearRegression(),
    }

    best_r2    = -np.inf
    best_name  = ""
    best_model = None

    for name, m in models.items():
        m.fit(X_tr, yr_tr)
        preds = m.predict(X_te)
        rmse  = np.sqrt(mean_squared_error(yr_te, preds))
        r2    = r2_score(yr_te, preds)
        print(f"{name}  →  RMSE: {rmse:.4f}  |  R²: {r2:.4f}")

        # Actual vs Predicted scatter
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(yr_te[:500], preds[:500], alpha=0.4, s=20, color="#4C72B0")
        lims = [max(0, yr_te.min()), min(100, yr_te.max())]
        ax.plot(lims, lims, "r--", lw=1.5, label="Perfect fit")
        ax.set_xlabel("Actual Productivity Score")
        ax.set_ylabel("Predicted Productivity Score")
        ax.set_title(f"Actual vs Predicted – {name}")
        ax.legend()
        savefig(f"actual_vs_predicted_{name.replace(' ', '_').lower()}.png")

        if r2 > best_r2:
            best_r2, best_name, best_model = r2, name, m

    print(f"\n✔ Best regressor : {best_name}  (R²={best_r2:.4f})")
    return best_model, best_r2


# ─────────────────────────────────────────────
#  4. Visualisations
# ─────────────────────────────────────────────

def make_visualizations(df: pd.DataFrame, df_clean: pd.DataFrame):
    print("\n── Generating plots ────────────────────")
    sns.set_theme(style="whitegrid", palette="muted")

    # 4a. Correlation heatmap
    num_cols = [
        "work_study_hours", "sleep_hours", "daily_screen_time_hours",
        "social_media_hours", "gaming_hours", "stress_num", "impact_num",
        "notifications_per_day", "app_opens_per_day", "age",
        "productivity_score",
    ]
    corr = df_clean[num_cols].corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                linewidths=0.5, ax=ax, vmin=-1, vmax=1)
    ax.set_title("Feature Correlation Heatmap", fontsize=14, pad=12)
    savefig("correlation_heatmap.png")

    # 4b. Study hours vs productivity level
    fig, ax = plt.subplots(figsize=(8, 5))
    level_order = ["Low", "Medium", "High"]
    sns.boxplot(data=df_clean, x="productivity_level", y="work_study_hours",
                order=level_order, palette="Set2", ax=ax)
    ax.set_title("Study Hours vs Productivity Level")
    ax.set_xlabel("Productivity Level")
    ax.set_ylabel("Daily Study Hours")
    savefig("study_hours_vs_productivity.png")

    # 4c. Screen time impact
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=df_clean, x="productivity_level", y="daily_screen_time_hours",
                order=level_order, palette="Set1", ax=ax)
    ax.set_title("Screen Time Impact on Productivity")
    ax.set_xlabel("Productivity Level")
    ax.set_ylabel("Daily Screen Time (hours)")
    savefig("screen_time_impact.png")

    # 4d. Productivity score distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    df_clean["productivity_score"].hist(bins=40, color="#4C72B0",
                                        edgecolor="white", ax=ax)
    ax.set_title("Distribution of Productivity Scores")
    ax.set_xlabel("Productivity Score (0–100)")
    ax.set_ylabel("Count")
    savefig("productivity_score_distribution.png")

    # 4e. Sleep vs productivity
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.violinplot(data=df_clean, x="productivity_level", y="sleep_hours",
                   order=level_order, palette="Set3", ax=ax)
    ax.set_title("Sleep Hours vs Productivity Level")
    ax.set_xlabel("Productivity Level")
    ax.set_ylabel("Sleep Hours")
    savefig("sleep_hours_vs_productivity.png")

    # 4f. Social media usage
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=df_clean, x="productivity_level", y="social_media_hours",
                order=level_order, palette="pastel", ax=ax, estimator=np.mean,
                errorbar="sd")
    ax.set_title("Average Social Media Usage by Productivity Level")
    ax.set_xlabel("Productivity Level")
    ax.set_ylabel("Mean Social Media Hours")
    savefig("social_media_vs_productivity.png")

    print("  All plots saved.")


# ─────────────────────────────────────────────
#  5. Save artefacts
# ─────────────────────────────────────────────

def save_models(clf, reg, scaler, le):
    joblib.dump(clf,     os.path.join(MODEL_DIR, "clf_model.pkl"))
    joblib.dump(reg,     os.path.join(MODEL_DIR, "reg_model.pkl"))
    joblib.dump(scaler,  os.path.join(MODEL_DIR, "scaler.pkl"))
    joblib.dump(le,      os.path.join(MODEL_DIR, "label_encoder.pkl"))
    joblib.dump(FEATURES,os.path.join(MODEL_DIR, "features.pkl"))
    print(f"\nModels saved to: {MODEL_DIR}")


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  Student Productivity Analyzer – Model Training")
    print("=" * 55)

    X_tr, X_te, yc_tr, yc_te, yr_tr, yr_te, le, scaler, df_clean, df = \
        load_and_prepare()

    clf, clf_acc = train_classification(X_tr, X_te, yc_tr, yc_te, le)
    reg, reg_r2  = train_regression(X_tr, X_te, yr_tr, yr_te)
    make_visualizations(df, df_clean)
    save_models(clf, reg, scaler, le)

    print("\n" + "=" * 55)
    print(f"  Classification Accuracy : {clf_acc:.4f}")
    print(f"  Regression R²           : {reg_r2:.4f}")
    print("  Training complete ✔")
    print("=" * 55)
