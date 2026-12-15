"""
Project: Predicting Hit Songs & Virality Using Audio Feature Engineering
Script Description: Trains, tunes, and evaluates Random Forest and XGBoost classifiers
                    against a majority-class baseline on deduplicated track features
                    (excluding 'popularity').

Attribution & Methodological Citations:
- Random Forest: Breiman, L. (2001). "Random Forests", Machine Learning, 45(1), 5-32.
- XGBoost: Chen, T., & Guestrin, C. (2016). "XGBoost: A Scalable Tree Boosting System",
  Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining.
"""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
import xgboost as xgb

# ==========================================
# 1. LOAD DATASET & PREPARE FEATURES / TARGET
# ==========================================
print("Loading master dataset...")
df = pd.read_csv("Master_Spotify_Hit_Prediction_Dataset.csv")

if "track_id" in df.columns:
    df = df.drop_duplicates(subset=["track_id"], keep="first").copy()

drop_cols = [
    "Unnamed: 0",
    "track_id",
    "track_name",
    "artists",
    "album_name",
    "track_genre",
    "artwork_url",
    "track_url",
    "popularity",
    "is_hit",
]

actual_drop_cols = [col for col in drop_cols if col in df.columns]
X = df.drop(columns=actual_drop_cols)
y = df["is_hit"]

print(f"Features shape: {X.shape}")

# ==========================================
# 2. STRATIFIED TRAIN / TEST SPLIT
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training set shape: {X_train.shape}, Test set shape: {X_test.shape}")

pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

# ==========================================
# 3. BASELINE & TUNED MODELS (RF & XGBOOST)
# ==========================================
dummy_baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)

rf_grid = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42, n_jobs=-1),
    param_grid={
        "n_estimators": [100],
        "max_depth": [8, 15],
        "min_samples_leaf": [2, 5],
        "class_weight": [None, "balanced"],
    },
    scoring="f1",
    cv=cv,
    n_jobs=-1,
)
rf_grid.fit(X_train, y_train)
best_rf = rf_grid.best_estimator_

xgb_grid = GridSearchCV(
    estimator=xgb.XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    ),
    param_grid={
        "max_depth": [4, 6],
        "min_child_weight": [2, 5],
        "scale_pos_weight": [1.0, pos_weight],
    },
    scoring="f1",
    cv=cv,
    n_jobs=-1,
)
xgb_grid.fit(X_train, y_train)
best_xgb = xgb_grid.best_estimator_

print("\nBest Random Forest Params:", rf_grid.best_params_)
print("Best XGBoost Params:", xgb_grid.best_params_)

# ==========================================
# 4. EVALUATE & COMPARE
# ==========================================
models = {
    "Majority Baseline (Non-Hit)": dummy_baseline,
    "Random Forest (Tuned)": best_rf,
    "XGBoost (Tuned)": best_xgb,
}

summary_rows = []
for name, model in models.items():
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print(f"\n--- {name} ---")
    print(f"Accuracy: {acc * 100:.2f}%")
    print(classification_report(y_test, y_pred, zero_division=0))

    summary_rows.append([
        name,
        f"{acc * 100:.2f}%",
        f"{prec:.2f}",
        f"{rec:.2f}",
        f"{f1:.2f}",
    ])

summary_df = pd.DataFrame(
    summary_rows,
    columns=["Model", "Accuracy", "Hit Precision", "Hit Recall", "Hit F1"],
)
print("\n=== SUMMARY TABLE ===")
print(summary_df.to_string(index=False))

# ==========================================
# 5. GENERATE 300 DPI VISUALS (.PNG)
# ==========================================
print("\nGenerating professional visuals...")
sns.set_theme(style="whitegrid")

# 1. Feature Importances (Tuned Random Forest)
importances = pd.Series(
    best_rf.feature_importances_, index=X.columns
).sort_values(ascending=True)
plt.figure(figsize=(10, 6))
importances.tail(10).plot(kind="barh", color="#1DB954")
plt.title(
    "Top 10 Audio & Engineered Feature Importances",
    fontsize=14,
    weight="bold",
)
plt.xlabel("Mean Decrease in Impurity", fontsize=12)
plt.ylabel("Features", fontsize=12)
plt.tight_layout()
plt.savefig("feature_importances.png", dpi=300)
plt.close()
print("Saved: feature_importances.png")

# 2. Confusion Matrix (Tuned Random Forest)
cm = confusion_matrix(y_test, best_rf.predict(X_test))
plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    cbar=False,
    xticklabels=["Pred Non-Hit", "Pred Hit"],
    yticklabels=["Actual Non-Hit", "Actual Hit"],
)
plt.title(
    "Random Forest Confusion Matrix",
    fontsize=14,
    weight="bold",
)
plt.xlabel("Predicted Label", fontsize=12)
plt.ylabel("True Label", fontsize=12)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.close()
print("Saved: confusion_matrix.png")

# 3. Summary Table Image
fig, ax = plt.subplots(figsize=(11, 2.8))
ax.axis("off")
ax.axis("tight")
tbl = ax.table(
    cellText=summary_rows,
    colLabels=["Model", "Accuracy", "Hit Precision", "Hit Recall", "Hit F1"],
    cellLoc="center",
    loc="center",
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(10.5)
tbl.scale(1.15, 1.7)
for (row_idx, col_idx), cell in tbl.get_celld().items():
    if row_idx == 0:
        cell.set_facecolor("#1DB954")
        cell.set_text_props(weight="bold", color="white")
    else:
        cell.set_facecolor("#F8F9FA" if row_idx % 2 == 0 else "#FFFFFF")
plt.title(
    "Model Performance Summary",
    fontsize=13,
    weight="bold",
    pad=12,
)
plt.tight_layout()
plt.savefig("model_performance_table.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved: model_performance_table.png")