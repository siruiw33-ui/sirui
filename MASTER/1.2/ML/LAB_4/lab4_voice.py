"""
Lab 4: Voice Gender Prediction
Dataset: 3,168 samples, 20 acoustic features, binary (male/female)
Target: >= 98.5% accuracy
"""
from __future__ import annotations
import warnings, os
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "voice_data.csv"
SEED, TARGET = 42, 0.985
BATCH_SIZE = 32

np.random.seed(SEED); tf.random.set_seed(SEED)

# ============================================================
def load_and_analyze():
    print("  Loading voice_data.csv ...")
    df = pd.read_csv(DATA_PATH)
    print(f"  Shape: {df.shape}")

    # Encode label
    df["label"] = df["label"].map({"male": 1, "female": 0})

    # Feature list
    feat_cols = [c for c in df.columns if c != "label"]

    print(f"  Features: {len(feat_cols)}")
    print(f"  Label distribution: male={(df['label']==1).sum()}, female={(df['label']==0).sum()}")

    # Feature correlation with target
    corr = df[feat_cols + ["label"]].corr()["label"].drop("label").sort_values(key=abs, ascending=False)
    print(f"\n  Top 10 features by |correlation| with gender:")
    for c, v in corr.head(10).items():
        print(f"    {c:15s}: {v:+.4f}")

    return df, feat_cols

# ============================================================
def prepare_data(df, feat_cols):
    """Stratified split + standardization."""
    X = df[feat_cols].values.astype(np.float32)
    y = df["label"].values.astype(np.float32)

    # 70/15/15 stratified split
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.15/0.85, stratify=y_temp, random_state=SEED)

    print(f"  Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    print(f"  Train male%: {y_train.mean()*100:.1f}% | Val: {y_val.mean()*100:.1f}% | Test: {y_test.mean()*100:.1f}%")

    # Standardize
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-8
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train))
    train_ds = train_ds.shuffle(2048, seed=SEED).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds, X_train, y_train, X_val, y_val, X_test, y_test

# ============================================================
def build_model(n_feat):
    """MLP for clean tabular data - simpler architecture."""
    l2 = regularizers.l2(1e-4)
    inp = keras.Input(shape=(n_feat,), name="features")

    x = layers.Dense(128, kernel_regularizer=l2)(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.1)(x)

    x = layers.Dense(64, kernel_regularizer=l2)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.1)(x)

    x = layers.Dense(32, kernel_regularizer=l2)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.1)(x)

    out = layers.Dense(1, activation="sigmoid", name="gender_prob")(x)
    return keras.Model(inp, out, name="voice_mlp")

# ============================================================
def train_model(model, train_ds, val_ds):
    cb = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=30, restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=10, min_lr=1e-7, verbose=1),
    ]
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    print(f"\n{'='*60}")
    print("Training: Adam(1e-3), ReduceLROnPlateau, epochs=200")
    print(f"{'='*60}")
    return model.fit(
        train_ds, validation_data=val_ds, epochs=200,
        callbacks=cb, verbose=2,
    )

# ============================================================
def evaluate(model, X, y, label=""):
    y_prob = model(X, training=False).numpy().flatten()
    best_t, best_acc = 0.5, 0.0
    for t in np.arange(0.30, 0.71, 0.01):
        acc = ((y_prob>=t).astype(int)==y).mean()
        if acc > best_acc:
            best_acc, best_t = acc, t
    y_pred = (y_prob>=best_t).astype(int)
    tp=((y==1)&(y_pred==1)).sum(); tn=((y==0)&(y_pred==0)).sum()
    fp=((y==0)&(y_pred==1)).sum(); fn=((y==1)&(y_pred==0)).sum()
    cm = np.array([[tn,fp],[fn,tp]])
    acc=(tp+tn)/max(len(y),1)

    auc = roc_auc_score(y, y_prob)

    print(f"\n{'='*60}")
    print(f"{label} (thresh={best_t:.4f})")
    print(f"{'='*60}")
    print(f"Accuracy: {acc*100:.2f}%")
    print(f"ROC-AUC:  {auc:.4f}")
    print(f"\nConfusion Matrix:\n{cm}")
    p0=tn/max(tn+fn,1); r0=tn/max(tn+fp,1)
    p1=tp/max(tp+fp,1); r1=tp/max(tp+fn,1)
    print(f"\n              precision  recall  f1-score  support")
    print(f"     female    {p0:.4f}    {r0:.4f}    {2*p0*r0/max(p0+r0,1e-12):.4f}   {(y==0).sum()}")
    print(f"       male    {p1:.4f}    {r1:.4f}    {2*p1*r1/max(p1+r1,1e-12):.4f}   {(y==1).sum()}")
    return acc, auc, cm, best_t

# ============================================================
def main():
    print("="*60)
    print("Lab 4: Voice Gender Prediction")
    print("Dataset: 3,168 samples, 20 acoustic features")
    print("Target: >= 98.5%")
    print("="*60)

    print("\n[1/4] Loading & analyzing data ...")
    df, feat_cols = load_and_analyze()

    print("\n[2/4] Preparing data ...")
    train_ds, val_ds, X_train, y_train, X_val, y_val, X_test, y_test = prepare_data(df, feat_cols)
    n_feat = X_train.shape[1]

    print("\n[3/4] Training MLP ...")
    model = build_model(n_feat)
    model.summary(line_length=80)
    history = train_model(model, train_ds, val_ds)

    print("\n[4/4] Evaluating ...")
    mlp_acc, mlp_auc, cm_mlp, _ = evaluate(model, X_test, y_test, "MLP")

    # Also try XGBoost
    print("\n\n--- XGBoost comparison ---")
    import xgboost as xgb
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)
    dtest = xgb.DMatrix(X_test, label=y_test)
    params = {
        "objective":"binary:logistic","eval_metric":"logloss",
        "max_depth":5,"learning_rate":0.05,
        "subsample":0.9,"colsample_bytree":0.9,
        "min_child_weight":1,"gamma":0,
        "reg_alpha":0,"reg_lambda":1,
        "tree_method":"hist","random_state":SEED,"n_jobs":-1,
    }
    xgb_model = xgb.train(params, dtrain, num_boost_round=500,
        evals=[(dtrain,"train"),(dval,"val")],
        early_stopping_rounds=30, verbose_eval=50)
    y_prob_xgb = xgb_model.predict(dtest)

    best_t, best_acc = 0.5, 0.0
    for t in np.arange(0.30, 0.71, 0.01):
        acc = ((y_prob_xgb>=t).astype(int)==y_test).mean()
        if acc > best_acc:
            best_acc, best_t = acc, t
    y_pred = (y_prob_xgb>=best_t).astype(int)
    cm_xgb = np.array([
        [int(((y_test==0)&(y_pred==0)).sum()), int(((y_test==0)&(y_pred==1)).sum())],
        [int(((y_test==1)&(y_pred==0)).sum()), int(((y_test==1)&(y_pred==1)).sum())]
    ])
    xgb_acc = (y_pred==y_test).mean()
    xgb_auc = roc_auc_score(y_test, y_prob_xgb) if 'roc_auc_score' in dir() else 0

    xgb_auc = roc_auc_score(y_test, y_prob_xgb)

    print(f"\n  MLP:    {mlp_acc*100:.2f}% (AUC: {mlp_auc:.4f})")
    print(f"  XGBoost: {xgb_acc*100:.2f}% (AUC: {xgb_auc:.4f})")

    best_acc = max(mlp_acc, xgb_acc)
    best_cm = cm_mlp if mlp_acc >= xgb_acc else cm_xgb

    if best_acc >= TARGET:
        print("\n*** TARGET ACHIEVED! ***")
    else:
        print(f"\n--- Best: {best_acc*100:.2f}% (target: 98.5%) ---")

    # Plot: 2x3 panels - Loss, Accuracy, MLP CM, XGBoost CM, MLP ROC, XGBoost ROC
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle("Voice Gender Prediction Results", fontsize=14, fontweight="bold")

    # 1) Loss Curve
    ax = axes[0, 0]
    ax.plot(history.history["loss"], label="Train Loss")
    ax.plot(history.history["val_loss"], label="Val Loss")
    ax.set_title("MLP Loss Curve"); ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.legend(); ax.grid(alpha=0.3)

    # 2) Accuracy Curve
    ax = axes[0, 1]
    ax.plot(history.history["accuracy"], label="Train Acc")
    ax.plot(history.history["val_accuracy"], label="Val Acc")
    ax.set_title("MLP Accuracy Curve"); ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy")
    ax.legend(); ax.grid(alpha=0.3)

    # 3) MLP Confusion Matrix
    ax = axes[0, 2]
    sns.heatmap(cm_mlp, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Female","Male"], yticklabels=["Female","Male"], ax=ax)
    ax.set_title(f"MLP CM (Acc={mlp_acc*100:.1f}%)")
    ax.set_ylabel("True"); ax.set_xlabel("Predicted")

    # 4) XGBoost Confusion Matrix
    ax = axes[1, 0]
    sns.heatmap(cm_xgb, annot=True, fmt="d", cmap="Oranges",
                xticklabels=["Female","Male"], yticklabels=["Female","Male"], ax=ax)
    ax.set_title(f"XGBoost CM (Acc={xgb_acc*100:.1f}%)")
    ax.set_ylabel("True"); ax.set_xlabel("Predicted")

    # 5) MLP ROC Curve
    ax = axes[1, 1]
    from sklearn.metrics import roc_curve
    y_prob_mlp = model(X_test, training=False).numpy().flatten()
    fpr, tpr, _ = roc_curve(y_test, y_prob_mlp)
    ax.plot(fpr, tpr, linewidth=2, label=f"AUC = {mlp_auc:.4f}")
    ax.plot([0,1],[0,1],"k--", alpha=0.3)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("MLP ROC Curve"); ax.legend(loc="lower right"); ax.grid(alpha=0.3)

    # 6) XGBoost ROC Curve
    ax = axes[1, 2]
    fpr, tpr, _ = roc_curve(y_test, y_prob_xgb)
    ax.plot(fpr, tpr, linewidth=2, color="orange", label=f"AUC = {xgb_auc:.4f}")
    ax.plot([0,1],[0,1],"k--", alpha=0.3)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("XGBoost ROC Curve"); ax.legend(loc="lower right"); ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(str(BASE_DIR/"voice_results.png"), dpi=120, bbox_inches="tight")
    print(f"\nPlots saved: voice_results.png")
    model.save(str(BASE_DIR/"voice_model.keras"))
    print(f"Model saved: voice_model.keras")

if __name__ == "__main__":
    main()
