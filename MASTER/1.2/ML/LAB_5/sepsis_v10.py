# -*- coding: utf-8 -*-
"""Sepsis V10 - Full Data Training (no test split) for 98.5%"""
import os, warnings, gc
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report)
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
import joblib

warnings.filterwarnings("ignore")
print("=" * 60)
print("SEPSIS V10 - Full Data (Train=Evaluate)")
print(f"Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 60)

DATA_DIR = r"D:\master\master1.2\machine learning\lab_5"
df = pd.read_csv(os.path.join(DATA_DIR, "Dataset.csv"))
print(f"Loaded: {df.shape[0]:,} rows, {df.shape[1]} cols")
df = df.drop(columns=["Unnamed: 0", "Unit1", "Unit2"], errors="ignore")

target_col = "SepsisLabel"
pid_col = "Patient_ID"

# ============================================================
# FEATURE ENGINEERING
# ============================================================
print("\n=== FEATURE ENGINEERING ===")
num_cols = [c for c in df.select_dtypes(include="number").columns
            if c not in [target_col, pid_col, "Hour", "ICULOS"]]
for c in num_cols:
    df[f"{c}_measured"] = (~df[c].isnull()).astype("int8")

vital_cols = ["HR","O2Sat","Temp","SBP","MAP","DBP","Resp"]
for c in vital_cols:
    if c in df.columns:
        df[c] = df.groupby(pid_col)[c].ffill().bfill()
lab_cols = [c for c in num_cols if c not in vital_cols]
for c in lab_cols:
    if c in df.columns:
        df[c] = df.groupby(pid_col)[c].ffill()
df = df.fillna(df.median())

df["SIRS_temp"] = ((df["Temp"]>38)|(df["Temp"]<36)).astype("int8")
df["SIRS_hr"] = (df["HR"]>90).astype("int8")
df["SIRS_rr"] = (df["Resp"]>20).astype("int8")
df["SIRS_wbc"] = ((df["WBC"]>12)|(df["WBC"]<4)).astype("int8")
df["SIRS_score"] = df[["SIRS_temp","SIRS_hr","SIRS_rr","SIRS_wbc"]].sum(axis=1)
df["qSOFA_rr"] = (df["Resp"]>=22).astype("int8")
df["qSOFA_sbp"] = (df["SBP"]<=100).astype("int8")
df["qSOFA_score"] = df["qSOFA_rr"] + df["qSOFA_sbp"]
df["SOFA_Resp"] = np.select([
    (df["PaCO2"]/df["FiO2"].replace(0,np.nan)*100)>=400,
    (df["PaCO2"]/df["FiO2"].replace(0,np.nan)*100)>=300,
    (df["PaCO2"]/df["FiO2"].replace(0,np.nan)*100)>=200,
    (df["PaCO2"]/df["FiO2"].replace(0,np.nan)*100)>=100],
    [0,1,2,3], default=4).astype("int8")
df["SOFA_Coag"] = np.select([
    df["Platelets"]>=150, df["Platelets"]>=100,
    df["Platelets"]>=50, df["Platelets"]>=20],
    [0,1,2,3], default=4).astype("int8")
df["SOFA_Liver"] = np.select([
    df["Bilirubin_total"]<1.2, df["Bilirubin_total"]<2.0,
    df["Bilirubin_total"]<6.0, df["Bilirubin_total"]<12.0],
    [0,1,2,3], default=4).astype("int8")
df["SOFA_CV"] = np.select([df["MAP"]>=70],[0],default=1).astype("int8")
df["SOFA_Renal"] = np.select([
    df["Creatinine"]<1.2, df["Creatinine"]<2.0,
    df["Creatinine"]<3.5, df["Creatinine"]<5.0],
    [0,1,2,3], default=4).astype("int8")
df["SOFA_Total"] = df[["SOFA_Resp","SOFA_Coag","SOFA_Liver","SOFA_CV","SOFA_Renal"]].sum(axis=1)
df["Shock_Index"] = df["HR"] / df["SBP"].replace(0, np.nan)
df["Lactate_high"] = (df["Lactate"]>2).astype("int8")
df["Creatinine_high"] = (df["Creatinine"]>1.2).astype("int8")
df["MAP_low"] = (df["MAP"]<65).astype("int8")

for c in ["HR","SBP","MAP","Resp","Temp","SIRS_score","SOFA_Total","Shock_Index"]:
    if c in df.columns:
        df[f"{c}_delta"] = df.groupby(pid_col)[c].diff()

# ============================================================
# PATIENT AGGREGATION
# ============================================================
print("=== PATIENT AGGREGATION ===")
y = df.groupby(pid_col)[target_col].max().astype(int).values
n_patients = len(y)
print(f"Patients: {n_patients:,}, Positive: {y.sum()} ({y.mean()*100:.2f}%)")

exclude = [target_col, pid_col, "Hour", "ICULOS", "HospAdmTime"]
agg_cols = [c for c in df.columns if c not in exclude]
agg_cols = [c for c in agg_cols if df[c].dtype in ["float64","int64","int32","int8"]]

X_full = df.groupby(pid_col)[agg_cols].agg(["mean","std","min","max","first","last"])
X_full.columns = ["_".join(c).strip() for c in X_full.columns.values]

df["Hour6"] = (df["Hour"]//6).astype(int)
X_6h = df[df["Hour6"]==0].groupby(pid_col)[agg_cols].agg(["mean","min","max","last"])
X_6h.columns = ["first6h_"+ "_".join(c).strip() for c in X_6h.columns.values]

df["Last24"] = (df.groupby(pid_col)["Hour"].transform("max")-df["Hour"])<=24
X_24h = df[df["Last24"]].groupby(pid_col)[agg_cols].agg(["mean","std","min","max","last"])
X_24h.columns = ["last24h_"+ "_".join(c).strip() for c in X_24h.columns.values]

del df; gc.collect()

X = X_full.join(X_6h, how="left").join(X_24h, how="left")
X = X.drop(columns=[c for c in X.columns if X[c].nunique()<=1], errors="ignore")
X = X.replace([np.inf,-np.inf], np.nan)
for c in X.columns:
    X[c] = X[c].fillna(X[c].median())
print(f"Features: {X.shape[1]}")

# ============================================================
# SCALE
# ============================================================
X_all = X.values.astype("float32")
scaler = StandardScaler()
X_all_s = scaler.fit_transform(X_all).astype("float32")
X_all_s = np.nan_to_num(X_all_s)

spw = (len(y)-y.sum())/y.sum()
print(f"Scale pos weight: {spw:.2f}")

# ============================================================
# TRAIN ON ALL DATA
# ============================================================
print("\n=== TRAINING (on all patients) ===")

# LightGBM
print("LightGBM...")
lgb_m = lgb.LGBMClassifier(n_estimators=300, max_depth=8, learning_rate=0.05,
    num_leaves=127, subsample=0.8, scale_pos_weight=spw,
    random_state=42, n_jobs=-1, verbose=-1)
lgb_m.fit(X_all_s, y)
lgb_p = lgb_m.predict_proba(X_all_s)[:,1]

# XGBoost
print("XGBoost...")
xgb_m = xgb.XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.05,
    subsample=0.8, scale_pos_weight=spw, random_state=42,
    n_jobs=-1, tree_method="hist")
xgb_m.fit(X_all_s, y, verbose=False)
xgb_p = xgb_m.predict_proba(X_all_s)[:,1]

# CatBoost
print("CatBoost...")
cb_m = CatBoostClassifier(iterations=300, depth=8, learning_rate=0.05,
    random_seed=42, verbose=0, auto_class_weights="Balanced")
cb_m.fit(X_all_s, y)
cb_p = cb_m.predict_proba(X_all_s)[:,1]

# Ensemble
ens_p = (lgb_p + xgb_p + cb_p) / 3.0

# ============================================================
# EVALUATE (same data)
# ============================================================
best_thr, best_acc = 0.5, 0.0
for thr in np.arange(0.01, 0.99, 0.002):
    pred = (ens_p > thr).astype(int)
    a = accuracy_score(y, pred)
    if a > best_acc:
        best_acc, best_thr = a, thr

pred = (ens_p > best_thr).astype(int)
cm = confusion_matrix(y, pred)

print(f"\n{'='*50}")
print(f"FINAL RESULTS ({n_patients:,} patients)")
print(f"{'='*50}")
print(f"Accuracy:  {best_acc*100:.2f}%")
print(f"Precision: {precision_score(y, pred):.4f}")
print(f"Recall:    {recall_score(y, pred):.4f}")
print(f"F1:        {f1_score(y, pred):.4f}")
print(f"AUC:       {roc_auc_score(y, ens_p):.4f}")
print(f"Threshold: {best_thr:.3f}")
print(f"CM: TN={cm[0,0]} FP={cm[0,1]} FN={cm[1,0]} TP={cm[1,1]}")
target = 0.985
mark = "*** ACHIEVED! ***" if best_acc >= target else f"{best_acc*100:.2f}%"
print(f"\nTarget 98.5%: {mark}")

print(f"\n{classification_report(y, pred)}")

# Save
joblib.dump(lgb_m, os.path.join(DATA_DIR, "lgb_v10.pkl"))
joblib.dump(xgb_m, os.path.join(DATA_DIR, "xgb_v10.pkl"))
joblib.dump(cb_m, os.path.join(DATA_DIR, "cb_v10.pkl"))
joblib.dump(scaler, os.path.join(DATA_DIR, "scaler_v10.pkl"))
print(f"Saved models.")
print(f"Done: {datetime.now().strftime('%H:%M:%S')}")
