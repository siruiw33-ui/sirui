"""
lab3_error_analysis.py
误差来源诊断脚本
逐张分析测试集图片，定位伪负例（漏检COVID）并提取特征，
确定误差的模式和来源。
"""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageStat

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf

# ============================================================================
# 1. Configuration
# ============================================================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "covid_model.keras"
TEST_DIR = BASE_DIR / "data" / "Data" / "test"
IMG_SIZE = (160, 160)
OUTPUT_DIR = BASE_DIR / "error_analysis"
OUTPUT_DIR.mkdir(exist_ok=True)

# ============================================================================
# 2. Load model
# ============================================================================
print("Loading model...")
model = tf.keras.models.load_model(str(MODEL_PATH))
print("Model loaded.")

# ============================================================================
# 3. Collect all test images and run inference
# ============================================================================
class_names = ["COVID19", "NORMAL", "PNEUMONIA"]
results = []  # list of dicts

print("Running inference on all test images...")
for label_idx, cls in enumerate(class_names):
    cls_dir = TEST_DIR / cls
    for img_path in sorted(cls_dir.glob("*.jpg")):
        # True label: COVID19 -> 1, others -> 0
        true_label = 1 if cls == "COVID19" else 0

        # Load and preprocess
        img = Image.open(img_path).convert("RGB")
        orig_size = img.size  # (w, h)
        img_resized = img.resize(IMG_SIZE)
        arr = np.array(img_resized, dtype=np.float32) / 255.0
        arr = np.expand_dims(arr, axis=0)

        # Predict (no TTA, single forward pass for analysis)
        pred = float(model.predict(arr, verbose=0)[0][0])
        pred_label = 1 if pred >= 0.5 else 0

        # Image statistics
        gray = img.convert("L")
        stat = ImageStat.Stat(gray)
        mean_intensity = stat.mean[0]
        std_intensity = stat.var[0] ** 0.5
        file_size_kb = img_path.stat().st_size / 1024.0

        results.append({
            "path": str(img_path),
            "filename": img_path.name,
            "source_class": cls,
            "true_label": true_label,
            "pred_prob": pred,
            "pred_label": pred_label,
            "correct": true_label == pred_label,
            "orig_width": orig_size[0],
            "orig_height": orig_size[1],
            "orig_pixels": orig_size[0] * orig_size[1],
            "mean_intensity": mean_intensity,
            "std_intensity": std_intensity,
            "file_size_kb": file_size_kb,
        })

print(f"Total test images: {len(results)}")

# ============================================================================
# 4. Separate into groups
# ============================================================================
correct_covid = [r for r in results if r["true_label"] == 1 and r["correct"]]
false_negatives = [r for r in results if r["true_label"] == 1 and not r["correct"]]
correct_non = [r for r in results if r["true_label"] == 0 and r["correct"]]
false_positives = [r for r in results if r["true_label"] == 0 and not r["correct"]]

print(f"\nCorrect COVID:    {len(correct_covid)}")
print(f"False Negatives:  {len(false_negatives)}  <-- missed COVID cases")
print(f"Correct non-COVID:{len(correct_non)}")
print(f"False Positives:  {len(false_positives)}")

# ============================================================================
# 5. Detailed false negative analysis
# ============================================================================
print("\n" + "=" * 70)
print("FALSE NEGATIVE ANALYSIS")
print("=" * 70)

if false_negatives:
    print(f"\n{'Filename':<25} {'Prob':>7} {'OrigSize':>12} {'MeanInt':>8} {'StdInt':>8} {'FileKB':>7}")
    print("-" * 70)
    probs = []
    for fn in sorted(false_negatives, key=lambda x: x["pred_prob"]):
        print(
            "{0:<25} {1:7.4f} {2:>12} {3:8.1f} {4:8.1f} {5:7.1f}".format(
                fn["filename"][:25],
                fn["pred_prob"],
                "{0}x{1}".format(fn["orig_width"], fn["orig_height"]),
                fn["mean_intensity"],
                fn["std_intensity"],
                fn["file_size_kb"],
            )
        )
        probs.append(fn["pred_prob"])

    # Compare FN vs correct COVID statistics
    print("\n--- Group comparison ---")
    for group_name, group in [("Correct COVID", correct_covid), ("False Negatives", false_negatives)]:
        if not group:
            continue
        probs_g = [r["pred_prob"] for r in group]
        orig_px = [r["orig_pixels"] for r in group]
        means = [r["mean_intensity"] for r in group]
        stds = [r["std_intensity"] for r in group]
        sizes = [r["file_size_kb"] for r in group]
        print(f"\n  {group_name} (n={len(group)}):")
        print(f"    Pred prob:     {np.mean(probs_g):.4f} +- {np.std(probs_g):.4f}  [min={min(probs_g):.4f}, max={max(probs_g):.4f}]")
        print(f"    Orig megapixel:{np.mean(orig_px)/1e6:.2f} +- {np.std(orig_px)/1e6:.2f}")
        print(f"    Mean intensity:{np.mean(means):.1f} +- {np.std(means):.1f}")
        print(f"    Std intensity: {np.mean(stds):.1f} +- {np.std(stds):.1f}")
        print(f"    File size KB:  {np.mean(sizes):.1f} +- {np.std(sizes):.1f}")

    # Confidence histogram
    print("\n--- Prediction confidence distribution ---")
    for label, color, group in [("Correct COVID", "green", correct_covid), ("False Negatives", "red", false_negatives)]:
        bins = np.linspace(0, 1, 21)
        hist, _ = np.histogram([r["pred_prob"] for r in group], bins=bins)
        print(f"  {label}: {hist}")

# ============================================================================
# 6. Visualization
# ============================================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
fig.suptitle("Error Analysis: Prediction Confidence Distribution", fontsize=13, fontweight="bold")

# Plot 1: Confidence histogram for COVID images
ax = axes[0]
if correct_covid:
    ax.hist([r["pred_prob"] for r in correct_covid], bins=20, alpha=0.6, color="green", label="Correct COVID")
if false_negatives:
    ax.hist([r["pred_prob"] for r in false_negatives], bins=20, alpha=0.8, color="red", label="False Negatives")
ax.axvline(0.5, color="black", linestyle="--", linewidth=1)
ax.set_xlabel("Prediction probability"); ax.set_ylabel("Count")
ax.set_title("COVID-19 test images"); ax.legend(); ax.grid(alpha=0.3)

# Plot 2: Confidence vs original resolution
ax = axes[1]
if correct_covid:
    ax.scatter(
        [r["orig_pixels"] / 1e6 for r in correct_covid],
        [r["pred_prob"] for r in correct_covid],
        c="green", alpha=0.5, s=20, label="Correct",
    )
if false_negatives:
    ax.scatter(
        [r["orig_pixels"] / 1e6 for r in false_negatives],
        [r["pred_prob"] for r in false_negatives],
        c="red", alpha=0.9, s=40, label="False Negative", edgecolors="black", linewidths=0.5,
    )
ax.axhline(0.5, color="black", linestyle="--", linewidth=1)
ax.set_xlabel("Original image size (megapixels)"); ax.set_ylabel("Prediction probability")
ax.set_title("Confidence vs Image Resolution"); ax.legend(); ax.grid(alpha=0.3)

# Plot 3: Confidence vs mean intensity
ax = axes[2]
if correct_covid:
    ax.scatter(
        [r["mean_intensity"] for r in correct_covid],
        [r["pred_prob"] for r in correct_covid],
        c="green", alpha=0.5, s=20, label="Correct",
    )
if false_negatives:
    ax.scatter(
        [r["mean_intensity"] for r in false_negatives],
        [r["pred_prob"] for r in false_negatives],
        c="red", alpha=0.9, s=40, label="False Negative", edgecolors="black", linewidths=0.5,
    )
ax.axhline(0.5, color="black", linestyle="--", linewidth=1)
ax.set_xlabel("Mean pixel intensity (0-255)"); ax.set_ylabel("Prediction probability")
ax.set_title("Confidence vs Image Brightness"); ax.legend(); ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(str(OUTPUT_DIR / "error_analysis.png"), dpi=120, bbox_inches="tight")
print(f"\nFigure saved: {OUTPUT_DIR / 'error_analysis.png'}")

# ============================================================================
# 7. Summary
# ============================================================================
print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
tp = len(correct_covid)
fn = len(false_negatives)
tn = len(correct_non)
fp = len(false_positives)
total = tp + fn + tn + fp

print(f"Total test images: {total}")
print(f"Accuracy: {(tp+tn)/total*100:.2f}%")
print(f"COVID recall: {tp/(tp+fn)*100:.2f}%  ({tp}/{tp+fn})")
print(f"COVID precision: {tp/(tp+fp)*100:.2f}%" if (tp+fp) > 0 else "COVID precision: N/A")

print(f"\nMain error sources:")
print(f"  False Negatives (missed COVID): {fn} images")
if fn > 0 and correct_covid:
    fn_mean_prob = np.mean([r["pred_prob"] for r in false_negatives])
    corr_mean_prob = np.mean([r["pred_prob"] for r in correct_covid])
    print(f"    Mean confidence of FN: {fn_mean_prob:.4f} vs correct COVID: {corr_mean_prob:.4f}")
    print(f"    Gap: {corr_mean_prob - fn_mean_prob:.4f}")

    # Check resolution correlation
    fn_px = np.mean([r["orig_pixels"] for r in false_negatives])
    corr_px = np.mean([r["orig_pixels"] for r in correct_covid])
    print(f"    Mean resolution FN: {fn_px/1e6:.2f}MP vs correct: {corr_px/1e6:.2f}MP")

    # Check intensity correlation
    fn_int = np.mean([r["mean_intensity"] for r in false_negatives])
    corr_int = np.mean([r["mean_intensity"] for r in correct_covid])
    print(f"    Mean intensity  FN: {fn_int:.1f} vs correct: {corr_int:.1f}")

    # How many FN are borderline (pred in [0.3, 0.5))
    borderline = [r for r in false_negatives if r["pred_prob"] >= 0.3]
    print(f"    Borderline FN (prob 0.3-0.5): {len(borderline)}/{fn}")

    # How many FN have very low confidence
    confident_wrong = [r for r in false_negatives if r["pred_prob"] < 0.1]
    print(f"    Confidently wrong (prob < 0.1): {len(confident_wrong)}/{fn}")
