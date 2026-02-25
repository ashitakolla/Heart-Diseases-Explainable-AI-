import pandas as pd
import joblib
import shap
import numpy as np
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

# 1. Load trained artifacts
model = joblib.load('logistic_model.joblib')
scaler = joblib.load('scaler.joblib')
X_train = pd.read_csv('X_train.csv')
X_test = pd.read_csv('X_test.csv')

# 2. Setup instances (original vs oldpeak +0.3 perturbation)
idx = 5
original_instance = X_test.iloc[idx:idx+1].copy()
perturbed_instance = X_test.iloc[idx:idx+1].copy()
perturbed_instance['oldpeak'] += 0.3

# Since the model was trained on scaled data, we need a wrapper or use the scaled data
# For LinearExplainer, we should pass the scaled training data and the scaled test instance
X_train_scaled = scaler.transform(X_train)
X_test_orig_scaled = scaler.transform(original_instance)
X_test_pert_scaled = scaler.transform(perturbed_instance)

# 3. Initialize SHAP LinearExplainer
# We pass the model and the background data (scaled)
explainer = shap.LinearExplainer(model, X_train_scaled)

# 4. Generate SHAP values for both instances
shap_values_orig = explainer.shap_values(X_test_orig_scaled)
shap_values_pert = explainer.shap_values(X_test_pert_scaled)

# SHAP values for binary classification might be a single array or a list [shap_0, shap_1]
# For sklearn LogisticRegression, it's typically just the value for the positive class (or a 1D array)
if isinstance(shap_values_orig, list):
    s_orig = shap_values_orig[0].flatten() # Take first class or relevant one
    s_pert = shap_values_pert[0].flatten()
else:
    s_orig = shap_values_orig.flatten()
    s_pert = shap_values_pert.flatten()

feature_names = X_train.columns.tolist()

def get_top_k(shap_vals, k=5):
    # Absolute weights for ranking
    indices = np.argsort(np.abs(shap_vals))[::-1][:k]
    return [(feature_names[i], shap_vals[i]) for i in indices]

top5_orig = get_top_k(s_orig)
top5_pert = get_top_k(s_pert)

print(f"--- Top 5 Features: Original Instance (SHAP) ---")
for i, (feat, val) in enumerate(top5_orig):
    print(f"{i+1}. {feat:25} | SHAP Value: {val:+.4f}")

print(f"\n--- Top 5 Features: Perturbed Instance (SHAP) ---")
for i, (feat, val) in enumerate(top5_pert):
    print(f"{i+1}. {feat:25} | SHAP Value: {val:+.4f}")

# Overlap and Ranking Analysis
feats_orig = [f for f, _ in top5_orig]
feats_pert = [f for f, _ in top5_pert]

overlap = set(feats_orig).intersection(set(feats_pert))
rank_changed = (feats_orig != feats_pert)

# 5. Quantification of shifts
# Find oldpeak shift
oldpeak_idx = feature_names.index('oldpeak')
v_orig = s_orig[oldpeak_idx]
v_pert = s_pert[oldpeak_idx]

print("\n--- SHAP Divergence Analysis ---")
print(f"Number of overlapping features in top 5: {len(overlap)} / 5")
print(f"Ranking order changed: {'Yes' if rank_changed else 'No'}")
print(f"Oldpeak SHAP Value Shift: {v_orig:+.4f} -> {v_pert:+.4f} (Change: {v_pert - v_orig:+.4f})")

# 6. Conclusion compare to LIME (LIME previously showed rank swap at pos 3 & 4)
print("\n--- Performance Comparison (SHAP vs LIME) ---")
if not rank_changed:
    print("CONCLUSION: SHAP exhibited GREATER stability than LIME. The ranking remained identical despite the perturbation.")
else:
    print("CONCLUSION: SHAP exhibited similar or less stability compared to LIME as a rank swap or change occurred.")
