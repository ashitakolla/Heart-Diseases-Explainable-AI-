import pandas as pd
import joblib
from lime.lime_tabular import LimeTabularExplainer
import numpy as np
import warnings

# Suppress sklearn warnings about feature names
warnings.filterwarnings("ignore", category=UserWarning)

# 1. Load trained artifacts
model = joblib.load('logistic_model.joblib')
scaler = joblib.load('scaler.joblib')
X_train = pd.read_csv('X_train.csv')
X_test = pd.read_csv('X_test.csv')

# 2. Setup instances
idx = 5
original_instance = X_test.iloc[idx].copy()
perturbed_instance = X_test.iloc[idx].copy()

# 3. Perturb 'oldpeak' by +0.3
perturbed_instance['oldpeak'] += 0.3

def predict_fn(data):
    return model.predict_proba(scaler.transform(data))

# 4. Initialize Explainer
explainer = LimeTabularExplainer(
    training_data=np.array(X_train),
    feature_names=X_train.columns.tolist(),
    class_names=['No Disease', 'Heart Disease'],
    mode='classification',
    random_state=42
)

# 5. Generate Explanations
num_features = len(X_train.columns)
exp_orig = explainer.explain_instance(original_instance.values, predict_fn, num_features=num_features)
exp_pert = explainer.explain_instance(perturbed_instance.values, predict_fn, num_features=num_features)

# Helper for predictions
def get_info(inst):
    p = predict_fn(inst.values.reshape(1, -1))[0]
    label = np.argmax(p)
    return label, p[label], "Heart Disease" if label == 1 else "No Disease"

# 6. Report Comparison
print(f"--- Comparison: Oldpeak Perturbation (+0.3) ---")
o_lab, o_prob, o_name = get_info(original_instance)
p_lab, p_prob, p_name = get_info(perturbed_instance)

print(f"{'Feature':<20} | {'Original':<15} | {'Perturbed':<15}")
print("-" * 55)
print(f"{'oldpeak':<20} | {original_instance['oldpeak']:<15.2f} | {perturbed_instance['oldpeak']:<15.2f}")
print(f"{'Prediction':<20} | {o_name:<15} | {p_name:<15}")
print(f"{'Probability':<20} | {o_prob:<15.4f} | {p_prob:<15.4f}")

orig_list = exp_orig.as_list()
pert_list = exp_pert.as_list()

def find_feature(alist, name):
    for i, (f, w) in enumerate(alist):
        if name in f:
            return i + 1, f, w
    return None, None, None

o_rank, o_feat, o_weight = find_feature(orig_list, 'oldpeak')
p_rank, p_feat, p_weight = find_feature(pert_list, 'oldpeak')

print("\n--- Feature Ranking Comparison (Top 10) ---")
print(f"{'Rank':<5} | {'Original Feature':<30} | {'Perturbed Feature':<30}")
print("-" * 75)
for i in range(10):
    o_f = orig_list[i][0]
    p_f = pert_list[i][0]
    print(f"{i+1:<5} | {o_f:<30} | {p_f:<30}")

print("\n--- Detailed 'oldpeak' Influence Analysis ---")
if o_rank and p_rank:
    print(f"Original:  Rank {o_rank}, Condition '{o_feat}', Weight {o_weight:+.6f}")
    print(f"Perturbed: Rank {p_rank}, Condition '{p_feat}', Weight {p_weight:+.6f}")
    print(f"Change in Weight: {p_weight - o_weight:+.6f}")
    
    if p_rank < o_rank:
        print(f"Ranking SHIFT: oldpeak moved UP from {o_rank} to {p_rank}")
    elif p_rank > o_rank:
        print(f"Ranking SHIFT: oldpeak moved DOWN from {o_rank} to {p_rank}")
    else:
        print("Ranking remained stable at pos 10.")
else:
    print("Feature info for 'oldpeak' not found in full list.")
