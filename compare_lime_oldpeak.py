import pandas as pd
import joblib
from lime.lime_tabular import LimeTabularExplainer
import numpy as np
import warnings

# Suppress sklearn warnings about feature names
warnings.filterwarnings("ignore", category=UserWarning)

# 1. Load context
model = joblib.load('logistic_model.joblib')
scaler = joblib.load('scaler.joblib')
X_train = pd.read_csv('X_train.csv')
X_test = pd.read_csv('X_test.csv')

# 2. Setup instances
idx = 5
original_instance = X_test.iloc[idx].copy()
perturbed_instance = X_test.iloc[idx].copy()

# 3. Perturb 'oldpeak' by +0.1
perturbed_instance['oldpeak'] += 0.1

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

# 5. Generate Explanations (request all features for ranking analysis)
num_features = len(X_train.columns)
exp_orig = explainer.explain_instance(original_instance.values, predict_fn, num_features=num_features)
exp_pert = explainer.explain_instance(perturbed_instance.values, predict_fn, num_features=num_features)

# Helper for predictions
def get_info(inst):
    p = predict_fn(inst.values.reshape(1, -1))[0]
    label = np.argmax(p)
    return label, p[label], "Heart Disease" if label == 1 else "No Disease"

# 6. Report
print(f"--- Comparison: Oldpeak Perturbation (+0.1) ---")
o_lab, o_prob, o_name = get_info(original_instance)
p_lab, p_prob, p_name = get_info(perturbed_instance)

print(f"{'Feature':<20} | {'Original':<15} | {'Perturbed':<15}")
print("-" * 55)
print(f"{'oldpeak':<20} | {original_instance['oldpeak']:<15.2f} | {perturbed_instance['oldpeak']:<15.2f}")
print(f"{'Prediction':<20} | {o_name:<15} | {p_name:<15}")
print(f"{'Probability':<20} | {o_prob:<15.4f} | {p_prob:<15.4f}")

# Extract oldpeak data
orig_list = exp_orig.as_list()
pert_list = exp_pert.as_list()

def find_feature(alist, name):
    for i, (f, w) in enumerate(alist):
        if name in f:
            return i + 1, f, w
    return None, None, None

o_rank, o_feat, o_weight = find_feature(orig_list, 'oldpeak')
p_rank, p_feat, p_weight = find_feature(pert_list, 'oldpeak')

print("\n--- Feature Ranking Comparison (Top 5) ---")
print(f"{'Rank':<5} | {'Original Feature':<25} | {'Perturbed Feature':<25}")
print("-" * 65)
for i in range(5):
    print(f"{i+1:<5} | {orig_list[i][0]:<25} | {pert_list[i][0]:<25}")

print("\n--- Detailed 'oldpeak' Impact ---")
if o_rank and p_rank:
    print(f"Original:  Rank {o_rank}, Condition '{o_feat}', Weight {o_weight:+.6f}")
    print(f"Perturbed: Rank {p_rank}, Condition '{p_feat}', Weight {p_weight:+.6f}")
    print(f"Change in Weight: {p_weight - o_weight:+.6f}")
    if p_rank < o_rank:
        print(f"Ranking Improved: oldpeak became more important (moved up {o_rank - p_rank} spots)")
    elif p_rank > o_rank:
        print(f"Ranking Decreased: oldpeak became less important (moved down {p_rank - o_rank} spots)")
    else:
        print("Ranking remained the same.")
else:
    print("Feature info not found.")
