import pandas as pd
import joblib
from lime.lime_tabular import LimeTabularExplainer
import numpy as np
import warnings

# Suppress sklearn warnings
warnings.filterwarnings("ignore", category=UserWarning)

# 1. Load trained artifacts
model = joblib.load('logistic_model.joblib')
scaler = joblib.load('scaler.joblib')
X_train = pd.read_csv('X_train.csv')
X_test = pd.read_csv('X_test.csv')

# 2. Setup instances (original vs oldpeak +0.3 perturbation)
idx = 5
original_instance = X_test.iloc[idx].copy()
perturbed_instance = X_test.iloc[idx].copy()
perturbed_instance['oldpeak'] += 0.3

def predict_fn(data):
    return model.predict_proba(scaler.transform(data))

# 3. Initialize Explainer and generate explanations
explainer = LimeTabularExplainer(
    training_data=np.array(X_train),
    feature_names=X_train.columns.tolist(),
    class_names=['No Disease', 'Heart Disease'],
    mode='classification',
    random_state=42
)

# Use num_features=len(X_train.columns) to ensure we have all for sorting if needed, 
# although LIME's as_list() usually returns them sorted by absolute weight.
exp_orig = explainer.explain_instance(original_instance.values, predict_fn, num_features=14)
exp_pert = explainer.explain_instance(perturbed_instance.values, predict_fn, num_features=14)

def analyze_divergence(exp1, exp2, top_k=5):
    # Extract lists of (feature_condition, weight)
    list1 = exp1.as_list()[:top_k]
    list2 = exp2.as_list()[:top_k]
    
    # Extract feature names (conditions)
    features1 = [item[0] for item in list1]
    features2 = [item[0] for item in list2]
    
    print(f"--- Top {top_k} Features: Original Instance ---")
    for i, (feat, weight) in enumerate(list1):
        print(f"{i+1}. {feat:30} | Weight: {weight:.4f}")
        
    print(f"\n--- Top {top_k} Features: Perturbed Instance ---")
    for i, (feat, weight) in enumerate(list2):
        print(f"{i+1}. {feat:30} | Weight: {weight:.4f}")
        
    # Overlap Calculation
    overlap = set(features1).intersection(set(features2))
    overlap_count = len(overlap)
    
    # Rank Consistency
    # A simple measure: is features1 list identical to features2?
    rank_changed = (features1 != features2)
    
    print("\n--- Divergence Quantitative Analysis ---")
    print(f"Number of overlapping features in top {top_k}: {overlap_count} / {top_k}")
    print(f"Ranking order changed: {'Yes' if rank_changed else 'No'}")
    
    # Conclusion
    if not rank_changed:
        print("\nCONCLUSION: Local Stability. No explanation divergence occurred in top feature set.")
    elif overlap_count == top_k:
        print("\nCONCLUSION: Mild Divergence. The same top features were identified, but their relative importance swapped.")
    else:
        print(f"\nCONCLUSION: Explanation Divergence Detected! {top_k - overlap_count} features in the top {top_k} were replaced.")

# 4. Run the analysis
analyze_divergence(exp_orig, exp_pert, top_k=5)
