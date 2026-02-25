import pandas as pd
import joblib
import shap
import numpy as np
from lime.lime_tabular import LimeTabularExplainer
import warnings
from sklearn.metrics import accuracy_score

# Suppress warnings
warnings.filterwarnings("ignore")

# 1. Load trained artifacts
model = joblib.load('logistic_model.joblib')
scaler = joblib.load('scaler.joblib')
X_train = pd.read_csv('X_train.csv')
X_test = pd.read_csv('X_test.csv')
y_test = pd.read_csv('y_test.csv').values.flatten()

# 2. Select 10 correctly classified patient instances
X_test_scaled = scaler.transform(X_test)
y_pred = model.predict(X_test_scaled)
correct_indices = np.where(y_pred == y_test)[0][:10]

print(f"Selected {len(correct_indices)} correctly classified patients for cohort study.")

# 3. Setup Explainers
# LIME
explainer_lime = LimeTabularExplainer(
    training_data=np.array(X_train),
    feature_names=X_train.columns.tolist(),
    class_names=['No Disease', 'Heart Disease'],
    mode='classification',
    random_state=42
)

# SHAP
X_train_scaled = scaler.transform(X_train)
explainer_shap = shap.LinearExplainer(model, X_train_scaled)

def predict_fn(data):
    return model.predict_proba(scaler.transform(data))

# 4. Cohort Study Loop
results = []
feature_names = X_train.columns.tolist()

for idx in correct_indices:
    orig_row = X_test.iloc[idx].copy()
    pert_row = orig_row.copy()
    pert_row['oldpeak'] += 0.3
    
    # --- LIME Analysis ---
    exp_lime_orig = explainer_lime.explain_instance(orig_row.values, predict_fn, num_features=14)
    exp_lime_pert = explainer_lime.explain_instance(pert_row.values, predict_fn, num_features=14)
    
    lime_list1 = exp_lime_orig.as_list()[:5]
    lime_list2 = exp_lime_pert.as_list()[:5]
    
    lime_feats1 = [f for f, w in lime_list1]
    lime_feats2 = [f for f, w in lime_list2]
    
    lime_overlap = len(set(lime_feats1).intersection(set(lime_feats2)))
    lime_rank_stable = (lime_feats1 == lime_feats2)
    
    # Divergence (sum of absolute diff in weights for all features)
    # LIME weights are often scaled differently, so we use indices for full 14-feature weight map
    lime_w1 = {f: w for f, w in exp_lime_orig.as_list()}
    lime_w2 = {f: w for f, w in exp_lime_pert.as_list()}
    common_feat_strs = set(lime_w1.keys()).union(set(lime_w2.keys()))
    lime_divergence = np.sum([abs(lime_w1.get(f, 0) - lime_w2.get(f, 0)) for f in common_feat_strs])
    
    # --- SHAP Analysis ---
    orig_scaled = scaler.transform(orig_row.values.reshape(1, -1))
    pert_scaled = scaler.transform(pert_row.values.reshape(1, -1))
    
    shap_v1 = explainer_shap.shap_values(orig_scaled).flatten()
    shap_v2 = explainer_shap.shap_values(pert_scaled).flatten()
    
    # Handle list-based shap values (for some versions)
    if isinstance(shap_v1, list): shap_v1 = shap_v1[0].flatten()
    if isinstance(shap_v2, list): shap_v2 = shap_v2[0].flatten()

    def get_top5(vals):
        idx_top = np.argsort(np.abs(vals))[::-1][:5]
        return [feature_names[i] for i in idx_top]
    
    shap_feats1 = get_top5(shap_v1)
    shap_feats2 = get_top5(shap_v2)
    
    shap_overlap = len(set(shap_feats1).intersection(set(shap_feats2)))
    shap_rank_stable = (shap_feats1 == shap_feats2)
    shap_divergence = np.sum(np.abs(shap_v1 - shap_v2))
    
    results.append({
        'patient_idx': idx,
        'lime_overlap': lime_overlap,
        'lime_rank_stable': lime_rank_stable,
        'lime_divergence': lime_divergence,
        'shap_overlap': shap_overlap,
        'shap_rank_stable': shap_rank_stable,
        'shap_divergence': shap_divergence
    })

# 5. Aggregate Results
df_res = pd.DataFrame(results)

print("\n--- Cohort-Level Stability Comparison (Average over 10 Patients) ---")
print(f"{'Metric':<30} | {'LIME':<15} | {'SHAP':<15}")
print("-" * 66)
print(f"{'Top-5 Feature Overlap (%)':<30} | {df_res['lime_overlap'].mean()*20:<15.2f} | {df_res['shap_overlap'].mean()*20:<15.2f}")
print(f"{'Rank Consistency Score (%)':<30} | {df_res['lime_rank_stable'].mean()*100:<15.2f} | {df_res['shap_rank_stable'].mean()*100:<15.2f}")
print(f"{'Avg Absolute Divergence':<30} | {df_res['lime_divergence'].mean():<15.4f} | {df_res['shap_divergence'].mean():<15.4f}")

# Final Comparison
print("\n--- Final Aggregate Analysis ---")
if df_res['shap_rank_stable'].mean() > df_res['lime_rank_stable'].mean():
    print("CONCLUSION: SHAP is more consistently stable across the cohort.")
elif df_res['shap_rank_stable'].mean() == df_res['lime_rank_stable'].mean():
    print("CONCLUSION: Both explainers showed equal stability in ranking.")
else:
    print("CONCLUSION: LIME is more consistently stable across the cohort.")

print(f"\nSHAP perfectly preserved rankings in {df_res['shap_rank_stable'].sum()} / 10 patients.")
print(f"LIME perfectly preserved rankings in {df_res['lime_rank_stable'].sum()} / 10 patients.")
