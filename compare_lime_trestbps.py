import pandas as pd
import joblib
from lime.lime_tabular import LimeTabularExplainer
import numpy as np
import warnings

# Suppress sklearn warnings about feature names
warnings.filterwarnings("ignore", category=UserWarning)

# 1. Load the same trained model, scaler, and datasets
model = joblib.load('logistic_model.joblib')
scaler = joblib.load('scaler.joblib')
X_train = pd.read_csv('X_train.csv')
X_test = pd.read_csv('X_test.csv')

# 2. Select test instance index 5 and create a copy
idx = 5
original_instance = X_test.iloc[idx].copy()
perturbed_instance = X_test.iloc[idx].copy()

# 3. Apply a small perturbation to 'trestbps' (increase by +2)
perturbed_instance['trestbps'] += 2

# Define the prediction function for LIME
def predict_fn(data):
    scaled_data = scaler.transform(data)
    return model.predict_proba(scaled_data)

# 4. Initialize LimeTabularExplainer
explainer = LimeTabularExplainer(
    training_data=np.array(X_train),
    feature_names=X_train.columns.tolist(),
    class_names=['No Disease', 'Heart Disease'],
    mode='classification',
    random_state=42 # Fixed seed for reproducibility
)

# 5. Generate LIME explanations for both (use all features to find trestbps)
num_all_features = len(X_train.columns)
exp_original = explainer.explain_instance(
    data_row=original_instance.values,
    predict_fn=predict_fn,
    num_features=num_all_features
)

exp_perturbed = explainer.explain_instance(
    data_row=perturbed_instance.values,
    predict_fn=predict_fn,
    num_features=num_all_features
)

# Function to extract and format prediction details
def get_pred_info(instance):
    probs = predict_fn(instance.values.reshape(1, -1))
    pred_label = np.argmax(probs)
    prob_val = probs[0][pred_label]
    class_name = 'Heart Disease' if pred_label == 1 else 'No Disease'
    return pred_label, class_name, prob_val

# 6. Print Comparison
print("--- Comparison of Original vs Perturbed Instance (trestbps +2) ---")
o_label, o_name, o_prob = get_pred_info(original_instance)
p_label, p_name, p_prob = get_pred_info(perturbed_instance)

print(f"{'Metric':<25} | {'Original':<20} | {'Perturbed':<20}")
print("-" * 70)
print(f"{'trestbps value':<25} | {original_instance['trestbps']:<20} | {perturbed_instance['trestbps']:<20}")
print(f"{'Prediction':<25} | {o_name:<20} | {p_name:<20}")
print(f"{'Probability':<25} | {o_prob:.4f} {'':<14} | {p_prob:.4f}")

# Get the list of features for display (show top 5 for brevity)
print("\n--- Original LIME Explanation (Top 5) ---")
for feature, weight in exp_original.as_list()[:5]:
    print(f"{feature:30} | Weight: {weight:8.4f}")

print("\n--- Perturbed LIME Explanation (Top 5) ---")
for feature, weight in exp_perturbed.as_list()[:5]:
    print(f"{feature:30} | Weight: {weight:8.4f}")

# Analysis of 'trestbps' weight change
# Search through the full list of weights
orig_t_entry = [ (f, w) for f, w in exp_original.as_list() if 'trestbps' in f]
pert_t_entry = [ (f, w) for f, w in exp_perturbed.as_list() if 'trestbps' in f]

print("\n--- Analysis of 'trestbps' Explanation Change ---")
if orig_t_entry and pert_t_entry:
    f_o, w_o = orig_t_entry[0]
    f_p, w_p = pert_t_entry[0]
    print(f"Original:  {f_o:<25} | Weight: {w_o:+.6f}")
    print(f"Perturbed: {f_p:<25} | Weight: {w_p:+.6f}")
    print(f"Change in weight:                            {w_p - w_o:+.6f}")
else:
    print("'trestbps' was not found in the explanations.")
