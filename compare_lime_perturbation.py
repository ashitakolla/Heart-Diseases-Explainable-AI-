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

# 3. Apply a small perturbation to ONE numerical feature (increase 'chol' by +2)
perturbed_instance['chol'] += 2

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

# 5. Generate LIME explanations for both
exp_original = explainer.explain_instance(
    data_row=original_instance.values,
    predict_fn=predict_fn,
    num_features=10
)

exp_perturbed = explainer.explain_instance(
    data_row=perturbed_instance.values,
    predict_fn=predict_fn,
    num_features=10
)

# Function to print prediction details
def print_pred(name, instance):
    probs = predict_fn(instance.values.reshape(1, -1))
    pred_label = np.argmax(probs)
    prob_val = probs[0][pred_label]
    class_name = 'Heart Disease' if pred_label == 1 else 'No Disease'
    print(f"{name} Prediction: {pred_label} ({class_name}) | Probability: {prob_val:.4f}")

# 6. Print Results
print("--- Comparison of Original vs Perturbed Instance ---")
print_pred("Original ", original_instance)
print_pred("Perturbed", perturbed_instance)
print(f"Cholesterol: Original={original_instance['chol']} -> Perturbed={perturbed_instance['chol']}")

print("\n--- Original LIME Explanation ---")
for feature, weight in exp_original.as_list():
    print(f"{feature:30} | Weight: {weight:8.4f}")

print("\n--- Perturbed LIME Explanation ---")
for feature, weight in exp_perturbed.as_list():
    print(f"{feature:30} | Weight: {weight:8.4f}")

# Check for differences in feature weights for 'chol'
original_chol_weight = next((w for f, w in exp_original.as_list() if 'chol' in f), None)
perturbed_chol_weight = next((w for f, w in exp_perturbed.as_list() if 'chol' in f), None)

print("\n--- Analysis of Explanation Change ---")
if original_chol_weight is not None and perturbed_chol_weight is not None:
    diff = perturbed_chol_weight - original_chol_weight
    print(f"Change in 'chol' weight: {diff:.6f}")
else:
    print("One or both explanations did not include 'chol' in the top features.")
