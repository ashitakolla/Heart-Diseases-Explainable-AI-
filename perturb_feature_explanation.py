import pandas as pd
import joblib
import numpy as np
import shap
import lime.lime_tabular
import argparse
import warnings
import json
import os

# Suppress warnings
warnings.filterwarnings("ignore")

def load_artifacts():
    """Load model, scaler, and datasets."""
    print("Loading artifacts...")
    try:
        model = joblib.load('logistic_model.joblib')
        scaler = joblib.load('scaler.joblib')
        X_train = pd.read_csv('X_train.csv')
        X_test = pd.read_csv('X_test.csv')
        return model, scaler, X_train, X_test
    except FileNotFoundError as e:
        print(f"Error loading artifacts: {e}")
        exit(1)

def get_prediction_info(model, scaler, instance, feature_names):
    """Get prediction class, probability, and label."""
    # Reshape for single prediction
    data_scaled = scaler.transform(instance.values.reshape(1, -1))
    prob = model.predict_proba(data_scaled)[0]
    pred_label = np.argmax(prob)
    pred_class = "Heart Disease" if pred_label == 1 else "No Disease"
    return pred_label, prob[pred_label], pred_class

def run_lime(model, scaler, X_train, instance, num_features):
    """Run LIME explanation."""
    explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=np.array(X_train),
        feature_names=X_train.columns.tolist(),
        class_names=['No Disease', 'Heart Disease'],
        mode='classification',
        random_state=42
    )
    
    predict_fn = lambda x: model.predict_proba(scaler.transform(x))
    exp = explainer.explain_instance(instance.values, predict_fn, num_features=num_features)
    return exp.as_list()

def run_shap(model, scaler, X_train, instance):
    """Run SHAP explanation using LinearExplainer."""
    # Scale background and instance
    X_train_scaled = scaler.transform(X_train)
    instance_scaled = scaler.transform(instance.values.reshape(1, -1))
    
    explainer = shap.LinearExplainer(model, X_train_scaled, feature_perturbation="interventional")
    shap_values = explainer.shap_values(instance_scaled)
    
    # Handle list vs array output from SHAP
    if isinstance(shap_values, list):
        # usually [class_0_values, class_1_values]
        # We'll take the values corresponding to the predicted class or just the positive class?
        # compare_shap_stability.py takes idx 0 which might be 'No Disease'? 
        # Actually logistic regression shap_values usually returns just the coefficients*features.
        # Let's check the shape. If it's a list, it usually means [N, M] per class.
        # But for binary logistic in shap, it sometimes returns just one array.
        # The existing script uses shap_values[0] flattened. Let's assume that's the convention used.
        # Wait, if exp returned is (1, F), then flatten gives F.
        vals = shap_values[0].flatten() 
    else:
        vals = shap_values.flatten()
        
    return vals

def extract_top_k_lime(exp_list, k=5):
    """Extract top k features from LIME list."""
    # exp_list is list of (feature_condition, weight)
    # We want just the feature name if possible, but LIME gives conditions like "oldpeak > 2.0"
    # The existing script comparison finds specific feature mentions.
    return exp_list[:k]

def extract_top_k_shap(shap_vals, feature_names, k=5):
    """Extract top k features from SHAP values."""
    # Sort by absolute value
    indices = np.argsort(np.abs(shap_vals))[::-1][:k]
    return [(feature_names[i], shap_vals[i]) for i in indices]

def main():
    parser = argparse.ArgumentParser(description="Perturb a feature and compare LIME/SHAP explanations.")
    parser.add_argument("--feature", type=str, required=True, help="Feature to perturb")
    parser.add_argument("--value", type=float, required=True, help="Perturbation value (additive)")
    parser.add_argument("--instance_idx", type=int, default=5, help="Index of the instance in X_test to explain")
    parser.add_argument("--top_k", type=int, default=5, help="Number of top features to analyze")
    parser.add_argument("--output", type=str, default="perturbation_results.json", help="Output file for results")
    
    args = parser.parse_args()
    
    feature_name = args.feature
    perturbation_val = args.value
    idx = args.instance_idx
    k = args.top_k
    
    # 1. Load Data
    model, scaler, X_train, X_test = load_artifacts()
    feature_names = X_train.columns.tolist()
    
    if feature_name not in feature_names:
        print(f"Error: Feature '{feature_name}' not found in dataset.")
        print(f"Available features: {feature_names}")
        exit(1)
        
    # 2. Setup Instances
    print(f"Setting up instance {idx}...")
    original_instance = X_test.iloc[idx].copy()
    perturbed_instance = original_instance.copy()
    
    original_val = original_instance[feature_name]
    perturbed_instance[feature_name] += perturbation_val
    new_val = perturbed_instance[feature_name]
    
    print(f"Perturbing '{feature_name}': {original_val:.4f} -> {new_val:.4f} (Delta: {perturbation_val:+})")
    
    # 3. Predictions
    orig_pred, orig_prob, orig_class = get_prediction_info(model, scaler, original_instance, feature_names)
    pert_pred, pert_prob, pert_class = get_prediction_info(model, scaler, perturbed_instance, feature_names)
    
    print("\n--- Model Predictions ---")
    print(f"Original:  {orig_class} ({orig_prob:.4f})")
    print(f"Perturbed: {pert_class} ({pert_prob:.4f})")
    
    # 4. Run LIME
    print("\nRunning LIME explanations...")
    lime_orig = run_lime(model, scaler, X_train, original_instance, len(feature_names))
    lime_pert = run_lime(model, scaler, X_train, perturbed_instance, len(feature_names))
    
    # 5. Run SHAP
    print("Running SHAP explanations...")
    shap_orig_vals = run_shap(model, scaler, X_train, original_instance)
    shap_pert_vals = run_shap(model, scaler, X_train, perturbed_instance)
    
    # 6. Extract Top-K
    lime_top_orig = extract_top_k_lime(lime_orig, k)
    lime_top_pert = extract_top_k_lime(lime_pert, k)
    
    shap_top_orig = extract_top_k_shap(shap_orig_vals, feature_names, k)
    shap_top_pert = extract_top_k_shap(shap_pert_vals, feature_names, k)
    
    # 7. Analyze Specific Feature
    def find_lime_weight(lime_list, feat):
        for f, w in lime_list:
            if feat in f:
                return w
        return None

    lime_weight_orig = find_lime_weight(lime_orig, feature_name)
    lime_weight_pert = find_lime_weight(lime_pert, feature_name)
    
    shap_idx = feature_names.index(feature_name)
    shap_val_orig = shap_orig_vals[shap_idx]
    shap_val_pert = shap_pert_vals[shap_idx]
    
    # 8. Compile Results
    results = {
        "parameters": {
            "feature": feature_name,
            "perturbation": perturbation_val,
            "instance_idx": idx
        },
        "predictions": {
            "original": {"class": orig_class, "probability": float(orig_prob)},
            "perturbed": {"class": pert_class, "probability": float(pert_prob)}
        },
        "lime": {
            "top_k_original": [{"feature": f, "weight": w} for f, w in lime_top_orig],
            "top_k_perturbed": [{"feature": f, "weight": w} for f, w in lime_top_pert],
            "feature_weight_change": {
                "original": lime_weight_orig,
                "perturbed": lime_weight_pert,
                "delta": (lime_weight_pert - lime_weight_orig) if (lime_weight_orig is not None and lime_weight_pert is not None) else None
            }
        },
        "shap": {
            "top_k_original": [{"feature": f, "value": v} for f, v in shap_top_orig],
            "top_k_perturbed": [{"feature": f, "value": v} for f, v in shap_top_pert],
            "feature_value_change": {
                "original": float(shap_val_orig),
                "perturbed": float(shap_val_pert),
                "delta": float(shap_val_pert - shap_val_orig)
            }
        }
    }
    
    # 9. Print Summary
    print(f"\n--- Top {k} LIME Features ---")
    print(f"{'Original':<40} | {'Perturbed':<40}")
    for i in range(k):
        o_f = lime_top_orig[i][0] if i < len(lime_top_orig) else ""
        p_f = lime_top_pert[i][0] if i < len(lime_top_pert) else ""
        print(f"{o_f:<40} | {p_f:<40}")
        
    print(f"\n--- Top {k} SHAP Features ---")
    print(f"{'Original':<40} | {'Perturbed':<40}")
    for i in range(k):
        o_f = f"{shap_top_orig[i][0]} ({shap_top_orig[i][1]:.2f})" if i < len(shap_top_orig) else ""
        p_f = f"{shap_top_pert[i][0]} ({shap_top_pert[i][1]:.2f})" if i < len(shap_top_pert) else ""
        print(f"{o_f:<40} | {p_f:<40}")
        
    # 10. Save Results
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=4)
        
    print(f"\nResults saved to {args.output}")

if __name__ == "__main__":
    main()
