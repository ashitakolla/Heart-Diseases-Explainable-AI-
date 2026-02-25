
import pandas as pd
import joblib
import numpy as np
import json
import random
import os

def main():
    # 1. Load Artifacts
    print("Loading artifacts...")
    try:
        model = joblib.load('logistic_model.joblib')
        scaler = joblib.load('scaler.joblib')
        X_test = pd.read_csv('X_test.csv')
        y_test = pd.read_csv('y_test.csv')
    except FileNotFoundError as e:
        print(f"Error loading files: {e}")
        return

    # Ensure y_test is the correct shape/format
    # y_test.csv has a header 'num'
    y_true = y_test['num'].values

    # 2. Make Predictions
    print("Making predictions on test set...")
    X_test_scaled = scaler.transform(X_test)
    y_pred = model.predict(X_test_scaled)

    # 3. Identify Correctly Classified Instances
    correct_indices = []
    print("\n--- Identifying Correct Predictions ---")
    for i in range(len(y_true)):
        if y_pred[i] == y_true[i]:
            correct_indices.append(i)
    
    total_correct = len(correct_indices)
    accuracy = total_correct / len(y_true)
    print(f"Total Test Instances: {len(y_true)}")
    print(f"Correctly Classified: {total_correct}")
    print(f"Accuracy: {accuracy:.4f}")

    # 4. Randomly Select 50 Instances
    target_count = 50
    if total_correct < target_count:
        print(f"Warning: Only {total_correct} correctly classified instances found. Selecting all of them.")
        selected_indices = correct_indices
    else:
        # Set a seed for reproducibility if desired, but user asked for "Randomly selects"
        # We'll use a fixed seed for consistency in this 'academic' context unless specified otherwise
        random.seed(42) 
        selected_indices = random.sample(correct_indices, target_count)
        print(f"Randomly selected {target_count} instances.")

    # Sort indices for cleaner reading
    selected_indices.sort()

    # 5. Store Indices in JSON
    output_file = 'selected_cohort.json'
    with open(output_file, 'w') as f:
        json.dump(selected_indices, f, indent=4)

    print(f"\nSelected indices saved to: {output_file}")
    print(f"Indices: {selected_indices}")

if __name__ == "__main__":
    main()
