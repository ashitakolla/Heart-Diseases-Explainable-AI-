import pandas as pd
import joblib
from lime.lime_tabular import LimeTabularExplainer
import numpy as np

# 1. Load the trained Logistic Regression model and scaler
model = joblib.load('logistic_model.joblib')
scaler = joblib.load('scaler.joblib')

# 2. Load the datasets
X_train = pd.read_csv('X_train.csv')
X_test = pd.read_csv('X_test.csv')
y_test = pd.read_csv('y_test.csv')

# 3. Select ONE fixed test instance (index 5)
idx = 5
test_instance = X_test.iloc[idx]
true_label = y_test.iloc[idx].values[0]

# Define the prediction function for LIME
# It needs to handle scaling since the model was trained on scaled data
def predict_fn(data):
    # Scale the input data before passing to model
    scaled_data = scaler.transform(data)
    return model.predict_proba(scaled_data)

# 4. Initialize LimeTabularExplainer using the training data (unscaled)
explainer = LimeTabularExplainer(
    training_data=np.array(X_train),
    feature_names=X_train.columns.tolist(),
    class_names=['No Disease', 'Heart Disease'],
    mode='classification'
)

# 5. Generate a LIME explanation for the selected test instance
explanation = explainer.explain_instance(
    data_row=test_instance.values,
    predict_fn=predict_fn,
    num_features=10
)

# 6. Print the model prediction and the LIME explanation
print(f"--- LIME Explanation for Instance Index {idx} ---")
probs = predict_fn(test_instance.values.reshape(1, -1))
pred_label = np.argmax(probs)
prob_val = probs[0][pred_label]

print(f"True Label: {true_label} ({'Heart Disease' if true_label == 1 else 'No Disease'})")
print(f"Model Prediction: {pred_label} ({'Heart Disease' if pred_label == 1 else 'No Disease'})")
print(f"Probability: {prob_val:.4f}")
print("\nFeature Contributions to Prediction:")

# 7. Store the explanation results in a variable
# In Python, we can store it in a list of tuples
explanation_list = explanation.as_list()

for feature, weight in explanation_list:
    direction = "Supports" if weight > 0 else "Contradicts"
    print(f"{feature:25} | Weight: {weight:8.4f} | {direction}")

# For later comparison, we keep explanation_list
# (In a script, this is just a variable. The user can use it later if needed)
print("\nExplanation stored in 'explanation_list' variable.")
