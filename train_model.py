import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

# 1. Load the cleaned dataset
file_path = 'heart_disease_cleaned.csv'
df = pd.read_csv(file_path)

# 2. Separate features (X) and target (y = 'num')
X = df.drop(columns=['num'])
y = df['num']

# 3. Split the data into training and test sets (80/20 split)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Standardize features (Recommended for Logistic Regression)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Train a Logistic Regression model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

# 6. Predict on test set
y_pred = model.predict(X_test_scaled)

# 7. Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

# 8. Print the evaluation results clearly
print("--- Logistic Regression Model Evaluation ---")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")

print("\n--- Detailed Classification Report ---")
print(classification_report(y_test, y_pred))

import joblib
# 9. Save the model, scaler, and datasets for explanation
joblib.dump(model, 'logistic_model.joblib')
joblib.dump(scaler, 'scaler.joblib')
# Also save the data splits
X_train.to_csv('X_train.csv', index=False)
X_test.to_csv('X_test.csv', index=False)
y_train.to_csv('y_train.csv', index=False)
y_test.to_csv('y_test.csv', index=False)
print("\nModel, Scaler, and Data Splits saved successfully!")
