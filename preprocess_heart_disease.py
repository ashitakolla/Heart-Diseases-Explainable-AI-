import pandas as pd
from sklearn.preprocessing import LabelEncoder

# 1. Load the CSV into a DataFrame
file_path = 'heart_disease_uci.csv'
df = pd.read_csv(file_path)

# 1. Drop the columns 'id' and 'dataset'
df.drop(columns=['id', 'dataset'], inplace=True)

# 2. Separate numerical and categorical columns
# We exclude the target 'num' from feature separation logic if needed, 
# but here we'll just identify them across the whole dataframe first.
numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
categorical_cols = df.select_dtypes(include=['object', 'string']).columns.tolist()

# Remove 'num' from numeric_cols if it's there (it is the target)
if 'num' in numeric_cols:
    numeric_cols.remove('num')

# 3. Fill missing values
# Numerical columns with median
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

# Categorical columns with most frequent value (mode)
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# 4. Encode all categorical columns using Label Encoding
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

# 5. Convert the target column 'num' into a binary label
# 0 stays 0, Any value > 0 becomes 1
df['num'] = df['num'].apply(lambda x: 1 if x > 0 else 0)

# 6. Print the cleaned dataset shape and first 5 rows
print("--- Cleaned Dataset Shape ---")
print(df.shape)
print("\n--- First 5 Rows of Cleaned Data ---")
print(df.head())

# 7. Save the cleaned dataset to a CSV file
output_file = 'heart_disease_cleaned.csv'
df.to_csv(output_file, index=False)
print(f"\n--- Cleaned data saved to: {output_file} ---")

# Optional: verify missing values are gone
print("\n--- Missing Values Check ---")
print(df.isnull().sum().sum())
