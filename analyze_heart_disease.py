import pandas as pd

# 1. Load the CSV into a DataFrame
file_path = 'heart_disease_uci.csv'
df = pd.read_csv(file_path)

# 2. Print column names and data types
print("--- Column Names and Data Types ---")
print(df.dtypes)
print("\n")

# 3. Check for missing values in each column
print("--- Missing Values ---")
print(df.isnull().sum())
print("\n")

# 4. Show basic statistics (mean, min, max) for numeric columns
print("--- Basic Statistics for Numeric Columns ---")
# Using describe and selecting mean, min, max
stats = df.describe().loc[['mean', 'min', 'max']]
print(stats)
