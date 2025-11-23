import pandas as pd

# Read CSV file
df = pd.read_csv("Iris.csv")

# Display first 5 rows

print("Original Dataset with Null Values (sample):")
print(df.head(15))  # show first 30 rows

# Find null values
print("\nNull Values Count in Each Column:")
print(df.isnull().sum())

# Remove rows with null values
df_clean = df.dropna()

print("\nDataset after Removing Null Values:")
print(df_clean.head(15))
