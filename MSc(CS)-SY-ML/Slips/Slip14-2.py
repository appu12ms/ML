import pandas as pd
import numpy as np
from sklearn.datasets import load_iris

# Load iris dataset
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)

# Add target (species)
df['species'] = iris.target_names[iris.target]

# Introduce some null values (for demonstration)
df.loc[5, 'sepal length (cm)'] = np.nan
df.loc[7, 'petal width (cm)'] = np.nan
df.loc[12, 'species'] = np.nan

print("Original Dataset with Null Values (sample):")
print(df.head(13))  # show first 30 rows

# Find null values
print("\nNull Values Count in Each Column:")
print(df.isnull().sum())

# Remove rows with null values
df_clean = df.dropna()

print("\nDataset after Removing Null Values:")
print(df_clean.head(13))

