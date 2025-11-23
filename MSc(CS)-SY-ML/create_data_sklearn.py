from sklearn.datasets import make_classification
import pandas as pd

# Generate synthetic dataset
X, y = make_classification(
    n_samples=10,    # number of rows
    n_features=4,    # number of features
    n_classes=2,     # binary classification
    random_state=42
)

# Convert to DataFrame
df = pd.DataFrame(X, columns=["Feature1", "Feature2", "Feature3", "Feature4"])
df["Target"] = y

print(df)

