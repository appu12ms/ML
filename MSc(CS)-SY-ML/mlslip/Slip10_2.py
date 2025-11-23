import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import LabelEncoder

# Load the Iris dataset
iris = load_iris(as_frame=True)
df = iris.frame  # DataFrame with features and target
df.rename(columns={"target": "species"}, inplace=True)

# Map categorical target names to numeric values
df["species_name"] = df["species"].map(lambda i: iris.target_names[i])
label_encoder = LabelEncoder()
df["species_numeric"] = label_encoder.fit_transform(df["species_name"])

print(df.head())  # check converted values

# Scatter plot: Sepal Length vs Sepal Width
plt.figure(figsize=(8, 6))
scatter = plt.scatter(
    df["sepal length (cm)"],
    df["sepal width (cm)"],
    c=df["species_numeric"],
    cmap="viridis",
    edgecolor="k"
)

# Add legend with species names
plt.legend(handles=scatter.legend_elements()[0], 
           labels=iris.target_names, 
           title="Species")
plt.title("Scatter Plot of Iris Dataset")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Sepal Width (cm)")
plt.show()
