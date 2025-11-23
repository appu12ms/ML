import pandas as pd

# Example: Student scores dataset
data = {
    "Name": ["Alice", "Bob", "Charlie", "David", "Eva"],
    "Math": [85, 92, 78, 88, 76],
    "Science": [90, 85, 82, 95, 89],
    "English": [88, 79, 85, 92, 80]
}

df = pd.DataFrame(data)

print(df)
