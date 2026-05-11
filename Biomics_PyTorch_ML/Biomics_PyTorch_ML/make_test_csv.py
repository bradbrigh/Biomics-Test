#### imports
from sklearn.datasets import load_breast_cancer
import pandas as pd
import random

data = load_breast_cancer()

df = pd.DataFrame(
    data.data,
    columns=data.feature_names
)

# randomly grab 10 rows from across the dataset
sample_df = df.sample(n=10, random_state=42)

sample_df.to_csv("test_patients.csv", index=False)

print("Mixed test_patients.csv created")