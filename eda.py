import pandas as pd
import numpy as np

metdataset = pd.read_csv("data/MetObjects.csv")

nan_counts_per_column = metdataset.isnull().sum()
print(nan_counts_per_column)
