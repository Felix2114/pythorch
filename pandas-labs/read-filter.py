import pandas as pd

df = pd.read_csv('winemag-data-130k-v2.csv')

print(df.shape)
print(df.head())
print(df.country)
