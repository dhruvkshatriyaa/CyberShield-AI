
import pandas as pd

print("Checking dataset...")

df = pd.read_csv(
    "dataset/network_traffic.csv",
    low_memory=False
)

df.columns = df.columns.str.strip()

print("\nDataset successfully loaded!")

print("\nTotal Rows:", len(df))
print("Total Columns:", len(df.columns))

print("\nLast 5 Columns:")
print(df.columns[-5:].tolist())

if "Label" in df.columns:
    print("\nTraffic Categories:")
    print(df["Label"].value_counts())

    print("\nDataset verification successful!")

else:
    print("\nERROR: Label column not found!")
    print("Available columns:")
    print(df.columns.tolist())
