import pandas as pd
import numpy as np
from scipy.spatial.distance import cdist

# Read the CSV file
df = pd.read_csv('moons.csv')

print("=" * 80)
print("1. FIRST 20 ROWS")
print("=" * 80)
print(df.head(20))

print("\n" + "=" * 80)
print("2. DATA STATISTICS FOR x1 and x2")
print("=" * 80)
print(df[['x1', 'x2']].describe())

print("\n" + "=" * 80)
print("3. DISTANCES BETWEEN SAMPLE POINTS")
print("=" * 80)
# Select 5 random sample points
sample_indices = np.random.choice(len(df), 5, replace=False)
sample_points = df[['x1', 'x2']].iloc[sample_indices].values
print(f"Sample point indices: {sample_indices}")
print("Sample points:")
print(sample_points)
print("\nDistance matrix between sample points:")
distances = cdist(sample_points, sample_points, metric='euclidean')
print(distances)
print(f"\nMean distance between sample points: {np.mean(distances[np.triu_indices_from(distances, k=1)]):.4f}")
print(f"Min distance (non-zero): {np.min(distances[np.nonzero(distances)]):.4f}")
print(f"Max distance: {np.max(distances):.4f}")

print("\n" + "=" * 80)
print("4. TOTAL NUMBER OF ROWS")
print("=" * 80)
print(f"Total rows: {len(df)}")

print("\n" + "=" * 80)
print("5. DISTRIBUTION OF label_true VALUES")
print("=" * 80)
print(df['label_true'].value_counts().sort_index())
print("\nPercentage distribution:")
print(df['label_true'].value_counts(normalize=True).sort_index() * 100)

print("\n" + "=" * 80)
print("DATASET INFO")
print("=" * 80)
print(f"Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"Data types:\n{df.dtypes}")
