import h5py
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATASET_PATH = "data/ascad/ASCAD_data/ASCAD_databases/ASCAD.h5"

with h5py.File(DATASET_PATH, "r") as f:

    # Load profiling traces and labels
    X = f["Profiling_traces"]["traces"][:]
    y = f["Profiling_traces"]["labels"][:]

print("Original X shape:", X.shape)
print("Original y shape:", y.shape)

# Convert to floating point for preprocessing
X = X.astype(np.float32)

# Split into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nAfter train/validation split:")
print("X_train:", X_train.shape)
print("X_val:", X_val.shape)
print("y_train:", y_train.shape)
print("y_val:", y_val.shape)

# Standardize the data
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

print("\nAfter standardization:")
print("X_train mean:", np.mean(X_train))
print("X_train standard deviation:", np.std(X_train))