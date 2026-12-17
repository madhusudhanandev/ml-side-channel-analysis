
import h5py
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATASET_PATH = "data/ascad/ASCAD_data/ASCAD_databases/ASCAD.h5"

np.random.seed(42)
tf.random.set_seed(42)

# Load profiling traces and intermediate-value labels
with h5py.File(DATASET_PATH, "r") as f:
    X = f["Profiling_traces/traces"][:].astype(np.float32)
    labels = f["Profiling_traces/labels"][:]

# Convert each byte label into its Hamming Weight (0 to 8)
y = np.array(
    [int(v).bit_count() for v in labels],
    dtype=np.int64
)

print("Trace shape:", X.shape)
print("HW class counts:", np.bincount(y, minlength=9))

X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Fit scaling parameters only on training data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(256, activation="relu"),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(9, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=15,
    batch_size=256,
    verbose=1
)

loss, accuracy = model.evaluate(X_val, y_val, verbose=0)
print(f"\nHW validation loss: {loss:.4f}")
print(f"HW validation accuracy: {accuracy:.4%}")

model.save("results/ascad_hw_mlp.keras")
print("Saved model: results/ascad_hw_mlp.keras")

