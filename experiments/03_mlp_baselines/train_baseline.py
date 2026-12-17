import h5py
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler



# 1. Load ASCAD


DATASET_PATH = "data/ascad/ASCAD_data/ASCAD_databases/ASCAD.h5"

with h5py.File(DATASET_PATH, "r") as f:
    X = f["Profiling_traces"]["traces"][:]
    y = f["Profiling_traces"]["labels"][:]


print("Original X:", X.shape)
print("Original y:", y.shape)



# 2. Convert data type


X = X.astype(np.float32)



# 3. Train / validation split


X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


print("\nAfter split:")
print("X_train:", X_train.shape)
print("X_val:", X_val.shape)
print("y_train:", y_train.shape)
print("y_val:", y_val.shape)



# 4. Standardize


scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)



# 5. Build neural network


model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(700,)),

    tf.keras.layers.Dense(256, activation="relu"),

    tf.keras.layers.Dense(128, activation="relu"),

    tf.keras.layers.Dense(256, activation="softmax")
])



# 6. Configure training


model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)



# 7. Display model


model.summary()



# 8. Train


history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=10,
    batch_size=256
)



# 9. Final evaluation


loss, accuracy = model.evaluate(X_val, y_val, verbose=0)

print("\nValidation loss:", loss)
print("Validation accuracy:", accuracy)