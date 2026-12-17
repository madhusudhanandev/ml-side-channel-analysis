import h5py
import numpy as np
import matplotlib.pyplot as plt

DATASET_PATH = "data/ascad/ASCAD_data/ASCAD_databases/ASCAD.h5"

with h5py.File(DATASET_PATH, "r") as f:
    traces = f["Profiling_traces/traces"][:]
    labels = f["Profiling_traces/labels"][:]

print("Traces shape:", traces.shape)
print("Labels shape:", labels.shape)

print("Trace dtype:", traces.dtype)
print("Label dtype:", labels.dtype)

print("Number of traces:", len(traces))
print("Number of sample points:", traces.shape[1])

print("Number of unique labels:", len(np.unique(labels)))
print("Minimum label:", labels.min())
print("Maximum label:", labels.max())

# --------------------------------------------------
# Calculate class-wise statistics
# --------------------------------------------------

num_classes = 256
num_points = traces.shape[1]

class_means = np.zeros((num_classes, num_points), dtype=np.float64)
class_variances = np.zeros((num_classes, num_points), dtype=np.float64)

for class_value in range(num_classes):
    class_traces = traces[labels == class_value]

    class_means[class_value] = np.mean(class_traces, axis=0)
    class_variances[class_value] = np.var(class_traces, axis=0)

print("\nClass statistics calculated.")

print("Class means shape:", class_means.shape)
print("Class variances shape:", class_variances.shape)

print("\nExample:")
print("Class 0 mean at sample 0:", class_means[0, 0])
print("Class 0 variance at sample 0:", class_variances[0, 0])

# --------------------------------------------------
# Calculate SNR
# --------------------------------------------------

signal = np.var(class_means, axis=0)

noise = np.mean(class_variances, axis=0)

snr = signal / noise

print("\nSNR calculated.")

print("SNR shape:", snr.shape)

print("Minimum SNR:", snr.min())
print("Maximum SNR:", snr.max())
print("Mean SNR:", snr.mean())

max_snr_index = np.argmax(snr)

print("Highest SNR sample:", max_snr_index)
print("Highest SNR value:", snr[max_snr_index])

# --------------------------------------------------
# Sanity check: SNR using shuffled labels
# --------------------------------------------------

rng = np.random.default_rng(42)
shuffled_labels = rng.permutation(labels)

shuffled_means = np.zeros((num_classes, num_points), dtype=np.float64)
shuffled_variances = np.zeros((num_classes, num_points), dtype=np.float64)

for class_value in range(num_classes):
    class_traces = traces[shuffled_labels == class_value]

    shuffled_means[class_value] = np.mean(class_traces, axis=0)
    shuffled_variances[class_value] = np.var(class_traces, axis=0)

shuffled_signal = np.var(shuffled_means, axis=0)
shuffled_noise = np.mean(shuffled_variances, axis=0)

shuffled_snr = shuffled_signal / shuffled_noise

print("\nShuffled-label SNR:")
print("Minimum:", shuffled_snr.min())
print("Maximum:", shuffled_snr.max())
print("Mean:", shuffled_snr.mean())
print("Highest sample:", np.argmax(shuffled_snr))

# --------------------------------------------------
# Convert 256-class labels into Hamming Weight classes
# --------------------------------------------------

def hamming_weight(value):
    return bin(int(value)).count("1")


hw_labels = np.array(
    [hamming_weight(value) for value in labels],
    dtype=np.int64
)

print("\nHamming Weight analysis:")

print("Unique HW classes:", np.unique(hw_labels))
print("Minimum HW:", hw_labels.min())
print("Maximum HW:", hw_labels.max())

for hw in range(9):
    count = np.sum(hw_labels == hw)
    print(f"HW {hw}: {count} traces")
# --------------------------------------------------
# Calculate SNR using Hamming Weight classes
# --------------------------------------------------

num_hw_classes = 9

hw_means = np.zeros(
    (num_hw_classes, num_points),
    dtype=np.float64
)

hw_variances = np.zeros(
    (num_hw_classes, num_points),
    dtype=np.float64
)

for hw_value in range(num_hw_classes):
    hw_traces = traces[hw_labels == hw_value]

    hw_means[hw_value] = np.mean(hw_traces, axis=0)
    hw_variances[hw_value] = np.var(hw_traces, axis=0)

hw_signal = np.var(hw_means, axis=0)
hw_noise = np.mean(hw_variances, axis=0)

hw_snr = hw_signal / hw_noise

print("\nHamming Weight SNR:")

print("SNR shape:", hw_snr.shape)
print("Minimum:", hw_snr.min())
print("Maximum:", hw_snr.max())
print("Mean:", hw_snr.mean())

hw_max_index = np.argmax(hw_snr)

print("Highest sample:", hw_max_index)
print("Highest SNR value:", hw_snr[hw_max_index])

# --------------------------------------------------
# Plot Hamming Weight SNR
# --------------------------------------------------

import matplotlib.pyplot as plt

plt.figure(figsize=(12, 5))

plt.plot(hw_snr)

plt.xlabel("Sample Point")
plt.ylabel("SNR")
plt.title("Hamming Weight SNR across ASCAD Profiling Traces")

plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.show()

# --------------------------------------------------
# Plot SNR across all sample points
# --------------------------------------------------

plt.figure(figsize=(12, 5))

plt.plot(snr)

plt.xlabel("Sample Point")
plt.ylabel("SNR")
plt.title("SNR across ASCAD Profiling Traces")

plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.show()