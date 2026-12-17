import h5py
import numpy as np
import matplotlib.pyplot as plt

DATASET_PATH = "data/ascad/ASCAD_data/ASCAD_databases/ASCAD.h5"

with h5py.File(DATASET_PATH, "r") as f:

    traces = f["Profiling_traces"]["traces"][:]

# Mean signal at each sample point
mean_trace = np.mean(traces, axis=0)

# Standard deviation at each sample point
std_trace = np.std(traces, axis=0)

# Plot mean trace
plt.figure(figsize=(12, 4))
plt.plot(mean_trace)
plt.xlabel("Sample Point")
plt.ylabel("Mean Signal")
plt.title("Mean ASCAD Profiling Trace")
plt.show()

# Plot standard deviation
plt.figure(figsize=(12, 4))
plt.plot(std_trace)
plt.xlabel("Sample Point")
plt.ylabel("Standard Deviation")
plt.title("Trace Variation Across Sample Points")
plt.show()