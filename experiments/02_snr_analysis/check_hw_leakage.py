
import h5py
import numpy as np

PATH = "data/ascad/ASCAD_data/ASCAD_databases/ASCAD.h5"

with h5py.File(PATH, "r") as f:
    traces = f["Profiling_traces/traces"][:].astype(np.float64)
    labels = f["Profiling_traces/labels"][:]

hw = np.array([int(v).bit_count() for v in labels])

def calculate_snr(classes, traces):
    means = []
    variances = []

    for c in np.unique(classes):
        group = traces[classes == c]
        means.append(group.mean(axis=0))
        variances.append(group.var(axis=0))

    means = np.asarray(means)
    variances = np.asarray(variances)

    signal = np.var(means, axis=0)
    noise = np.mean(variances, axis=0)
    return signal / np.maximum(noise, 1e-12)

real_snr = calculate_snr(hw, traces)

rng = np.random.default_rng(42)
shuffled_hw = rng.permutation(hw)
random_snr = calculate_snr(shuffled_hw, traces)

for name, values in [
    ("Real HW labels", real_snr),
    ("Shuffled HW labels", random_snr),
]:
    print(f"\n{name}")
    print(f"Mean SNR: {values.mean():.8f}")
    print(f"Maximum SNR: {values.max():.8f}")
    print(f"Peak sample: {values.argmax()}")

print("\nReal/shuffled mean SNR ratio:",
      real_snr.mean() / random_snr.mean())

