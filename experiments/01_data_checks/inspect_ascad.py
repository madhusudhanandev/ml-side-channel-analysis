import h5py

DATASET_PATH = "data/ascad/ASCAD_data/ASCAD_databases/ASCAD.h5"

with h5py.File(DATASET_PATH, "r") as f:

    metadata = f["Profiling_traces"]["metadata"]

    print("Metadata type:", type(metadata))

    print("\nMetadata shape:")
    print(metadata.shape)

    print("\nMetadata dtype:")
    print(metadata.dtype)

    print("\nMetadata:")
    print(metadata[0])