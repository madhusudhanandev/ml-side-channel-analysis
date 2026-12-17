# Machine-learning side-channel analysis of AES (ASCAD v1)

A student research project at VIT Chennai on whether a masked software AES implementation leaks its secret through electromagnetic side-channel traces, and how far simple machine-learning models get in detecting that leakage.

So far the project covers the first stage: checking the dataset, measuring leakage with signal-to-noise ratio (SNR) against a shuffled-label control, and training baseline neural networks. **No leakage above the control was detected, and the baseline models did not beat chance or majority-class baselines.** These negative results are recorded below as they came out. No key recovery has been attempted.

## Dataset

[ASCAD v1, fixed key](https://github.com/ANSSI-FR/ASCAD/tree/master/ATMEGA_AES_v1/ATM_AES_v1_fixed_key), published by ANSSI: EM traces from an ATMega8515 running AES with first-order Boolean masking. The experiments use `ASCAD.h5`, the synchronised version:

| Group | Traces | Samples per trace | Used here |
|---|---|---|---|
| `Profiling_traces` | 50,000 | 700 (int8) | yes: all experiments |
| `Attack_traces` | 10,000 | 700 (int8) | not yet |

Each trace is labelled with the AES S-box output for key byte 2: `Sbox(plaintext[2] XOR key[2])`. The metadata also contains plaintext, ciphertext, key, the mask values and desynchronisation.

The dataset is **not included** in this repository. It is about 4.4 GB, and ANSSI distributes it under a BSD licence from its own mirror. Download it with:

```bash
./scripts/download_ascad.sh     # downloads, checks the SHA-256 checksum, unzips into data/ascad/
```

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run every script **from the repository root**; the scripts use the relative path `data/ascad/ASCAD_data/ASCAD_databases/ASCAD.h5`.

## Experiments

### 1. Data checks: `experiments/01_data_checks/`

| Script | What it does |
|---|---|
| `inspect_ascad.py` | Prints the structure of the profiling metadata |
| `verify_labels.py` | Recomputes every label from plaintext and key using the AES S-box, and compares it with the stored label |
| `analyze_trace.py` | Plots the mean and standard deviation of the profiling traces at each sample point |
| `load_data.py` | Stratified 80/20 train/validation split, with standardisation fitted only on the training set |

**Result:** all 50,000 stored labels match the recomputed `Sbox(plaintext[2] XOR key[2])`, with 0 mismatches.

### 2. Leakage measurement with SNR: `experiments/02_snr_analysis/`

For each of the 700 sample points, SNR is the variance of the class means divided by the mean of the class variances. A high SNR at a point means the label explains some of the signal there. Each SNR is compared with the same calculation on **randomly shuffled labels**, which gives the level expected from noise alone.

| Script | Labels |
|---|---|
| `snr_analysis.py` | 256 byte-value classes and 9 Hamming-weight classes, each with a shuffled-label control; also plots the SNR curves |
| `check_hw_leakage.py` | Hamming-weight SNR against a shuffled-label control, compared directly |

**Results** (re-run on 17 December 2026; shuffling uses seed 42):

| Labels | Mean SNR | Max SNR (sample) | Shuffled mean SNR | Shuffled max SNR |
|---|---|---|---|---|
| Byte value (256 classes) | 0.00496 | 0.00613 (559) | 0.00521 | 0.00614 |
| Hamming weight (9 classes) | 0.00067 | 0.00319 (567) | 0.00079 | 0.00684 |

For both label types, SNR with the real labels is **no higher than with shuffled labels**, so this analysis found no first-order leakage of the S-box output. That is consistent with the masking countermeasure, which is designed to hide exactly this value. It does not show the implementation is secure: leakage of the masked intermediate values, or second-order leakage, was not tested.

### 3. Neural-network baselines: `experiments/03_mlp_baselines/`

Both scripts train a small multilayer perceptron (700 → 256 → 128 → output, ReLU, Adam) on a stratified 80/20 split of the profiling traces, with standardisation fitted on the training set only.

| Script | Target | Epochs | Validation accuracy | Reference baseline |
|---|---|---|---|---|
| `train_baseline.py` | byte value (256 classes) | 10 | 0.59% | chance: 0.39% |
| `train_hw_baseline.py` | Hamming weight (9 classes) | 15 | 25.86% | always predicting the most common class (HW 4): 27.5% |

Neither model learned anything useful:

- **256 classes:** accuracy is close to chance, and validation loss (5.63) is above ln 256 ≈ 5.55, the loss of a uniform guess. Training accuracy (2.9%) is higher than validation, which suggests overfitting rather than learned leakage. This script sets no random seed, so the exact numbers vary between runs.
- **Hamming weight:** validation accuracy is below the majority-class baseline, and training accuracy (35%) is well above it, so again the model is fitting noise.

`train_hw_baseline.py` saves its model to `results/ascad_hw_mlp.keras`, which is not committed.

## Limitations

- **The attack traces are not used yet.** There is no evaluation of key rank or guessing entropy, the standard measure of attack success, so nothing here says how many traces an attack would need.
- **Single runs.** Results come from one run each, without confidence intervals.
- **Small models.** The networks are much smaller than the reference MLP and CNN from the ASCAD paper, and no hyperparameters were tuned.
- **Unmasked target only.** Leakage was measured against the unmasked S-box output. The masks in the metadata have not been used.
- **Synchronised traces only.** The desynchronised variants were not used.

## Possible next steps

1. Measure SNR on the masked S-box output and on the mask itself, using the mask values in the metadata.
2. Evaluate models on the 10,000 attack traces using key rank, as in the ASCAD paper.
3. Reproduce the ASCAD reference MLP or CNN as a stronger baseline.
4. Longer term, apply the same methodology to implementations of post-quantum cryptography. This is a planned direction only; no PQC work has been done yet.

## References

- R. Benadjila, E. Prouff, R. Strullu, E. Cagli, C. Dumas. *Study of Deep Learning Techniques for Side-Channel Analysis and Introduction to ASCAD Database.* [IACR ePrint 2018/053](https://eprint.iacr.org/2018/053).
- ANSSI, [ASCAD repository](https://github.com/ANSSI-FR/ASCAD) (BSD licence).
