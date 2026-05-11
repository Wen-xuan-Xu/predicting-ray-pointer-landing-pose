# Code Overview

This repository keeps the original research scripts, grouped by stage.

## Data Processing

`src/data_processing/preprocess.py`

Computes per-trial motion features from raw trajectories. It derives angular distance, angular velocity, acceleration, linear distance, linear velocity, hand rotation axis, hand movement direction, and the final linear/angular labels. It also filters trials and splits by theta.

`src/data_processing/para.py`

Utility script for inspecting sequence lengths, with an older commented-out cleaning routine.

`src/data_processing/WIdeFormat.py`

Groups rows by `ParticipantID`, `BlockID`, and `TrialID`, pads each trajectory to 299 time steps with `-10`, flattens the sequence, and appends labels.

`src/data_processing/Augumentation.py`

Generates partial trajectories for early prediction. The current step size is 5 frames, and the final rows keep 10 features per time step plus labels, hand rotation axis, hand direction, and progress.

`src/data_processing/concact数据.py`

Concatenates participant-level train/test files for Study 2 evaluation.

`src/data_processing/DA.py` and `src/data_processing/DA2.py`

Analysis utilities for modality statistics and exploratory plots.

## Models and Evaluation

`src/models/Train.py`

Single-user multimodal LSTM training entry point. The architecture uses `Masking(-10)`, four LSTM layers (`128, 64, 32, 16`), dropout, a dense layer, and a linear regression output.

`src/models/HandTrain.py`, `HMDTrain.py`, `EyeTrain.py`

Single-modality ablation training scripts.

`src/models/HandHMDTrain.py`, `HandEyeTrain.py`, `EyeHMDTrain.py`

Two-modality ablation training scripts.

`src/models/Validation.py`

Loads trained angular and linear models and writes prediction results for the participant-independent validation setup.

`src/models/CrossUser.py`

Runs cross-user evaluation by loading one user's trained model and applying it to other users' test datasets.

`src/models/Baseline.py`

Naive baseline calculation using the current ray pose without prediction.

`src/models/EvaluationOne.py`, `EvaluationMultiple.py`, `EvaluationCrossUser.py`

Metric aggregation scripts for angular distance and hit-rate analysis.

## Known Cleanup Items

- Several scripts contain hard-coded local paths from the original experiments.
- Some comments were encoded incorrectly in the original source zips.
- The script names and participant ranges reflect the paper experiments; edit them before running a different split.
- `Train.py` and the ablation scripts save to `model/...`; for this repo, prefer `checkpoints/...`.

