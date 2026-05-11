# Predicting Ray Pointer Landing Poses in VR

Code release for **Predicting Ray Pointer Landing Poses in VR Using Multimodal LSTM-Based Neural Networks**.

This repository contains the data-processing, training, validation, and analysis scripts for predicting the final landing pose of a VR ray pointer from partial hand, HMD, and gaze trajectories. The model treats the task as time-series regression: partial motion sequences are padded, masked, and passed through a stacked LSTM to predict final linear and angular movement amplitudes.

## Project Status

This is a research-code release. The scripts preserve the experiment workflow used for the paper, and some entry points still expose hard-coded experiment ranges or paths that should be edited for a new local setup. Large datasets, Unity projects, and trained model artifacts are intentionally not committed to Git.

## Paper Highlights

- Input modalities: hand, HMD, and gaze motion over time.
- Features include angular distance/velocity for hand, HMD, and left eye, plus linear distance/velocity for hand and HMD.
- Sequences are post-padded with `-10` and ignored by a Keras `Masking` layer.
- The main network is a four-layer stacked LSTM with hidden sizes `128 -> 64 -> 32 -> 16`.
- Study 2 reports 7.06 degrees angular error at 40% movement, compared with 13.28 degrees for HC-KTM-7 and 24.77 degrees for the naive no-prediction baseline.
- The dataset contains two empirical VR raycasting studies with 72,096 bare-hand raycasting trials.

## Repository Layout

```text
.
|-- src/
|   |-- data_processing/      # raw trajectories -> features -> padded/partial sequences
|   `-- models/               # LSTM training, validation, cross-user evaluation, baselines
|-- scripts/
|   `-- download_dataset.py   # helper for downloading raw archives from Hugging Face
|-- docs/
|   |-- CODE_OVERVIEW.md      # script-by-script map
|   `-- EXTERNAL_RESOURCES.md # dataset / Drive / Unity / KTM notes
|-- data/                     # local data only; ignored except .gitkeep
|-- checkpoints/              # local .h5 models; ignored except .gitkeep
|-- outputs/                  # local results/logs; ignored except .gitkeep
|-- archives/                 # original submitted code zips for provenance
`-- predictingray.pdf         # paper PDF
```

## Data

The public dataset is hosted on Hugging Face:

[Gilfoyle727/vr-ray-pointer-landing-pose](https://huggingface.co/datasets/Gilfoyle727/vr-ray-pointer-landing-pose)

The Hugging Face dataset viewer may fail because some CSV files contain extra unnamed columns. Download the raw archive files instead:

```bash
python scripts/download_dataset.py --out data/raw
```

Expected raw archives:

- `Study1_Raw.zip`
- `Study2_Raw.zip`
- `Dataprocessing_code.zip`

`Model_Code.zip` was provided locally for this repository and is preserved in `archives/`; it is not currently part of the Hugging Face dataset files.

After downloading, unzip the study archives into a local data layout matching the scripts, for example:

```text
data/
|-- Study1AllUsers/
|-- Study2Evaluation/
|   |-- Preprocessed/
|   |-- Supervised/
|   `-- Dataset/
`-- Study2Results/
```

## Setup

Python 3.9-3.11 is recommended for TensorFlow/Keras compatibility.

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

On Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Workflow

The original scripts are organized as a staged pipeline:

1. Feature engineering from raw trajectories:

```bash
python src/data_processing/preprocess.py
```

2. Optional cleaning / sequence-length inspection:

```bash
python src/data_processing/para.py
```

3. Convert trial time series to fixed-width padded rows:

```bash
python src/data_processing/WIdeFormat.py
```

4. Generate partial sequences for early prediction:

```bash
python src/data_processing/Augumentation.py
```

5. Train the full multimodal model:

```bash
python src/models/Train.py
```

6. Train modality ablations:

```bash
python src/models/HandTrain.py
python src/models/HMDTrain.py
python src/models/EyeTrain.py
python src/models/HandHMDTrain.py
python src/models/HandEyeTrain.py
python src/models/EyeHMDTrain.py
```

7. Run validation and cross-user evaluation:

```bash
python src/models/Validation.py
python src/models/CrossUser.py
python src/models/EvaluationMultiple.py
python src/models/EvaluationCrossUser.py
```

Before running, update dataset and checkpoint paths in the scripts. Many files currently point to the original local layout, such as `D:\NN\Data\...` or `../Data/...`.

## External Code and Unity Project

Large supplementary assets are not committed here. It is fine to include Google Drive links in a GitHub README as external resources, especially for large Unity projects or archival code. Make sure link sharing is set to "Anyone with the link can view".

- KTM reproduction code: [Google Drive](https://drive.google.com/file/d/1_q_RHKuCPVc0_tW1tbcZNrehqoDIUAET/view?usp=sharing)
- Unity experiment project: [Google Drive](https://drive.google.com/file/d/1KVnHJm2iyKCGZfYc8YlCnoamICQEjTBQ/view?usp=sharing)

See [docs/EXTERNAL_RESOURCES.md](docs/EXTERNAL_RESOURCES.md) for release notes and suggested wording.

## Notes for GitHub Release

- Do not commit raw CSV data, trained `.h5` models, TensorBoard logs, or Unity `Library/` folders.
- Keep large artifacts on Hugging Face, Google Drive, Zenodo, or GitHub Releases.
- Add an explicit license before making the repository public. Code and dataset licenses can be different.
- If you want a remote repository, create an empty GitHub repo and push this local repository:

```bash
git remote add origin https://github.com/<user>/<repo>.git
git branch -M main
git push -u origin main
```

## Citation

If you use this code or dataset, please cite:

```text
Xu, W., Wei, Y., Hu, X., Stuerzlinger, W., Wang, Y., & Liang, H.-N.
Predicting Ray Pointer Landing Poses in VR Using Multimodal LSTM-Based Neural Networks.
```
