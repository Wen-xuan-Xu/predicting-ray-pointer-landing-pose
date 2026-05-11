<h1 align="center">Predicting Ray Pointer Landing Poses in VR</h1>

<p align="center">
  <strong>Codebase for the IEEE VR 2025 paper</strong><br>
  <em>Predicting Ray Pointer Landing Poses in VR Using Multimodal LSTM-Based Neural Networks</em>
</p>

<p align="center">
  <a href="https://vvise.iat.sfu.ca/user/data/papers/predictingray.pdf">Paper</a> |
  <a href="https://huggingface.co/datasets/Gilfoyle727/vr-ray-pointer-landing-pose">Dataset</a> |
  <a href="docs/CODE_OVERVIEW.md">Code Overview</a> |
  <a href="docs/EXTERNAL_RESOURCES.md">External Resources</a>
</p>

<p align="center">
  <img src="docs/assets/teaser.png" alt="Teaser figure showing LSTM-based ray pointer landing pose prediction from hand, HMD, and gaze motion" width="900">
</p>

This repository contains the data-processing, training, validation, and analysis scripts for predicting the final landing pose of a VR ray pointer from partial **hand**, **HMD**, and **gaze** trajectories. The model frames endpoint prediction as time-series regression: partial motion sequences are padded, masked, and passed through a stacked LSTM to predict final linear and angular movement amplitudes.

## At a Glance

| Item | Details |
|---|---|
| Venue | IEEE VR 2025 |
| Task | Predict VR ray pointer landing pose during bare-hand raycasting |
| Input | Hand, HMD, and gaze motion over time |
| Model | Four-layer stacked LSTM (`128 -> 64 -> 32 -> 16`) |
| Dataset | Two empirical studies, 72,096 raycasting trials |
| Paper | https://vvise.iat.sfu.ca/user/data/papers/predictingray.pdf |

## Results Snapshot

At 40% of the pointing movement in Study 2, the LSTM model substantially improves angular accuracy over both baselines:

| Method | Angular Error |
|---|---:|
| Our LSTM model | **7.06°** |
| HC-KTM-7 | 13.28° |
| No-prediction baseline | 24.77° |

<p align="center">
  <img src="docs/assets/final_result.png" alt="Angular prediction accuracy comparison between the LSTM network, KTM, and baseline" width="560">
</p>

The model also improves target hit rate during the later part of the movement:

<p align="center">
  <img src="docs/assets/hit_rate.png" alt="Target hit rate comparison between our model and HC-KTM" width="430">
</p>

The participant-independent model supports a plug-and-play setting for unseen users, reaching **9.97°** angular error at 40% movement and **4.64°** at 60% movement.

## Repository Layout

```text
.
|-- src/
|   |-- data_processing/      # raw trajectories -> features -> padded/partial sequences
|   `-- models/               # LSTM training, validation, cross-user evaluation, baselines
|-- scripts/
|   `-- download_dataset.py   # helper for downloading raw archives from Hugging Face
|-- docs/
|   |-- assets/               # README figures
|   |-- CODE_OVERVIEW.md      # script-by-script map
|   `-- EXTERNAL_RESOURCES.md # dataset / Drive / Unity / KTM notes
|-- data/                     # local data only; ignored except .gitkeep
|-- checkpoints/              # local .h5 models; ignored except .gitkeep
|-- outputs/                  # local results/logs; ignored except .gitkeep
|-- archives/                 # original submitted code zips for provenance
`-- predictingray.pdf         # local copy of the paper
```

## Data

The dataset is hosted on Hugging Face:

https://huggingface.co/datasets/Gilfoyle727/vr-ray-pointer-landing-pose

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

## Reproduction Workflow

The original scripts are organized as a staged pipeline:

```bash
# 1. Feature engineering from raw trajectories
python src/data_processing/preprocess.py

# 2. Optional cleaning / sequence-length inspection
python src/data_processing/para.py

# 3. Convert trial time series to fixed-width padded rows
python src/data_processing/WIdeFormat.py

# 4. Generate partial sequences for early prediction
python src/data_processing/Augumentation.py

# 5. Train the full multimodal model
python src/models/Train.py

# 6. Run validation and cross-user evaluation
python src/models/Validation.py
python src/models/CrossUser.py
python src/models/EvaluationMultiple.py
python src/models/EvaluationCrossUser.py
```

Modality ablations are provided in:

```bash
python src/models/HandTrain.py
python src/models/HMDTrain.py
python src/models/EyeTrain.py
python src/models/HandHMDTrain.py
python src/models/HandEyeTrain.py
python src/models/EyeHMDTrain.py
```

Before running, update dataset and checkpoint paths in the scripts. Many files currently point to the original local layout, such as `D:\NN\Data\...` or `../Data/...`.

## External Code and Unity Project

Large supplementary assets are not committed here. It is fine to include Google Drive links in a GitHub README as external resources, especially for large Unity projects or archival code. Make sure link sharing is set to "Anyone with the link can view".

- KTM reproduction code: [Google Drive](https://drive.google.com/file/d/1_q_RHKuCPVc0_tW1tbcZNrehqoDIUAET/view?usp=sharing)
- Unity experiment project: [Google Drive](https://drive.google.com/file/d/1KVnHJm2iyKCGZfYc8YlCnoamICQEjTBQ/view?usp=sharing)

See [docs/EXTERNAL_RESOURCES.md](docs/EXTERNAL_RESOURCES.md) for release notes and suggested wording.

## Release Notes

- This is a research-code release. Some entry points still expose hard-coded experiment ranges or local paths.
- Do not commit raw CSV data, trained `.h5` models, TensorBoard logs, or Unity `Library/` folders.
- Keep large artifacts on Hugging Face, Google Drive, Zenodo, or GitHub Releases.
- Add an explicit license before making the repository public. Code and dataset licenses can be different.

## Citation

If you use this code or dataset, please cite:

```bibtex
@inproceedings{xu2025predictingray,
  title = {Predicting Ray Pointer Landing Poses in VR Using Multimodal LSTM-Based Neural Networks},
  author = {Xu, Wenxuan and Wei, Yushi and Hu, Xuning and Stuerzlinger, Wolfgang and Wang, Yuntao and Liang, Hai-Ning},
  booktitle = {IEEE Conference on Virtual Reality and 3D User Interfaces (IEEE VR)},
  year = {2025}
}
```
