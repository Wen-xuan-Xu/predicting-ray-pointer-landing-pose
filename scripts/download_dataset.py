"""Download raw dataset archives from Hugging Face.

The Hugging Face dataset viewer may fail for this dataset because CSV schemas
are not identical across all raw files. Downloading the raw archives is the
most reliable starting point for reproducing the preprocessing pipeline.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download


REPO_ID = "Gilfoyle727/vr-ray-pointer-landing-pose"
FILES = [
    "Study1_Raw.zip",
    "Study2_Raw.zip",
    "Dataprocessing_code.zip",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/raw", help="Output directory")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for filename in FILES:
        path = hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            filename=filename,
            local_dir=out_dir,
            local_dir_use_symlinks=False,
        )
        print(f"Downloaded {filename} -> {path}")


if __name__ == "__main__":
    main()
