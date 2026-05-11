# External Resources

## Dataset

Primary dataset:

https://huggingface.co/datasets/Gilfoyle727/vr-ray-pointer-landing-pose

The public dataset contains raw archives for Study 1 and Study 2. The Hugging Face preview may fail because some CSV files have extra unnamed columns, so the most reliable path is downloading the raw zip archives and running the preprocessing scripts locally.

## Google Drive Links

Yes, Google Drive links can be placed in a GitHub README. This is a common way to reference large research artifacts that do not belong in Git history.

Current links:

- KTM reproduction code: https://drive.google.com/file/d/1_q_RHKuCPVc0_tW1tbcZNrehqoDIUAET/view?usp=sharing
- Unity experiment project: https://drive.google.com/file/d/1KVnHJm2iyKCGZfYc8YlCnoamICQEjTBQ/view?usp=sharing

Before publishing, check:

- Sharing is set to "Anyone with the link can view".
- The linked folders/files include a short README or file manifest.
- The Unity project excludes generated folders such as `Library/`, `Temp/`, `Obj/`, and build artifacts if you later move it to a Git-based host.
- If the Drive artifacts have their own licenses or third-party assets, document that separately.

## Original Local Archives

The files in `archives/` are the original code zip files that were used to seed this repository. The extracted, organized code lives under `src/`.

