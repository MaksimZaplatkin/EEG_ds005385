# EEG ds005385 pipeline

Pipeline for OpenNeuro dataset **ds005385** (Dortmund Vital Study):
download one subject, filter 0.5–40 Hz, plot raw traces.

## Requirements

- Python 3.10+
- See `requirements.txt`
Dataset: https://openneuro.org/datasets/ds005385

Data is downloaded outside the git repository, to E:\lack\ds005385
(see .gitignore). Do not commit EEG data.

Download one subject to D:


python download_data/download_data.py

By default: SUBJECT = "001", TARGET_DIR = "E:\lack\ds005385"

Plot raw traces

python plot_raw/plot_raw.py --data-dir D:\ds005385 --subject 001 --session 1 --task EyesClosed --acq pre

Arguments:

--data-dir — path to ds005385 data (default D:\ds005385)

--subject — subject number without sub- (default 001)

--session — session (default 1)

--task — EyesClosed or EyesOpen (default EyesClosed)

--acq — pre or post (default pre)

Output: raw_sub-<subject>_ses-<session>_task-<task>_acq-<acq>.png

Pipeline notes

Band-pass filter: 0.5–40 Hz (removes DC offset from BrainAmp DC recording).

Channels picked by name: Fz, Cz, Pz, Oz, F3, F4 (fallback: first 6 if none found).

File selected explicitly by BIDS path (subject/session/task/acq), not eeg_files[0].