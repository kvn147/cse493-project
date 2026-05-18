# LRS3 Data Acquisition & Bose/RAVEN Setup

## 1. LRS3-TED Dataset
LRS3-TED is a large-scale dataset for visual and audio-visual speech recognition.
- **Official Source**: [VGG Oxford LRS3](https://www.robots.ox.ac.uk/~vgg/data/lip_reading/lrs3.html)
- **Acquisition Process**:
    1. Register on the website.
    2. Sign the User License Agreement (EULA).
    3. Once approved, you will receive download links.
- **Structure**:
    ```
    lrs3/
    ├── trainval/
    ├── test/
    └── pretrain/
    ```
    Each sample consists of an `.mp4` video and a corresponding `.txt` file with the transcript.

## 2. Bose/RAVEN Setup
The Bose/RAVEN repository provides the real-time audio-visual speech enhancement system.
- **Repository**: `https://github.com/Bose/RAVEN`
- **Setup Steps**:
    1. `git clone --recursive https://github.com/Bose/RAVEN.git`
    2. `cd RAVEN`
    3. Install additional dependencies listed in their `README.md`.
    4. Download pretrained weights (AV-HuBERT, TalkNet) as directed by the repo.

## 3. Dummy Data for Pipeline Testing
Since LRS3 requires a license, use the following structure for initial pipeline validation:
- Place a sample `.mp4` video in a `data/` folder.
- Run `extract_facial_au.py` to get visual features.
- Run `simulate_muffled_audio.py` to get degraded audio.
- Run `evaluate_metrics.py` to compare clean vs. muffled audio.
