# CodeAlpha — Emotion Recognition from Speech

A standalone CodeAlpha Task 2 project using speech signal processing, MFCC features, and a CNN to estimate emotion labels from speech recordings.

**This repository is independent of `CodeAlpha_CreditScoringModel`. Do not combine the two projects.**

## Task objective

Recognize speech emotion classes such as happy, angry, and sad from audio. The project extracts Mel-Frequency Cepstral Coefficients (MFCCs) and uses a Convolutional Neural Network (CNN).

## Dataset

This starter implementation expects the **RAVDESS speech audio** dataset. Obtain it from the official RAVDESS project page:

https://zenodo.org/record/1188976

Review the dataset's license and terms before use. Download and extract the speech audio files under `data/raw/`, preserving the actor folders and original WAV filenames. The loader expects the speech audio naming convention with seven hyphen-separated fields.

The RAVDESS emotion codes used are:
`01 neutral`, `02 calm`, `03 happy`, `04 sad`, `05 angry`, `06 fearful`, `07 disgust`, `08 surprised`.

Do not place TESS or EMO-DB recordings in this directory without first implementing and documenting their separate label parsers and compatible label mapping.

## Setup in VS Code

1. Install Python 3.10 or 3.11.
2. Open this project folder in VS Code.
3. Create and activate a virtual environment:

   **Windows PowerShell**
   ```powershell
   py -3.11 -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

   **macOS/Linux**
   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   ```

4. Install dependencies:
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

5. Put the extracted RAVDESS speech WAV files in `data/raw/`.

## Train and evaluate

```bash
python train.py
```

Training creates the trained model and metadata in `models/`, evaluation metrics in `reports/evaluation_metrics.json`, and plots in `reports/figures/`.

```bash
python evaluate.py
```

## Run the application

```bash
streamlit run app.py
```

Or predict from a WAV file in the terminal:

```bash
python predict.py path/to/your_speech.wav
```

The application requires a trained model. Train it before starting the prediction interface.

## Architecture

- `src/audio/`: consistent waveform preprocessing and MFCC extraction.
- `src/data/`: RAVDESS dataset loading and label parsing.
- `src/models/`: CNN model definition.
- `src/inference/`: model metadata and prediction helper.
- `train.py`: actor-grouped train/validation/test split, model training, and test evaluation.
- `evaluate.py`: displays saved evaluation metrics.
- `predict.py`: command-line prediction.
- `app.py`: Streamlit upload interface.
- `tests/`: basic unit tests.

## Run tests

```bash
pytest -q
```

## Important limitations

This is an educational prototype. RAVDESS contains acted emotional speech and may not represent everyday speech, all speakers, languages, accents, or recording conditions. Predictions can be wrong and must not be treated as definitive judgments about a person's feelings or used for hiring, healthcare, policing, or other consequential decisions.

Metrics are generated from the actual held-out test split when training runs; no performance figures are claimed in advance.
