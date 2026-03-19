# README
## Fraud Survival AI

A robust production-ready template based on the Kaggle IEEE-CIS Fraud Detection 1st place solution.

## Project Structure
- `data/` : Place your Kaggle CSVs here (`train_transaction.csv`, `train_identity.csv`, etc.).
- `src/` : Modular python code for configuration, preprocessing, and model training.
- `models/` : XGBoost checkpoints are saved here during training.
- `submissions/` : Holds the submission CSVs to upload to Kaggle.
- `app.py` : A premium glassmorphism Streamlit UI to present the models and run a demo inference.

## Getting Started
1. **Install dependencies**:
`pip install -r requirements.txt`

2. **Download Kaggle Dataset**:
Make sure to download the dataset from [Kaggle](https://www.kaggle.com/c/ieee-fraud-detection/data) and place `train_transaction.csv`, `train_identity.csv`, `test_transaction.csv`, `test_identity.csv` and `sample_submission.csv` in the `data/` directory.

3. **Train the model**:
`python -m src.train`
This will parse the data, build features, train the models using GroupKFold, and save models + submission CSVs.

4. **Run the Dashboard**:
`streamlit run app.py`
This will host a local web application to view project details.
