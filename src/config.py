import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
SUBMISSION_DIR = os.path.join(BASE_DIR, "submissions")

TRAIN_TRANSACTION_PATH = os.path.join(DATA_DIR, "train_transaction.csv")
TRAIN_IDENTITY_PATH = os.path.join(DATA_DIR, "train_identity.csv")
TEST_TRANSACTION_PATH = os.path.join(DATA_DIR, "test_transaction.csv")
TEST_IDENTITY_PATH = os.path.join(DATA_DIR, "test_identity.csv")
SAMPLE_SUBMISSION_PATH = os.path.join(DATA_DIR, "sample_submission.csv")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(SUBMISSION_DIR, exist_ok=True)

BUILD95 = True
BUILD96 = True
USE_GPU = False # Set to True to use gpu_hist if CUDA is available
