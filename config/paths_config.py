
import os

RAW_DIR = 'artifacts/raw'
PROCESS_DIR = 'artifacts/processed'
MODEL_DIR = 'artifacts/model'

TRAIN_PATH = os.path.join(RAW_DIR, 'titanic_train.csv')
TEST_PATH = os.path.join(RAW_DIR, 'titanic_test.csv')

MODEL_SAVE_PATH = os.path.join(MODEL_DIR,'model.pk')