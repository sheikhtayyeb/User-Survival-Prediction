from src.feature_store import RedisFeatureStore
from src.data_ingestion import DataIngestion
from src.data_processing import DataProcessing
from src .model_training import ModelTraining

from config.database_config import *
from config.paths_config import *


if __name__ == '__main__':
    data_loader = DataIngestion(DB_CONFIG,RAW_DIR)
    data_loader.run()
    feature_store = RedisFeatureStore()
    data_processor = DataProcessing(TRAIN_PATH,TEST_PATH,feature_store)
    data_processor.run()
    trainer = ModelTraining(feature_store,MODEL_SAVE_PATH)
    trainer.run()
