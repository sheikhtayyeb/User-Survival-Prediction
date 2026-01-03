import os
from src.logger import get_logger
from src.custom_exception import CustomException
import pandas as pd
from src.feature_store import RedisFeatureStore
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from config.paths_config import *
import pickle

logger = get_logger(__name__)


class ModelTraining:

    def __init__(self,feature_Store:RedisFeatureStore,
                 model_save_path ):
        self.feature_Store = feature_Store
        self.model_save_path = model_save_path
        self.model = None
        os.makedirs(MODEL_DIR, exist_ok=True)

        logger.info("... ... ... Model Training Initialized ... ... ...")

    def load_data_from_redis(self, entity_ids):
        try:
            logger.info("Loading data from Redis")
            data = []
            for entity_id in entity_ids:
                features = self.feature_Store.get_features(entity_id)
                if features:
                    data.append(features)
                else:
                    logger.warning("Features not found")
            return data
        
        except Exception as e:
            logger.error(f"Loading data from Redis failed {str(e)}")
            raise CustomException("Loading data from Redis",e)
        
    def prepare_data(self):
        try:
            entity_ids = self.feature_Store.get_all_entity_ids()
            train_entity_ids, test_entity_ids = train_test_split(entity_ids,test_size=0.2,random_state=42)
            train_data = self.load_data_from_redis(train_entity_ids)
            test_data = self.load_data_from_redis(test_entity_ids)
            
            train_df = pd.DataFrame(train_data)
            test_df = pd.DataFrame(test_data)

            x_train = train_df.drop("Survived",axis =1)
            logger.info(x_train.columns)
            x_test = test_df.drop("Survived",axis =1)
            y_train = train_df["Survived"]
            y_test = test_df["Survived"]
            logger.info("Data preparation completed")
            print(f"x_train, x_test, y_train, y_test: {x_train.shape, x_test.shape, y_train.shape, y_test.shape}")
            return x_train,y_train,x_test,y_test
        
        except Exception as e:
            logger.error(f"Data preparation failed {str(e)}")
            raise CustomException("Data preparation failed",e)
        
    def hyperparameter_tuning(self,x_train, y_train):
        try:
            param_distributions = {
                                    'n_estimators': [100, 200, 300],
                                    'max_depth': [10, 20, 30],
                                    'min_samples_split': [2, 5],
                                    'min_samples_leaf': [1, 2]
                                }
            rf = RandomForestClassifier(random_state=42)
            random_search = RandomizedSearchCV(rf,
                                                param_distributions,
                                                n_iter=10, 
                                                cv=3,
                                                scoring='accuracy',
                                                random_state=42)
            random_search.fit(x_train, y_train)

            logger.info(f"Best parameters: {random_search.best_params_}")
            return random_search.best_estimator_
        
        except Exception as e:
            logger.error(f"Hyperparameter tuning failed {str(e)}")
            raise CustomException("Hyperparameter tuning failed",e)
        

    def train_evaluate_model(self,x_train,y_train,x_test,y_test):
        try:
            logger.info("Model training started")
            best_model = self.hyperparameter_tuning(x_train,y_train)
            
            y_pred = best_model.predict(x_test)
            accuracy = accuracy_score(y_test, y_pred)

            logger.info(f"Accuracy on test data: {accuracy}")

            return accuracy,best_model
        
        except Exception as e:
            logger.error(f"Model training failed {str(e)}")
            raise CustomException("Model training failed",e)
        
    def save_model(self, best_model):
        try:
            logger.info("Saving the model")
            with  open(self.model_save_path, 'wb') as model_file:
                pickle.dump(best_model,model_file) 
            logger.info(f"Model saved successfully at: {self.model_save_path}" )
        
        except Exception as e:
            logger.error(f"Saving the model failed {str(e)}")
            raise CustomException("Saving the model failed",e)
        

    def run(self):
        try:
            logger.info("... ... ... Model training pipeline started ... ... ...")

            x_train,y_train,x_test,y_test = self.prepare_data()
            accuracy,best_model = self.train_evaluate_model(x_train,y_train,x_test,y_test)
            print("Model accuracy on test data: ",accuracy)
            self.save_model(best_model)

            logger.info("... ... ... Model training pipeline successfully executed ... ... ...")

        except Exception as e:
            logger.error(f"Model training pipeline failed {str(e)}")
            raise CustomException("Model training pipeline failed",e)
        

if __name__ == '__main__':
    feature_store = RedisFeatureStore()
    trainer = ModelTraining(feature_store,MODEL_SAVE_PATH)
    trainer.run()



        

        




            



        

        





            
        
        