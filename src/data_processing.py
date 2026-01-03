import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from src.feature_store import RedisFeatureStore
from src.logger import get_logger
from src.custom_exception import CustomException
from config.paths_config import *


logger = get_logger(__name__)

class DataProcessing:

    def __init__(self, train_data_path,test_data_path, feature_store: RedisFeatureStore):
        self.train_data_path = train_data_path
        self.test_data_path = test_data_path
        self.data = None
        self.test_data = None
        self.x_train = None
        self.y_train = None
        self.x_test = None
        self.y_test = None

        self.X_resampled = None
        self.y_resampled = None

        self.feature_store = feature_store

        logger.info("... ... ... Data processing is initilized... ... ...")

    def load(self):
        try:
            self.data = pd.read_csv(self.train_data_path)
            self.test_data = pd.read_csv(self.test_data_path)

            logger.info(" Data loading successfully")

        except Exception as e:
            logger.error(f"Data loading failed: {str(e)}")
            raise CustomException("Data loading failed",e)

    def preprocess_data(self):
        try:
            self.data['Age'] = self.data['Age'].fillna(self.data['Age'].median())
            self.data['Embarked'] = self.data['Embarked'].fillna(self.data['Embarked'].mode()[0])
            self.data['Fare'] = self.data['Fare'].fillna(self.data['Fare'].median())
            self.data['Sex'] = self.data['Sex'].map({'male': 0, 'female': 1})
            self.data['Embarked'] = self.data['Embarked'].astype('category').cat.codes
           
            
            self.data['Familysize'] = self.data['SibSp'] + self.data['Parch'] + 1
            self.data['Isalone'] = (self.data['Familysize'] == 1).astype(int)
            self.data['HasCabin'] = self.data['Cabin'].notnull().astype(int)
            self.data['Title'] = self.data['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False).map( {'Mr': 0, 'Miss': 1, 'Mrs': 2, 'Master': 3, 'Rare': 4} ).fillna(4)
            self.data['Pclass_Fare'] = self.data['Pclass'] * self.data['Fare']
            self.data['Age_Fare'] = self.data['Age'] * self.data['Fare']

            logger.info("Data preprocessing done")

        except Exception as e:
            logger.error(f"Data preprocessing failed: {str(e)}")
            raise CustomException("Data preprocessing failed",e)

    def handle_imbalance_data(self):
        try:
            logger.info("handling imbalance in dataset")
            X = self.data[['Pclass', 'Sex', 'Age', 'Fare', 'Embarked', 'Familysize', 'Isalone', 'HasCabin', 'Title', 'Pclass_Fare', 'Age_Fare']]
            y = self.data['Survived'] 
            smote = SMOTE(random_state=42)
            self.X_resampled, self.y_resampled = smote.fit_resample(X, y)

        except Exception as e:
            logger.error(f"handling imbalance in dataset failed: {str(e)}")
            raise CustomException("handling imbalance in dataset failed",e)


    def store_feature_in_redis(self):
        try:
            batch_data = {}
            for idx, row in self.data.iterrows():
                entity_id = row["PassengerId"]
                features = {
                    'Pclass' : row['Pclass'],
                    'Age' : row['Age'],
                    'Fare': row['Fare'],
                    'Sex': row['Sex'],
                    'Embarked' : row['Embarked'],
                    'Familysize': row['Familysize'],
                    'Isalone': row['Isalone'],
                    'HasCabin' : row['HasCabin'],
                    'Title': row['Title'],
                    'Pclass_Fare': row['Pclass_Fare'],
                    'Age_Fare': row['Age_Fare'],
                    'Survived': row['Survived']

                }
                batch_data[entity_id] = features

            self.feature_store.store_batch_features(batch_data)

            logger.info("Data has been loaded into Feature store")
        
        except Exception as e:
            logger.error(f"Failed to load data in feature store: {e}")
            raise CustomException(str(e),e)    

    def retrive_feature_redis_store(self, entity_id):
        features = self.feature_store.get_features(entity_id)
        if features:
            return features
        return None
    
    def run(self):
        try:
            logger.info("... ... ...Data processing pipeline started... ... ... ")
            self.load()
            self.preprocess_data()
            self.handle_imbalance_data()
            self.store_feature_in_redis()

            logger.info('... ... ...Data processing pipeline succesfully executed... ... ... ')
        
        except Exception as e:
            logger.error(f"Data processing pipeline failed: {e}")
            raise CustomException('Data processing pipeline',e)  


if __name__ == '__main__':
    feature_store = RedisFeatureStore()
    data_processor = DataProcessing(TRAIN_PATH,TEST_PATH,feature_store)
    data_processor.run()

    print(data_processor.retrive_feature_redis_store(entity_id=734))




        
