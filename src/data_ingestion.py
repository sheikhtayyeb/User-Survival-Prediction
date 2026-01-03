import os
import sys
import  psycopg2
import pandas as pd
from src.custom_exception import CustomException
from src.logger import get_logger
from sklearn.model_selection import train_test_split
from config.database_config import DB_CONFIG
from config.paths_config import *

logger = get_logger(__name__)

class DataIngestion:

    def __init__(self,db_params, output_dir):
        self.db_params = db_params
        self.output_dir = output_dir

        os.makedirs(self.output_dir, exist_ok=True)

    
    def connect_to_db(self):
        try:
            conn = psycopg2.connect(  host = self.db_params['host'],
                                      port = self.db_params['port'],
                                      dbname = self.db_params['dbname'],
                                      user = self.db_params['user'],
                                      password = self.db_params['password']
                                    )
            logger.info("Database connection established")
            return conn
        except Exception as e:
            logger.error(f"db connection failed {str(e)}")
            raise CustomException(str(e),sys)
    
    def extract_data(self):
        try:
            conn = self.connect_to_db()
            query = "SELECT * FROM public.titanic"
            df = pd.read_sql_query(query,conn)
            conn.close()

            logger.info("Data extracted from database completed")

            return df


        except Exception as e:
            logger.error(f"data extraction from database failed {str(e)}")
            raise CustomException(str(e),sys)

    def save_data(self, df):
        try:
            train_df , test_df = train_test_split(df,test_size=0.2, random_state=42)
            train_df.to_csv(TRAIN_PATH, index = False)
            test_df.to_csv(TEST_PATH, index = False)

            logger.info("Data splitted to train and test data and saved successfully")

        except Exception as e:
            logger.error(f"Data splitted to train and test data failed {str(e)}")
            raise CustomException(str(e),sys)
        
    def run(self):
        try:
            logger.info("... ... ... Data Ingestion pipeline started... ... ...") 
            df = self.extract_data()
            self.save_data(df)

            logger.info("... ... ...Data Ingestion pipeline successfully executed... ... ...") 

        except Exception as e:
            logger.error(f"Data Ingestion pipeline failed {str(e)}")
            raise CustomException(str(e),sys)
        

if __name__ == '__main__':
    data_loader = DataIngestion(DB_CONFIG,RAW_DIR)
    data_loader.run()
        




