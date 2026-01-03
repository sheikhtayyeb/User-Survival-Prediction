from airflow import DAG
from airflow.providers.google.cloud.transfers.gcs_to_local import GCSToLocalFilesystemOperator
from airflow.providers.google.cloud.operators.gcs import GCSListObjectsOperator
from airflow.operators.python import PythonOperator
from airflow.hooks.base import BaseHook
from datetime import datetime
import pandas as pd
import sqlalchemy

def load_to_sql(file_path):
    """Load CSV file to PostgreSQL database"""
    conn = BaseHook.get_connection('postgres_default')
    
    # Build connection string from Airflow connection
    connection_string = f"postgresql+psycopg2://{conn.login}:{conn.password}@{conn.host}:{conn.port}/{conn.schema}"
    print(f"Connecting to database at {conn.host}:{conn.port}/{conn.schema}")
    
    engine = sqlalchemy.create_engine(connection_string)
    df = pd.read_csv(file_path)
    df.to_sql(name="titanic", con=engine, if_exists="replace", index=False)

# Define the DAG
with DAG(
    dag_id="extract_titanic_data",
    schedule=None,  # Changed from schedule_interval
    start_date=datetime(2025, 1, 1),  # Updated to recent date
    catchup=False,
    tags=["gcp", "etl"],
) as dag:

    # Extract step - List files in GCS bucket
    list_files = GCSListObjectsOperator(
        task_id="list_files",
        bucket="mlops-project-1-rhic",
        gcp_conn_id="google_cloud_default",  # Added connection ID
    )

    # Download file from GCS to local filesystem
    download_file = GCSToLocalFilesystemOperator(
        task_id="download_file",
        bucket="mlops-project-1-rhic", 
        object_name="mlops-project-3-rhic/Titanic-Dataset.csv", 
        filename="/tmp/Titanic-Dataset.csv",
        gcp_conn_id="google_cloud_default",  # Added connection ID
    )

    # Transform and load data to PostgreSQL
    load_data = PythonOperator(
        task_id="load_to_sql",
        python_callable=load_to_sql,
        op_kwargs={"file_path": "/tmp/Titanic-Dataset.csv"}
    )

    # Define task dependencies
    list_files >> download_file >> load_data