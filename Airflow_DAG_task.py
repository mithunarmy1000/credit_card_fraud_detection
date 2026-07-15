from ETL_pipeline import extract,transform,load
from sqlalchemy import create_engine
from kagglehub import dataset_download
import pandas as pd
from airflow import DAG
from airflow.providers.standard.operators.python import PythonOperator
from datetime import datetime

engine = create_engine(
    "mysql+pymysql://root:mithun12345@localhost:3306/fraud_detection"
)


def extract_task(ti):
    df=extract()
    ti.xcom_push(key="data",value=df.to_json(orient="records"))


def transform_task(ti):
    data=ti.xcom_pull(key="data",task_ids="transform_data")
    df=pd.read_json(data)
    df=transform(df)
    ti.xcom_push(key="data",value=df.to_json(orient="records"))


def load_task(ti):
    data=ti.xcom_pull(key="data",task_ids="load_data")
    df=pd.read_json(data)
    load(df)

dag=DAG(
    dag_id="credit_card_transactions",
    start_date= datetime(2026, 7, 15),
    schedule="@daily",
    catchup=False
)

#batch wise working functions


extract_data = PythonOperator(
    task_id="extract_data",
    python_callable=extract_task,
    dag=dag,
)

transform_data = PythonOperator(
    task_id="transform_data",
    python_callable=transform_task,
    dag=dag,
)

load_data = PythonOperator(
    task_id="load_data",
    python_callable=load_task,
    dag=dag,
)

extract_data >> transform_data >> load_data
