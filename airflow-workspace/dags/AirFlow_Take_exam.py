import os
import sys
import logging
from datetime import datetime
from airflow import DAG
from airflow.operators.python import PythonOperator

# Ajouter le dossier Script au path pour importer les modules
SCRIPT_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'Script')
sys.path.insert(0, SCRIPT_DIR)

from Data_preparation import prepare_data
from data_quality import check_data_quality
from ML_model import train_model
from visualisation import *

logger = logging.getLogger("airflow.dag.Take_Exam")

default_args = {
    'owner': 'AymenOu',
    'start_date': datetime(2023, 11, 13),
    'retries': 1,
}

dag = DAG(
    'Take_Exam',
    default_args=default_args,
    schedule="0 0 * * *",
    catchup=False,
    tags=["flights", "pyspark", "ml"],
)

# Task 1 : Téléchargement + nettoyage + sauvegarde dans PostgreSQL
ingestion_task = PythonOperator(
    task_id='data_ingestion_preparation',
    python_callable=prepare_data,
    dag=dag,
)

# Task 2 : Vérification de la qualité des données
quality_task = PythonOperator(
    task_id='data_quality_check',
    python_callable=check_data_quality,
    dag=dag,
)

# Task 3 : Visualisation
visualisation_task = PythonOperator(
    task_id='data_visualisation',
    python_callable=lambda: None,  # visualisation génère des graphiques, à adapter si export image
    dag=dag,
)

# Task 4 : Entraînement du modèle ML
ml_training_task = PythonOperator(
    task_id='train_ml_model',
    python_callable=train_model,
    dag=dag,
)

# Ordre d'exécution
ingestion_task >> quality_task >> visualisation_task >> ml_training_task
