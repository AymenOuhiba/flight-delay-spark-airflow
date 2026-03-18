import os

# --- Kaggle ---
KAGGLE_DATASET = "usdot/flight-delays"
DATA_DIR = "Take_exam_data"
FLIGHTS_CSV = os.path.join(DATA_DIR, "flights.csv")
AIRPORTS_CSV = os.path.join(DATA_DIR, "airports.csv")

# --- PostgreSQL ---
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "airflow")
DB_USER = os.getenv("DB_USER", "airflow")
DB_PASSWORD = os.getenv("DB_PASSWORD", "airflow")
DB_URL = f"jdbc:postgresql://{DB_HOST}:{DB_PORT}/{DB_NAME}"
DB_DRIVER = "org.postgresql.Driver"

# Table cible dans PostgreSQL
FLIGHTS_TABLE = "flights_cleaned"

# --- Spark ---
SPARK_JARS = os.getenv("SPARK_JARS", os.path.join(os.path.dirname(__file__), '..', 'lib', 'postgresql-42.6.0.jar'))

# --- ML ---
MODEL_PATH = os.path.join(DATA_DIR, "dt_model")
FEATURE_COLS = ["DayofMonth", "DayOfWeek", "CarrierIndex", "OriginAirportID", "DestAirportID", "DepDelay"]
LABEL_COL = "label"
RANDOM_SEED = 42
