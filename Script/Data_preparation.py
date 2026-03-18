import os
import logging
import kaggle
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, when, count

from config import (
    KAGGLE_DATASET, DATA_DIR, FLIGHTS_CSV, AIRPORTS_CSV,
    DB_URL, DB_USER, DB_PASSWORD, DB_DRIVER, FLIGHTS_TABLE, SPARK_JARS
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s"
)
logger = logging.getLogger("Data_preparation")


def download_data():
    if os.path.exists(FLIGHTS_CSV):
        logger.info("Dataset already downloaded, skipping.")
        return

    logger.info("Downloading dataset from Kaggle: %s", KAGGLE_DATASET)
    os.makedirs(DATA_DIR, exist_ok=True)
    kaggle.api.authenticate()
    kaggle.api.dataset_download_files(KAGGLE_DATASET, path=DATA_DIR, unzip=True)
    logger.info("Download complete.")


def prepare_data():
    download_data()

    logger.info("Starting Spark session...")
    spark = (
        SparkSession.builder
        .appName("AirlineDataPreparation")
        .config("spark.jars", SPARK_JARS)
        .getOrCreate()
    )

    # --- Chargement ---
    logger.info("Loading flights.csv and airports.csv...")
    data = spark.read.csv(FLIGHTS_CSV, header=True, inferSchema=True)
    df_airports = spark.read.csv(AIRPORTS_CSV, header=True, inferSchema=True)
    logger.info("Flights rows loaded: %d", data.count())

    # --- Valeurs manquantes ---
    missing = data.select([count(when(col(c).isNull(), c)).alias(c) for c in data.columns])
    logger.info("Missing values per column:")
    missing.show()

    # --- Nettoyage ---
    logger.info("Cleaning data...")
    df = data.dropDuplicates()
    df = df.filter((col("DayofMonth") >= 1) & (col("DayofMonth") <= 31))
    df = df.filter((col("DayOfWeek") >= 1) & (col("DayOfWeek") <= 7))
    df = df.na.fill(0, subset=["ArrDelay", "DepDelay"])
    df = df.withColumn("DepDelay", col("DepDelay").cast("int"))
    df = df.withColumn("ArrDelay", col("ArrDelay").cast("int"))
    logger.info("Rows after cleaning: %d", df.count())

    # --- Jointure avec les aéroports ---
    logger.info("Joining with airports table...")
    df = df.join(df_airports, df["OriginAirportID"] == df_airports["airport_id"], "left")

    # --- Analyse temporelle ---
    logger.info("Running temporal analysis...")
    df.groupBy("DayofMonth", "DayOfWeek").agg(avg("ArrDelay")).show(10)

    # --- Sélection finale + création du label ---
    df = df.select(
        "DayofMonth", "DayOfWeek", "Carrier",
        "OriginAirportID", "DestAirportID", "DepDelay",
        (col("ArrDelay") > 15).cast("int").alias("label")
    )
    logger.info("Final dataset sample:")
    df.show(10)

    # --- Sauvegarde dans PostgreSQL ---
    logger.info("Saving cleaned data to PostgreSQL table: %s", FLIGHTS_TABLE)
    df.write \
        .format("jdbc") \
        .option("url", DB_URL) \
        .option("dbtable", FLIGHTS_TABLE) \
        .option("user", DB_USER) \
        .option("password", DB_PASSWORD) \
        .option("driver", DB_DRIVER) \
        .mode("overwrite") \
        .save()
    logger.info("Data successfully saved to PostgreSQL.")

    spark.stop()
    logger.info("Spark session stopped.")


if __name__ == "__main__":
    prepare_data()
