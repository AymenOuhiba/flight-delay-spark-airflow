import logging
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, when

from config import (
    DB_URL, DB_USER, DB_PASSWORD, DB_DRIVER, FLIGHTS_TABLE,
    FEATURE_COLS, LABEL_COL, SPARK_JARS
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s"
)
logger = logging.getLogger("Data_quality")

REQUIRED_COLUMNS = FEATURE_COLS + [LABEL_COL]
MIN_ROW_COUNT = 1000


def check_data_quality():
    logger.info("Starting data quality checks...")

    spark = (
        SparkSession.builder
        .appName("DataQualityCheck")
        .config("spark.jars", SPARK_JARS)
        .getOrCreate()
    )

    # Lire depuis PostgreSQL
    logger.info("Reading table '%s' from PostgreSQL...", FLIGHTS_TABLE)
    df = spark.read \
        .format("jdbc") \
        .option("url", DB_URL) \
        .option("dbtable", FLIGHTS_TABLE) \
        .option("user", DB_USER) \
        .option("password", DB_PASSWORD) \
        .option("driver", DB_DRIVER) \
        .load()

    errors = []

    # Check 1 : nombre de lignes minimum
    row_count = df.count()
    logger.info("Row count: %d", row_count)
    if row_count < MIN_ROW_COUNT:
        errors.append(f"Too few rows: {row_count} (minimum: {MIN_ROW_COUNT})")

    # Check 2 : colonnes obligatoires présentes
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing columns: {missing_cols}")
    else:
        logger.info("All required columns present.")

    # Check 3 : valeurs nulles dans les colonnes critiques
    null_counts = df.select([
        count(when(col(c).isNull(), c)).alias(c) for c in REQUIRED_COLUMNS
    ]).collect()[0].asDict()

    for col_name, null_count in null_counts.items():
        if null_count > 0:
            errors.append(f"Column '{col_name}' has {null_count} null values")
        else:
            logger.info("Column '%s': no nulls.", col_name)

    # Check 4 : label uniquement 0 ou 1
    invalid_labels = df.filter(~col(LABEL_COL).isin(0, 1)).count()
    if invalid_labels > 0:
        errors.append(f"Label column has {invalid_labels} invalid values (expected 0 or 1)")
    else:
        logger.info("Label column values are valid (0 and 1 only).")

    # Check 5 : distribution du label (détecte un dataset trop déséquilibré)
    label_dist = df.groupBy(LABEL_COL).count().collect()
    for row in label_dist:
        ratio = row["count"] / row_count * 100
        logger.info("Label %s: %d rows (%.1f%%)", row[LABEL_COL], row["count"], ratio)

    # Résultat final
    spark.stop()

    if errors:
        error_msg = "\n".join(errors)
        logger.error("Data quality checks FAILED:\n%s", error_msg)
        raise ValueError(f"Data quality checks failed:\n{error_msg}")

    logger.info("All data quality checks PASSED.")


if __name__ == "__main__":
    check_data_quality()
