import logging
from pyspark.sql import SparkSession
from pyspark.sql.functions import when, col
from pyspark.ml.feature import VectorAssembler, StringIndexer
from pyspark.ml.regression import LinearRegression
from pyspark.ml.classification import DecisionTreeClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator

from config import (
    DB_URL, DB_USER, DB_PASSWORD, DB_DRIVER, FLIGHTS_TABLE,
    FEATURE_COLS, LABEL_COL, MODEL_PATH, RANDOM_SEED, SPARK_JARS
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s"
)
logger = logging.getLogger("ML_model")


def train_model():
    logger.info("Starting Spark session...")
    spark = (
        SparkSession.builder
        .appName("AirlineMLModel")
        .config("spark.jars", SPARK_JARS)
        .getOrCreate()
    )

    # --- Chargement depuis PostgreSQL ---
    logger.info("Loading cleaned data from PostgreSQL table: %s", FLIGHTS_TABLE)
    data = spark.read \
        .format("jdbc") \
        .option("url", DB_URL) \
        .option("dbtable", FLIGHTS_TABLE) \
        .option("user", DB_USER) \
        .option("password", DB_PASSWORD) \
        .option("driver", DB_DRIVER) \
        .load()
    logger.info("Rows loaded: %d", data.count())

    # --- Encodage Carrier ---
    logger.info("Encoding 'Carrier' column...")
    indexer = StringIndexer(inputCol="Carrier", outputCol="CarrierIndex")
    data = indexer.fit(data).transform(data)

    # --- Features ---
    assembler = VectorAssembler(inputCols=FEATURE_COLS, outputCol="features")
    df = assembler.transform(data.select(FEATURE_COLS + [LABEL_COL]))

    train_set, test_set = df.randomSplit([0.8, 0.2], seed=RANDOM_SEED)
    logger.info("Train size: %d | Test size: %d", train_set.count(), test_set.count())

    # --- Régression Linéaire ---
    logger.info("Training Linear Regression...")
    linreg = LinearRegression(featuresCol="features", labelCol=LABEL_COL)
    linreg = linreg.fit(train_set)
    logger.info("Coefficients: %s", linreg.coefficients)

    preds_train = linreg.evaluate(train_set).predictions.withColumn(
        "prediction", when(col("prediction") > 0.5, 1).otherwise(0)
    )
    preds_test = linreg.evaluate(test_set).predictions.withColumn(
        "prediction", when(col("prediction") > 0.5, 1).otherwise(0)
    )

    _log_metrics(preds_train, "Linear Regression - Train")
    _log_metrics(preds_test, "Linear Regression - Test")

    # --- Decision Tree ---
    logger.info("Training Decision Tree...")
    dt = DecisionTreeClassifier(featuresCol="features", labelCol=LABEL_COL)
    dt_model = dt.fit(train_set)
    predictions = dt_model.transform(test_set)

    evaluator_roc = BinaryClassificationEvaluator()
    auc = evaluator_roc.evaluate(predictions, {evaluator_roc.metricName: "areaUnderROC"})
    logger.info("Decision Tree - AUC ROC: %.4f", auc)

    evaluator_acc = MulticlassClassificationEvaluator(
        labelCol=LABEL_COL, predictionCol="prediction", metricName="accuracy"
    )
    accuracy = evaluator_acc.evaluate(predictions)
    logger.info("Decision Tree - Accuracy: %.4f", accuracy)

    # --- Sauvegarde du modèle ---
    logger.info("Saving Decision Tree model to: %s", MODEL_PATH)
    dt_model.write().overwrite().save(MODEL_PATH)
    logger.info("Model saved successfully.")

    spark.stop()
    logger.info("Spark session stopped.")


def _log_metrics(preds, label):
    cm = preds.groupBy("label", "prediction").count()
    cm.show()

    def get(l, p):
        row = cm.filter((col("label") == l) & (col("prediction") == p)).first()
        return row["count"] if row else 0

    tp, fp = get(1, 1), get(0, 1)
    fn, tn = get(1, 0), get(0, 0)
    total = tp + fp + fn + tn

    accuracy  = (tp + tn) / total if total > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0

    logger.info("%s → Accuracy: %.4f | Precision: %.4f | Recall: %.4f",
                label, accuracy, precision, recall)


if __name__ == "__main__":
    train_model()
