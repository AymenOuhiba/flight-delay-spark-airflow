# ✈️ Flight Delay Prediction — Data Engineering Pipeline

## The story behind this project

> *"After spending 8 hours stuck in an airport due to a delayed flight, with no clear explanation from the airline, I asked myself a simple question: can we predict these delays before they happen?"*

This project was born out of that frustration. The goal: build a complete data pipeline, from raw ingestion to ML prediction, to answer that question using real-world data.

---

## Overview

This project implements an **end-to-end Data Engineering pipeline** on US airline flight data. It predicts whether a flight will be delayed by more than 15 minutes at arrival, with each step automatically orchestrated by Apache Airflow.

```
Kaggle API  →  PySpark (cleaning)  →  PostgreSQL  →  ML Model  →  Prediction
                                           ↑
                                    Data Quality Check
```

---

## Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Apache Airflow DAG                        │
│                      (scheduled every night)                     │
│                                                                  │
│  ┌─────────────┐    ┌──────────────┐    ┌──────────────────────┐│
│  │   Task 1    │    │   Task 2     │    │       Task 3         ││
│  │  Ingestion  │───▶│ Data Quality │───▶│   Visualisation      ││
│  │ + Cleaning  │    │    Check     │    │                      ││
│  └─────────────┘    └──────────────┘    └──────────────────────┘│
│         │                                          │             │
│         ▼                                          ▼             │
│  ┌─────────────┐                        ┌──────────────────────┐│
│  │ PostgreSQL  │                        │       Task 4         ││
│  │    Table    │───────────────────────▶│   ML Model Training  ││
│  │flights_clean│                        │  (Decision Tree +    ││
│  └─────────────┘                        │  Linear Regression)  ││
│                                         └──────────────────────┘│
└─────────────────────────────────────────────────────────────────┘
```

---

## Tech Stack

| Tool | Role | Why this choice |
|---|---|---|
| **PySpark** | Data processing | Scalable to millions of rows |
| **Apache Airflow** | Orchestration | Scheduling, monitoring, automatic retry |
| **PostgreSQL** | Storage | Robust relational database |
| **Docker** | Infrastructure | Reproducible environment |
| **Kaggle API** | Data ingestion | Automated dataset download |
| **Spark MLlib** | Machine Learning | Native distributed ML within Spark |
| **Matplotlib / Pandas** | Visualisation | Exploratory analysis of delays |

---

## Project Structure

```
flight-delay-spark-airflow/
│
├── Script/
│   ├── config.py              # Centralized configuration (DB, paths, ML params)
│   ├── Data_preparation.py    # Kaggle ingestion + PySpark cleaning + PostgreSQL storage
│   ├── data_quality.py        # 5 automated data quality checks
│   ├── ML_model.py            # Linear Regression + Decision Tree training
│   └── visualisation.py       # Matplotlib charts (delays by day, carrier...)
│
├── airflow-workspace/
│   ├── dags/
│   │   └── AirFlow_Take_exam.py   # Main DAG (4 tasks)
│   └── docker-compose.yaml        # Full Airflow + PostgreSQL + Redis infrastructure
│
├── Take_exam_data/
│   └── airports.csv           # US airports reference data
│
├── lib/
│   └── postgresql-42.6.0.jar  # PostgreSQL JDBC driver for Spark
│
└── README.md
```

---

## Pipeline Details

### 1. Ingestion & Cleaning (`Data_preparation.py`)

- Automatic download from **Kaggle API** (`usdot/flight-delays`)
- PySpark cleaning steps:
  - Duplicate removal
  - Invalid value filtering (DayofMonth > 31, etc.)
  - Missing value handling
  - Column type casting
- Join with airports reference table
- **Label creation**: `1` if delay > 15 min, `0` otherwise
- Save to **PostgreSQL** (`flights_cleaned`)

### 2. Data Quality Check (`data_quality.py`)

5 automated checks before any ML processing:

```
✅ Check 1 : Minimum row count (> 1000)
✅ Check 2 : All required columns present
✅ Check 3 : Zero null values in critical columns
✅ Check 4 : Label values are only 0 or 1
✅ Check 5 : Label distribution (detects class imbalance)
```
> If any check fails → the pipeline stops and Airflow alerts. The model is never trained on corrupted data.

### 3. ML Models (`ML_model.py`)

Two models trained and compared:

| Model | Usage | Key Metric |
|---|---|---|
| **Linear Regression** | Fast baseline | Accuracy, Precision, Recall |
| **Decision Tree** | Main model | AUC ROC, Accuracy |

Features used:
```python
["DayofMonth", "DayOfWeek", "CarrierIndex", "OriginAirportID", "DestAirportID", "DepDelay"]
```

The Decision Tree model is saved after each run for reuse.

---

## Dataset

- **Source**: [US Flight Delays — Kaggle](https://www.kaggle.com/datasets/usdot/flight-delays)
- **Volume**: ~5 million flights
- **Period**: 2015
- **Files**: `flights.csv` (flights) + `airports.csv` (US airports)

---

## Getting Started

### Prerequisites
- Docker & Docker Compose
- Python 3.8+
- Kaggle account with API token

### 1. Set up Kaggle credentials
Download `kaggle.json` from your Kaggle profile and place it in:
```
~/.kaggle/kaggle.json
```

### 2. Start the infrastructure
```bash
cd airflow-workspace
docker-compose up -d
```

### 3. Open Airflow UI
```
http://localhost:8080
login    : airflow
password : airflow
```

### 4. Trigger the DAG
In the Airflow UI, enable the **`Take_Exam`** DAG and trigger a first manual run.

### 5. (Optional) Run scripts directly
```bash
cd Script
pip install pyspark kaggle pandas matplotlib
python Data_preparation.py   # Ingestion + cleaning
python data_quality.py       # Quality checks
python ML_model.py           # ML training
```

---

## Skills Demonstrated

- Building a **production-ready data pipeline** from scratch
- Large-scale data processing with **PySpark**
- Pipeline orchestration and scheduling with **Apache Airflow**
- Data storage in a **relational database** via JDBC
- Implementing **data quality checks**
- **Distributed Machine Learning** with Spark MLlib
- Containerization with **Docker**

---

## Author

**AymenOu** — Data Engineer
Personal project inspired by a real-world experience: predicting flight delays after spending 8 hours waiting at an airport with no explanation from the airline.
