"""All paths and settings in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Input
RAW_CSV = ROOT / "data" / "online_retail.csv"
DATA_URL = ("https://raw.githubusercontent.com/databricks/Spark-The-Definitive-Guide/"
            "master/data/retail-data/all/online-retail-dataset.csv")
RAW_ROWS = 541_909

# Large generated files (not committed to Git)
OUTPUT = ROOT / "output"
CLEAN_SALES = OUTPUT / "clean_sales.parquet"
SEGMENT_MODEL = OUTPUT / "models" / "customer_segments_kmeans"
REPEAT_MODEL = OUTPUT / "models" / "repeat_purchase_mlp"
HIVE_WAREHOUSE = OUTPUT / "hive_warehouse"
HIVE_METASTORE = OUTPUT / "hive_metastore"
BENCHMARK_DATA = OUTPUT / "benchmark_data"

# Small results (committed to Git)
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
CHARTS = RESULTS / "charts"

# Spark
DRIVER_MEMORY = "4g"
SHUFFLE_PARTITIONS = "8"

# Models
SEED = 42
N_SEGMENTS = 4
MIN_SUPPORT = 0.02
MIN_CONFIDENCE = 0.5
PREDICTION_DAYS = 90
N_FOLDS = 5
HIDDEN_LAYERS = [32, 16, 8]
MLP_ITERATIONS = 20          # stops early: `python main.py experiments` shows why
