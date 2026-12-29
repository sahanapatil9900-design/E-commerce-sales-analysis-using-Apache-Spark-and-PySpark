"""Creates the Spark session used by every step."""
import os
import re
import shutil
import subprocess
import sys

from pyspark.sql import SparkSession

from src import config


def check_java():
    """PySpark 4 needs Java 17 or newer. Stop early with a clear message if it is missing."""
    home = os.environ.get("JAVA_HOME")
    java = os.path.join(home, "bin", "java") if home else shutil.which("java")
    if not java:
        sys.exit("Java was not found. Install Java 17 or 21, then try again (see README.md).")
    text = subprocess.run([java, "-version"], capture_output=True, text=True).stderr
    version = re.search(r'version "(\d+)', text)
    if version and int(version.group(1)) < 17:
        sys.exit(f"Java {version.group(1)} is too old. PySpark 4 needs Java 17 or 21.")


def get_spark(app_name="ECommerceSalesAnalysis", cores="*", hive=False):
    """Start Spark in local mode. With hive=True, also open the bundled Hive metastore."""
    check_java()
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    builder = (SparkSession.builder.appName(app_name)
               .master(f"local[{cores}]")
               .config("spark.driver.memory", config.DRIVER_MEMORY)
               .config("spark.sql.shuffle.partitions", config.SHUFFLE_PARTITIONS)
               .config("spark.sql.adaptive.enabled", "true")
               .config("spark.sql.session.timeZone", "UTC")
               .config("spark.ui.showConsoleProgress", "false"))
    if hive:
        builder = (builder
                   .config("spark.sql.warehouse.dir", config.HIVE_WAREHOUSE.as_posix())
                   .config("spark.hadoop.javax.jdo.option.ConnectionURL",
                           f"jdbc:derby:;databaseName={config.HIVE_METASTORE.as_posix()};create=true")
                   .config("spark.hadoop.hive.exec.dynamic.partition.mode", "nonstrict")
                   .enableHiveSupport())
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark
