# E-Commerce Sales Analysis Using Apache Spark and PySpark

A complete sales analysis of a UK online gift store, built with Apache Spark. It cleans 541,909 raw transaction rows, loads them into a Hive table, and answers four business questions:

| Question | Method | Answer |
| --- | --- | --- |
| When and where do we sell? | Spark SQL | 35.8% of sales come in September to November; 84.8% come from the UK |
| Who are our best customers? | RFM + K-Means | 16.2% of customers bring in 64.3% of customer revenue |
| What is bought together? | FP-Growth | 93 rules, nearly all linking designs of the same product |
| Who will buy again in 90 days? | Neural network | 96.1% of the top-ranked tenth did, against 57.0% of all customers |

![Monthly sales](results/charts/monthly_sales.png)

## How it works

```mermaid
flowchart TD
    A["Online Retail CSV<br/>541,909 rows"] --> B["Load and audit<br/>data_cleaning.py"]
    B --> C["Clean and pair cancelled orders<br/>data_cleaning.py"]
    C --> D[("Parquet<br/>519,795 rows")]
    D --> E[("Hive table<br/>ORC, 13 partitions")]
    D --> F["Sales trends<br/>sales_analytics.py"]
    D --> G["Customer segments<br/>customer_segmentation.py"]
    D --> H["Product rules<br/>market_basket.py"]
    C --> I["Neural network<br/>repeat_purchase.py"]
    F & G & H & I --> J["results/<br/>tables, numbers, charts"]
```

**The most important cleaning step:** when a customer cancels an order, the file keeps both the order and the cancellation. Deleting only the cancellation leaves a sale that never happened. One such order, for 80,995 paper birds worth £168,470, would otherwise be the second best-selling product of the year. The code pairs each cancellation with the sale it reverses and removes both.

## Project structure

```
main.py                        runs the project, or any single step
src/
  config.py                    paths and settings
  spark_session.py             starts Spark (and Hive)
  download.py                  downloads the dataset
  data_cleaning.py             load, audit and clean
  hive_warehouse.py            Hive table in ORC format, partitioned by month
  sales_analytics.py           Spark SQL queries
  customer_segmentation.py     RFM and K-Means
  market_basket.py             FP-Growth
  repeat_purchase.py           neural network and comparison models
  benchmark.py                 speed test up to 20.8 million rows
  charts.py                    draws the charts
  results.py                   saves the numbers and tables
notebooks/                     the same analysis step by step, with output
tests/                         automatic tests
results/                       numbers (.json), tables (.csv) and charts (.png)
docs/                          project report
data/, output/                 dataset and large generated files (not in Git)
```

## Set up

You need **Python 3.10 or newer** and **Java 17 or 21**. PySpark 4 does not work with Java 8 or 11.

### Windows

Spark cannot write files on plain Windows without extra Hadoop programs, so the simplest way is Ubuntu inside Windows (WSL). In PowerShell, run `wsl --install`, restart, open **Ubuntu** from the Start menu, and follow the Linux steps below.

### Linux (Ubuntu) and WSL

```bash
sudo apt update
sudo apt install -y openjdk-17-jdk python3-venv git
```

### macOS

```bash
brew install openjdk@17
export JAVA_HOME="$(brew --prefix openjdk@17)"
```

### Then, on every system

Open a terminal in the project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python main.py                 # everything: about 4 minutes on 2 cores
```

The first run downloads the dataset (45 MB). You can also run single steps:

```bash
python main.py clean           # audit and clean the raw data
python main.py hive            # load the Hive table
python main.py sales           # Spark SQL analysis
python main.py segments        # K-Means
python main.py basket          # FP-Growth
python main.py predict         # neural network
python main.py charts          # draw the charts
python main.py experiments     # optional: training length and network depth
python main.py benchmark       # optional: speed test
```

`clean` must run before the other analysis steps.

To open the notebook: `jupyter notebook notebooks/ecommerce_sales_analysis.ipynb`

## Test

```bash
python -m pytest
```

The tests check the cleaning rules on small examples, check that the neural network never sees data from after the cut-off date, and check that the saved results match the numbers in the report.

## Results

### Customer segments

![Customer segments](results/charts/customer_segments.png)

### Will the customer buy again?

Five-fold cross-validation on 3,364 customers:

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Always predict "will buy" (baseline) | 57.0% | 57.0% | 100.0% | 0.726 | 0.500 |
| Logistic Regression | 68.2% | 72.5% | 71.2% | 0.718 | 0.749 |
| Random Forest | 67.8% | 72.6% | 69.9% | 0.712 | 0.750 |
| Gradient Boosted Trees | 67.5% | 72.5% | 69.4% | 0.709 | 0.744 |
| Neural network (13-32-16-8-2) | 68.1% | 73.9% | 68.1% | 0.708 | 0.743 |

The neural network does not beat the simpler models. The likely reason is that 3,364 customers is a small dataset for deep learning. Its ranking is still useful for choosing whom to contact:

![Neural network ranking](results/charts/neural_network_ranking.png)

More charts are in [results/charts](results/charts), and the full discussion is in the [report](docs).

## Limitations

- 24.9% of rows have no customer number, so the customer analysis covers 84.7% of sales by value.
- Cancellations worth £90,066 match no identical earlier sale and are not deducted, so total sales may be about 0.9% too high.
- The data covers one store and one full year, so the autumn peak cannot be confirmed as a yearly pattern.
- Everything runs on one machine in Spark local mode. HDFS, YARN and Kafka are not used.

## Dataset

Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33. The code downloads a copy from the [Spark: The Definitive Guide](https://github.com/databricks/Spark-The-Definitive-Guide) repository.

## Team

Manasvi Sukla, Mule Vaishnavi, Sahana Patil and Sahana B
Department of Computer Science & Engineering (Women), Sharnbasva University, Kalaburagi
Big Data Analytics, VII Semester, 2026–2027
