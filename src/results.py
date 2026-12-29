"""Saves each step's numbers to results/<step>.json and its tables to results/tables/*.csv."""
import json

from src import config


class Results:
    def __init__(self, step):
        self.step = step
        self.data = {}

    def put(self, name, value):
        self.data[name] = value
        print(f"{name}: {value}")

    def table(self, df, name, show=10):
        """Save a small Spark DataFrame as a CSV file and print its first rows."""
        pdf = df.toPandas()
        config.TABLES.mkdir(parents=True, exist_ok=True)
        pdf.to_csv(config.TABLES / f"{name}.csv", index=False)
        self.data[name] = json.loads(pdf.to_json(orient="records", date_format="iso"))
        print(f"\n--- {name} ---\n{pdf.head(show).to_string(index=False)}\n")
        return pdf

    def save(self):
        config.RESULTS.mkdir(parents=True, exist_ok=True)
        path = config.RESULTS / f"{self.step}.json"
        path.write_text(json.dumps(self.data, indent=1, default=str), encoding="utf-8")
        print(f"Saved {path.relative_to(config.ROOT)}")
        return self.data


def load(step):
    """Read back the numbers that a step saved earlier."""
    return json.loads((config.RESULTS / f"{step}.json").read_text(encoding="utf-8"))
