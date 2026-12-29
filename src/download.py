"""Downloads the dataset if it is not in the data folder yet."""
import shutil
import sys
import urllib.request

from src import config


def run():
    if not config.RAW_CSV.exists():
        config.RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
        part = config.RAW_CSV.with_suffix(".part")
        print("Downloading the Online Retail dataset (45 MB)...")
        try:
            with urllib.request.urlopen(config.DATA_URL, timeout=60) as src, open(part, "wb") as dst:
                shutil.copyfileobj(src, dst)
        except OSError as err:
            sys.exit(f"Download failed: {err}\nDownload it in a browser from\n  {config.DATA_URL}\n"
                     f"and save it as\n  {config.RAW_CSV}")
        part.replace(config.RAW_CSV)

    with open(config.RAW_CSV, "rb") as fh:
        rows = sum(1 for _ in fh) - 1
    if rows != config.RAW_ROWS:
        sys.exit(f"{config.RAW_CSV} has {rows:,} rows but {config.RAW_ROWS:,} were expected. "
                 "Delete the file and run this step again.")
    print(f"Dataset ready: {config.RAW_CSV.relative_to(config.ROOT)} ({rows:,} rows)")
