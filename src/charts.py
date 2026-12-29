"""Draws the charts in results/charts from the saved results. Does not need Spark."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src import config
from src.results import load

BLUE, GREY, INK, QUIET, GRID = "#2a78d6", "#c3c2b7", "#0b0b0b", "#52514e", "#e6e5e0"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f3f7fc", "#86b6ef", "#3987e5"])
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK,
                     "axes.edgecolor": GREY, "axes.labelcolor": QUIET, "xtick.color": QUIET,
                     "ytick.color": QUIET, "figure.facecolor": "white", "savefig.dpi": 160})


def table(name):
    return pd.read_csv(config.TABLES / f"{name}.csv")


def start(title, subtitle, size=(9, 4.4)):
    fig, ax = plt.subplots(figsize=size)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    fig.suptitle(title, x=0.02, y=0.98, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.02, 0.885, subtitle, ha="left", color=QUIET, fontsize=10)
    return fig, ax


def label_at_base(ax, bars, text):
    """Write each value inside the foot of its bar, clear of the average line."""
    for bar, value in zip(bars, text):
        dark = bar.get_facecolor()[:3] == matplotlib.colors.to_rgb(BLUE)
        ax.annotate(value, (bar.get_x() + bar.get_width() / 2, 0), xytext=(0, 7), ha="center",
                    textcoords="offset points", fontsize=9, color="white" if dark else INK,
                    fontweight="bold" if dark else "normal")


def finish(fig, name):
    config.CHARTS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(config.CHARTS / f"{name}.png")
    plt.close(fig)
    print(f"Saved results/charts/{name}.png")


def monthly_sales():
    df = table("monthly_sales")
    full = df["TradingDays"] > 15                     # December 2011 stops on the 9th
    average = df.loc[full, "Revenue"].mean()
    peak = df["Revenue"].idxmax()
    months = pd.to_datetime(df["Month"])
    names = months.dt.strftime("%b\n%Y")
    fig, ax = start(f"{months[peak]:%B} sales reach "
                    f"{df['Revenue'].max() / average:.1f} times the average month",
                    "Sales by month in thousands of pounds. The last bar covers 1 to 9 December only.")
    bars = ax.bar(names, df["Revenue"] / 1e3, width=0.78,
                  color=[BLUE if i == peak else GREY for i in df.index])
    for bar, whole in zip(bars, full):
        bar.set_alpha(1 if whole else 0.5)
    label_at_base(ax, bars, [f"{v / 1e3:,.0f}" for v in df["Revenue"]])
    ax.axhline(average / 1e3, color=QUIET, lw=1, ls=(0, (5, 4)))
    ax.text(-0.45, average / 1e3 + 25, f"average of full months: {average / 1e3:,.0f}",
            color=QUIET, fontsize=9)
    ax.set_yticks([])
    finish(fig, "monthly_sales")


def sales_by_hour():
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sun"]
    grid = (table("sales_by_weekday_and_hour").query("Hour >= 7")
            .pivot(index="Weekday", columns="Hour", values="Revenue").loc[days] / 1e3)
    by_hour = table("sales_by_hour").set_index("Hour")["Revenue"]
    share = 100 * by_hour.loc[10:15].sum() / by_hour.sum()
    fig, ax = start(f"{share:.0f}% of sales arrive between 10:00 and 16:00",
                    "Sales in thousands of pounds by weekday and hour. No orders on Saturdays.")
    ax.imshow(np.ma.masked_invalid(grid.values), cmap=BLUES, aspect="auto", vmin=0)
    ax.set_xticks(range(grid.shape[1]), [f"{h}:00" for h in grid.columns])
    ax.set_yticks(range(len(days)), days)
    ax.set_xticks(np.arange(-0.5, grid.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, len(days)), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="both", length=0)
    ax.xaxis.tick_top()
    ax.spines["bottom"].set_visible(False)
    for (row, col), value in np.ndenumerate(grid.values):
        if not np.isnan(value):
            ax.text(col, row, f"{value:.0f}", ha="center", va="center", fontsize=9)
    finish(fig, "sales_by_weekday_and_hour")


def top_products():
    df = table("top_products").iloc[::-1]
    lead = 100 * (df["Revenue"].iloc[-1] / df["Revenue"].iloc[-2] - 1)
    fig, ax = start(f"The Regency cakestand outsells the next product by {lead:.0f}%",
                    "Ten products with the highest sales, in pounds", (9, 4.8))
    bars = ax.barh(df["Product"].str.title().str.replace("'S", "'s"), df["Revenue"], height=0.72,
                   color=[GREY] * (len(df) - 1) + [BLUE])
    ax.bar_label(bars, fmt="{:,.0f}", padding=4, fontsize=9)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.margins(x=0.1)
    finish(fig, "top_products")


def customer_segments():
    df = table("customer_segments").iloc[::-1]
    top = df.iloc[-1]
    fig, ax = start(f"{top['CustomerPct']:.0f}% of customers bring in "
                    f"{top['RevenuePct']:.0f}% of the revenue",
                    "Share of identified customers and share of their revenue, in percent")
    y = np.arange(len(df))
    for offset, column, color, label in ((0.2, "CustomerPct", GREY, "share of customers"),
                                         (-0.2, "RevenuePct", BLUE, "share of revenue")):
        bars = ax.barh(y + offset, df[column], height=0.36, color=color, label=label)
        ax.bar_label(bars, fmt="{:.1f}", padding=4, fontsize=9)
    ax.set_yticks(y, df["Segment"])
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    finish(fig, "customer_segments")


def neural_network_ranking():
    df = table("neural_network_ranking")
    base = 100 * df["BoughtAgain"].sum() / df["Customers"].sum()
    fig, ax = start(f"Of the network's top-ranked tenth of customers, "
                    f"{df['BoughtAgainPct'][0]:.0f}% bought again",
                    "Percent who ordered within 90 days, by predicted rank (1 = most likely)")
    bars = ax.bar(df["Group"].astype(str), df["BoughtAgainPct"], width=0.78,
                  color=[BLUE] + [GREY] * (len(df) - 1))
    label_at_base(ax, bars, [f"{v:.0f}" for v in df["BoughtAgainPct"]])
    ax.axhline(base, color=QUIET, lw=1, ls=(0, (5, 4)))
    ax.text(9.45, base + 2, f"all customers: {base:.0f}", ha="right", color=QUIET, fontsize=9)
    ax.set_yticks([])
    finish(fig, "neural_network_ranking")


def lines(ax, df, x, series, direct):
    for column, color, label in series:
        ax.plot(df[x], df[column], color=color, lw=2, marker="o", ms=6)
        ax.annotate(label, (df[x].iloc[-1], df[column].iloc[-1]), xytext=(9, 0),
                    textcoords="offset points", va="center", fontweight="bold")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.set_xlabel(direct)


def training_length():
    df = pd.DataFrame(load("experiments")["training_length"])
    fig, ax = start("Longer training makes the network memorise instead of learn",
                    "ROC-AUC, mean of five folds (0.5 = guessing, 1.0 = perfect)")
    lines(ax, df, "iterations", (("train_auc", QUIET, "training customers"),
                                 ("test_auc", BLUE, "unseen customers")),
          "training iterations (log scale)")
    ax.set_xscale("log")
    ax.set_xticks(df["iterations"], df["iterations"])
    ax.minorticks_off()
    ax.set_ylim(0.6, 1.0)
    ax.set_xlim(9, 1000)
    finish(fig, "training_length")


def benchmark():
    df = pd.DataFrame(load("benchmark")["timings"]).pivot(
        index="rows", columns="cores", values="seconds").reset_index()
    df["millions"] = df["rows"] / 1e6
    fig, ax = start(f"Data grows {df['rows'].iloc[-1] / df['rows'].iloc[0]:.0f} times, query time "
                    f"on two cores grows {df[2].iloc[-1] / df[2].iloc[0]:.0f} times",
                    "Seconds to total sales, orders and customers by month and country")
    lines(ax, df, "millions", ((1, QUIET, "1 core"), (2, BLUE, "2 cores")), "million rows")
    ax.set_ylim(0)
    ax.set_xlim(0, df["millions"].max() * 1.12)
    finish(fig, "benchmark")


def run():
    for draw in (monthly_sales, sales_by_hour, top_products, customer_segments,
                 neural_network_ranking):
        draw()
    if (config.RESULTS / "experiments.json").exists():
        training_length()
    if (config.RESULTS / "benchmark.json").exists():
        benchmark()
