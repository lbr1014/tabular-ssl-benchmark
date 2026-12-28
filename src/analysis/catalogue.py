"""Dataset characteristics, one row per audited classification task."""

import pandas as pd

from analysis.figures import INK, MUTED, figure


def catalogue_figure(summary: pd.DataFrame):
    """Compare raw dataset sizes, predictor types and class balance."""
    data = summary.loc[summary.status.eq("passed")].copy()
    if data.empty:
        return None
    data = data.sort_values(["samples", "dataset_name"], ascending=[False, True])
    data["duplicates_pct"] = 100 * data.duplicate_rows / data.samples
    data["minority_pct"] = 100 * data.minority_share
    coverage = f"{len(data)}/{len(summary)} passed"
    fig = figure(11.5, 1.5 + 0.3 * len(data), f"Dataset profiles   ·   {coverage}")
    ax = fig.subplots()
    ax.set(xlim=(0, 100), ylim=(len(data) - 0.45, -1.5))
    ax.axis("off")
    for pos, heading in [
        (0, "Dataset"), (42, "Rows"), (51, "Numeric"), (62, "Categorical"),
        (71, "Classes"), (80, "Minority"), (90, "Missing"), (100, "Repeats"),
    ]:
        ax.text(pos, -1, heading, ha="left" if pos == 0 else "right",
                va="center", color=MUTED, fontsize=10, weight="bold")
    for index, row in enumerate(data.itertuples()):
        if index % 2 == 0:
            ax.axhspan(index - 0.48, index + 0.48, color="#F1F6F8", lw=0)
        ax.text(0, index, row.dataset_name, va="center", color=INK, fontsize=9.5)
        ax.barh(index, 10 * row.samples / data.samples.max(), left=26,
                height=0.36, color="#238679")
        for pos, value in [(42, row.samples), (51, row.numeric),
                           (62, row.categorical), (71, row.classes)]:
            ax.text(pos, index, f"{value:,.0f}", ha="right", va="center", color=INK, fontsize=10)
        for pos, value in [(80, row.minority_pct), (90, row.missing_pct), (100, row.duplicates_pct)]:
            text = "<0.1%" if 0 < value < 0.05 else f"{value:.1f}%"
            ax.text(pos, index, text, ha="right", va="center", color=INK, fontsize=10)
    fig.supxlabel("Minority = smallest class   ·   Missing = empty cells   ·   Repeats = extra copies of feature rows",
                  fontsize=9, color=MUTED)
    return fig
