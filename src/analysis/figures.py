"""Publication figures for seed-averaged benchmark results."""

import numpy as np
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, FuncFormatter

from analysis.statistics import paired_bootstrap_ci

INK = "#19324B"
MUTED = "#456179"
ORANGE = "#B54814"
COLORS = {
    "logistic_regression": "#007F70",
    "random_forest": "#9B4C91",
    "tabpfn_v2": "#155DA4",
    "": ORANGE,
}


def label(strategy):
    method, _, model = strategy.partition(" / ")
    name = {
        "logistic_regression": "Logistic regression",
        "random_forest": "Random forest",
        "tabpfn_v2": "TabPFN v2",
    }.get(model, model.replace("_", " "))
    if not model:
        return method.replace("_", " ").capitalize()
    return name + (" + self-training" if method == "self_training" else "")


def color(strategy):
    return COLORS.get(strategy.partition(" / ")[2], INK)


def figure(width, height, title):
    fig = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(fig)
    fig.get_layout_engine().set(w_pad=0.16, h_pad=0.12, wspace=0.035)
    fig.suptitle(title, fontsize=14, weight="bold", color=INK)
    return fig


def style(ax, grid="x"):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=5, labelcolor=INK, labelsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color="#E5EBF1", linewidth=0.6)


def difference_axis(ax, ticks):
    style(ax, "y")
    ax.axvline(0, color=MUTED, ls="--", lw=1)
    ax.xaxis.set_major_locator(MaxNLocator(ticks, symmetric=True))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:+g}" if x else "0"))


def save_figure(fig, path, dpi):
    with rc_context({"pdf.fonttype": 42}):
        fig.savefig(path, dpi=dpi)
        fig.savefig(path.with_suffix(".pdf"))


REFERENCES = {
    "own": ("Own model", "mean_retention_pct"),
    "tabpfn_v2": ("Supervised TabPFN v2", "mean_retention_vs_tabpfn_pct"),
}


def _strategy_order(names):
    return sorted(
        names,
        key=lambda s: (s.partition(" / ")[2] or "~", s.startswith("self_training")),
    )


def retention_figure(efficiency):
    """Compare mean dataset-level retention at the observed budgets."""
    panels = [
        (name, metric)
        for name, metric in REFERENCES.values()
        if efficiency[metric].notna().any()
    ]
    if not panels:
        return None
    names = _strategy_order(efficiency.strategy.unique())
    budgets = sorted(efficiency.label_fraction.unique())
    fig = figure(
        max(7, 3.2 + len(panels) * max(3.4, len(budgets) * 0.88)),
        max(3, 1.65 + 0.46 * len(names)),
        "Macro F1 retained",
    )
    axes = fig.subplots(1, len(panels), sharey=True, squeeze=False)[0]
    palette = LinearSegmentedColormap.from_list(
        "retention", ["#F5D6B3", "#F8FAFC", "#9BDBCE", "#4DB49F"]
    )
    norm = TwoSlopeNorm(vmin=80, vcenter=95, vmax=105)
    for ax, (title, metric) in zip(axes, panels):
        table = efficiency.pivot(
            index="strategy", columns="label_fraction", values=metric
        )
        values = table.loc[names, budgets].to_numpy(dtype=float)
        ax.imshow(
            values, cmap=palette, norm=norm, aspect="auto", interpolation="nearest"
        )
        for (i, j), value in np.ndenumerate(values):
            ax.text(
                j,
                i,
                f"{value:.1f}%" if np.isfinite(value) else "—",
                ha="center",
                va="center",
                color=INK,
                fontsize=10,
            )
        ax.set_title(
            f"{title} · full labels", fontsize=11, color=INK, weight="bold", pad=10
        )
        ax.set_xticks(range(len(budgets)), [f"{b * 100:g}%" for b in budgets])
        ax.set_yticks(range(len(names)), [label(s) for s in names])
        ax.tick_params(length=0, pad=7, labelsize=10, labelcolor=INK)
        ax.spines[:].set_visible(False)
        for j in range(len(budgets) - 1):
            ax.axvline(j + 0.5, color="white", lw=2)
        for i in range(len(names) - 1):
            ax.axhline(i + 0.5, color="white", lw=2)
    fig.supxlabel("Labeled training data", fontsize=10, color=MUTED)
    return fig


def savings_figure(savings, reference):
    """Show conditional mean savings with the number of datasets reaching each target."""
    rows = savings[savings.reference.eq(reference)]
    if not rows.datasets_with_reference.gt(0).any():
        return None
    names = _strategy_order(rows.strategy.unique())
    targets = sorted(rows.target_pct.unique())
    fig = figure(
        3.2 + 3.1 * len(targets),
        max(3, 1.7 + 0.5 * len(names)),
        f"Label savings   ·   {REFERENCES[reference][0]} at 100% labels",
    )
    axes = fig.subplots(1, len(targets), sharey=True, squeeze=False)[0]
    for ax, target in zip(axes, targets):
        subset = rows[rows.target_pct.eq(target)].set_index("strategy")
        ax.set_title(
            f"{target:g}% of reference F1",
            color=INK,
            weight="bold",
            fontsize=11,
            pad=12,
        )
        ax.set_xlim(0, 176)
        ax.set_xticks([])
        ax.tick_params(length=0, labelcolor=INK, labelsize=10, pad=8)
        ax.spines[:].set_visible(False)
        for i, strategy in enumerate(names):
            row = subset.loc[strategy]
            value = row.mean_savings_pct_reached
            if np.isfinite(value):
                ax.barh(i, 100, height=0.36, color="#EDF2F6")
                ax.barh(i, value, height=0.36, color=color(strategy))
            ax.text(
                143,
                i,
                f"{value:.1f}%" if np.isfinite(value) else "—",
                va="center",
                ha="right",
                fontsize=10,
                weight="bold",
                color=INK,
            )
            count = (
                f"{row.datasets_reached}/{row.datasets_with_reference}"
                if row.datasets_with_reference
                else "—"
            )
            ax.text(175, i, count, va="center", ha="right", fontsize=9, color=MUTED)
    axes[0].set_yticks(range(len(names)), [label(s) for s in names])
    axes[0].set_ylim(len(names) - 0.5, -0.5)
    fig.supxlabel(
        "Mean savings on successful datasets   ·   Reached / eligible",
        fontsize=10,
        color=MUTED,
    )
    return fig


def comparison_figure(summary, fraction, test_size):
    """Show absolute quality, gap to the highest mean F1, rank and measured cost."""
    rows = summary.sort_values(
        ["mean_f1_macro", "mean_f1_rank", "mean_total_time_s"],
        ascending=[False, True, True],
    )
    fig = figure(
        11, 1.15 + 0.46 * len(rows), f"Performance   \u00b7   {fraction:.0%} labeled"
    )
    ax = fig.subplots()
    ax.set(xlim=(0, 100), ylim=(len(rows) - 0.48, -1.45))
    ax.axis("off")
    headers = [
        (1, "Strategy", "left"),
        (35, "Macro F1 \u2191", "right"),
        (50, "Gap to best (pp)", "center"),
        (75, "Mean rank \u2193", "right"),
        (90, "Fit + predict \u2193", "right"),
        (96, "Device", "center"),
    ]
    for x, title, align in headers:
        ax.text(
            x, -1, title, ha=align, va="center", color=MUTED, weight="bold", fontsize=10
        )
    gaps = (rows["mean_f1_macro"].max() - rows["mean_f1_macro"]) * 100
    close = gaps.gt(1e-8) & gaps.lt(0.005)
    precision = 5 if close.any() else 4
    scale = max(gaps.max(), 0.01)
    best_rank = rows["mean_f1_rank"].min()
    fastest = rows["mean_total_time_s"].min()
    for i, (strategy, row) in enumerate(rows.iterrows()):
        gap = gaps.loc[strategy]
        if gap <= 1e-8:
            ax.axhspan(i - 0.48, i + 0.48, color="#E5F5EF", lw=0)
        elif i % 2 == 0:
            ax.axhspan(i - 0.48, i + 0.48, color="#F3F6F9", lw=0)
        ax.text(
            1,
            i,
            label(strategy),
            va="center",
            fontsize=10,
            color=INK,
            weight="bold" if gap <= 1e-8 else "normal",
        )
        if gap > 1e-8:
            ax.barh(i, 15 * gap / scale, left=38, height=0.25, color="#8EAAC3")
            ax.text(
                60, i, "<0.01" if gap < 0.005 else f"{gap:.2f}",
                ha="right", va="center", color=MUTED, fontsize=10
            )
        else:
            ax.text(
                38,
                i,
                "Best F1",
                va="center",
                color="#006B54",
                weight="bold",
                fontsize=10,
            )
        time = row["mean_total_time_s"]
        runtime = (
            f"{time * 1000:,.1f} ms" if time >= 0.0001 else f"{time * 1000:.2g} ms"
        )
        for x, value, best in [
            (35, f"{row['mean_f1_macro']:.{precision}f}", gap <= 1e-8),
            (
                75,
                f"{row['mean_f1_rank']:.2f}",
                abs(row["mean_f1_rank"] - best_rank) < 1e-10,
            ),
            (90, runtime, time == fastest),
        ]:
            ax.text(
                x,
                i,
                value,
                ha="right",
                va="center",
                fontsize=10,
                weight="bold" if best else "normal",
                color="#006B54" if best else INK,
            )
        device = str(row.get("execution_device", "")).lower()
        devices = [
            name for key, name in (("cpu", "CPU"), ("cuda", "GPU")) if key in device
        ]
        ax.text(
            96,
            i,
            "+".join(devices) or "\u2014",
            ha="center",
            va="center",
            color=MUTED,
            fontsize=9,
        )
    return fig


def coverage_figure(comparison):
    """Share of the unlabeled pool accepted by Self-Training."""
    data = comparison.loc[
        comparison.strategy.str.startswith("self_training / ")
        & comparison.label_fraction.lt(1)
        & comparison.mean_ssl_coverage.notna()
    ]
    if data.empty:
        return None
    fig = figure(7.5, 3.8, "Self-training coverage")
    ax = fig.subplots()
    style(ax, "y")
    for name, group in data.groupby("strategy"):
        group = group.sort_values("label_fraction")
        ax.plot(group.label_fraction, 100 * group.mean_ssl_coverage, "o-",
                color=color(name), label=label(name).removesuffix(" + self-training"))
    budgets = sorted(data.label_fraction.unique())
    ax.set_xticks(budgets, [f"{b:.0%}" for b in budgets])
    ax.set(ylim=(-3, 103), ylabel="Accepted (%)", xlabel="Labeled data")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.21), ncol=3, frameon=False)
    return fig


def calibration_figure(comparison):
    """Supervised vs Self-Training on the same classifier and budget."""
    names = set(comparison.strategy)
    models = sorted(
        name.split(" / ")[1] for name in names
        if name.startswith("supervised / ")
        and name.replace("supervised / ", "self_training / ") in names
    )
    if not models:
        return None
    fig = figure(10, 4.1, "Probability quality   ·   Lower is better")
    axes = fig.subplots(1, 3)
    metrics = [("mean_ece", "ECE"), ("mean_nll", "Log loss"), ("mean_brier_score", "Brier")]
    budgets = sorted(comparison.label_fraction.unique())
    for ax, (metric, title) in zip(axes, metrics):
        style(ax, "y")
        ax.set_title(title, fontsize=11, color=INK)
        ax.set_xscale("log")
        ax.set_xticks(budgets, [f"{b:.0%}" for b in budgets])
        ax.minorticks_off()
        for model in models:
            for method, line in [("supervised", "o-"), ("self_training", "s--")]:
                name = f"{method} / {model}"
                rows = comparison[comparison.strategy.eq(name)].sort_values("label_fraction")
                ax.plot(rows.label_fraction, rows[metric], line, color=color(name),
                        markersize=4, label=label(name).replace(" + self-training", " + ST"))
    axes[1].set_xlabel("Labeled data")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               ncol=len(models), frameon=False, fontsize=9)
    fig.get_layout_engine().set(rect=(0, 0.14, 1, 0.86))
    return fig


def seed_stability_figure(seed_scores):
    """Compare mean paired gains for the same seed across label budgets."""
    data = seed_scores.dropna(subset=["mean_ssl_gain"])
    if data.seed.nunique() < 2:
        return None
    names = _strategy_order(data.strategy.unique())
    budgets = sorted(data.label_fraction.unique())
    seeds = sorted(data.seed.unique())
    fig = figure(
        max(6, 1.4 + len(names) * max(3, 0.85 * len(budgets))),
        1.7 + 0.43 * (len(seeds) + 1),
        "Self-training gain by seed",
    )
    axes = fig.subplots(1, len(names), sharey=True, squeeze=False)[0]
    bound = max(data.mean_ssl_gain.abs().max() * 100, 0.01)
    colors = LinearSegmentedColormap.from_list(
        "gain", ["#F2B781", "#FAFBFC", "#78CABA"]
    )
    for ax, name in zip(axes, names):
        values = (
            data[data.strategy.eq(name)]
            .pivot(index="seed", columns="label_fraction", values="mean_ssl_gain")
            .loc[seeds, budgets]
            * 100
        )
        matrix = np.vstack([values.to_numpy(), values.mean().to_numpy()])
        ax.imshow(
            matrix,
            cmap=colors,
            vmin=-bound,
            vmax=bound,
            aspect="auto",
            interpolation="nearest",
        )
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(
                j,
                i,
                f"{value:+.2f}" if abs(value) >= 0.005 else "0.00",
                ha="center",
                va="center",
                color=INK,
                fontsize=10,
                weight="bold" if i == len(seeds) else "normal",
            )
        ax.axhline(len(seeds) - 0.5, color=INK, lw=1)
        ax.set_title(
            label(name).removesuffix(" + self-training"),
            fontsize=11,
            color=INK,
            weight="bold",
            pad=10,
        )
        ax.set_xticks(range(len(budgets)), [f"{b * 100:g}%" for b in budgets])
        ax.tick_params(length=0, pad=7, labelsize=10, labelcolor=INK)
        ax.spines[:].set_visible(False)
    axes[0].set_yticks(range(len(seeds) + 1), [*(f"Seed {s}" for s in seeds), "Mean"])
    fig.supxlabel(
        "Labeled data   ·   Δ macro F1 vs. supervised (pp)", fontsize=10, color=MUTED
    )
    return fig


def paired_f1_figure(changes, fraction, test_size):
    changes = changes * 100
    fig = figure(
        max(6.5, 2.8 + 2.65 * len(changes.columns)),
        max(3.2, 2.2 + 0.36 * len(changes)),
        f"Self-training vs. supervised   ·   {fraction:.0%} labeled",
    )
    axes = fig.subplots(
        1, len(changes.columns), sharex=True, sharey=True, squeeze=False
    )[0]
    limit = max(changes.abs().max().max() * 1.2, 0.1)
    n = len(changes)
    for ax, (strategy, values) in zip(axes, changes.items()):
        difference_axis(ax, 4)
        ax.axhspan(n - 0.48, n + 0.85, color="#EDF3F9", zorder=-1)
        ax.set_title(
            label(strategy).removesuffix(" + self-training"), fontsize=10, color=INK
        )
        ax.scatter(values, range(n), color=color(strategy), zorder=3, s=42)
        for i, value in enumerate(values):
            ax.plot([0, value], [i, i], lw=2, color=color(strategy), alpha=0.55)
        mean = values.mean()
        if n > 1:
            low, high = paired_bootstrap_ci(values)
            ax.hlines(n, low, high, color=INK, lw=2)
        ax.scatter(mean, n, marker="D", color=INK, zorder=4)
        ax.annotate(
            f"{mean:+.2f}",
            (mean, n),
            xytext=(0, -9),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=9,
            color=INK,
        )

    axes[0].set_yticks(
        range(n + 1),
        [
            *(
                str(d).replace("blood-transfusion-service-center", "Blood transfusion")
                for d in changes.index
            ),
            "Mean",
        ],
    )
    axes[0].set(xlim=(-limit, limit), ylim=(n + 0.9, -0.5))
    note = "← Supervised better      Δ macro F1 (pp)      Self-training better →"
    if n > 1:
        note += "     ·     95% CI"
    fig.supxlabel(note, fontsize=10, color=MUTED)
    return fig


def tabpfn_figure(pairs, test_size):
    """Show the exact point estimates and pointwise intervals exported to CSV."""
    ref = pairs[pairs.reference.eq("supervised / tabpfn_v2")]
    if ref.empty:
        return None
    budgets = sorted(ref.label_fraction.unique())
    strategies = sorted(
        ref.strategy.unique(),
        key=lambda s: (s.partition(" / ")[2] or "~", s.startswith("self_training")),
    )
    fig = figure(
        max(8, 3.2 + 1.85 * len(budgets)),
        max(3, 1.95 + 0.54 * len(strategies)),
        "Macro F1 vs. supervised TabPFN v2",
    )
    axes = fig.subplots(1, len(budgets), sharex=True, sharey=True, squeeze=False)[0]
    fields = ["mean_f1_delta", "mean_f1_delta_ci95_low", "mean_f1_delta_ci95_high"]
    limit = max(0.1, ref[fields].abs().max().max() * 115)
    for ax, budget in zip(axes, budgets):
        difference_axis(ax, 3)
        ax.set_title(
            f"{budget:.0%} labeled", fontsize=11, weight="bold", color=INK, pad=9
        )
        rows = ref[ref.label_fraction.eq(budget)].set_index("strategy")
        for i, strategy in enumerate(strategies):
            if strategy not in rows.index:
                ax.text(0, i, "—", ha="center", va="center", backgroundcolor="white")
                continue
            mean, low, high = rows.loc[strategy, fields].to_numpy(dtype=float) * 100
            if np.isfinite(low):
                ax.hlines(i, low, high, color=color(strategy), lw=2.2, alpha=0.8)
            ax.scatter(
                mean,
                i,
                color=color(strategy),
                edgecolor="white",
                linewidth=0.7,
                s=55,
                zorder=3,
            )

    axes[0].set_yticks(range(len(strategies)), [label(s) for s in strategies])
    axes[0].set(xlim=(-limit, limit), ylim=(len(strategies) - 0.5, -0.5))
    note = "← TabPFN better      Δ macro F1 (pp)      Method better →"
    if ref[fields[1]].notna().any():
        note += "     ·     95% CI"
    fig.supxlabel(note, fontsize=10, color=MUTED)
    return fig


def label_curve(summary, aulc, test_size):
    groups = {}
    for strategy in aulc.index:
        group = (
            "Supervised" if strategy.startswith("supervised / ") else "Semi-supervised"
        )
        groups.setdefault(group, []).append(strategy)
    fig = figure(max(7, 5.3 * len(groups)), 4.65, "Learning curves")
    axes = fig.subplots(1, len(groups), sharey=True, squeeze=False)[0]
    handles = {}
    for ax, group in zip(axes, sorted(groups, reverse=True)):
        style(ax, "y")
        ax.set_title(group, fontsize=11, color=INK, weight="bold", pad=10)
        for strategy in sorted(groups[group]):
            model = strategy.partition(" / ")[2]
            marker = {
                "logistic_regression": "o",
                "random_forest": "s",
                "tabpfn_v2": "^",
            }.get(model, "D")
            rows = summary[summary.strategy.eq(strategy)].sort_values("label_fraction")
            name = label(strategy).removesuffix(" + self-training")
            (line,) = ax.plot(
                rows.label_fraction,
                rows.mean_f1_macro,
                marker=marker,
                lw=2.2,
                color=color(strategy),
                markersize=7,
                markeredgecolor="white",
                label=name,
            )
            handles[name] = line
        budgets = sorted(summary.label_fraction.unique())
        ax.set_xscale("log")
        ax.set_xticks(budgets, [f"{100 * b:g}%" for b in budgets])
        ax.minorticks_off()
    axes[0].set_ylabel("Mean macro F1", color=INK)
    fig.text(
        0.5, 0.125, "Labeled data (log scale)", ha="center", fontsize=10, color=MUTED
    )
    legend_ax = fig.add_axes([0, 0, 1, 0.1])
    legend_ax.axis("off")
    legend_ax.legend(
        handles.values(),
        handles.keys(),
        loc="center",
        ncol=min(4, len(handles)),
        frameon=False,
        fontsize=9,
        columnspacing=1.5,
    )
    fig.get_layout_engine().set(rect=(0, 0.16, 1, 0.84))
    return fig
