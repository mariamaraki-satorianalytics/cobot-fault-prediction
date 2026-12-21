"""Follow-up experiments on protective stops, with honest uncertainty.

1. Ablation: the same random forest on raw sensors, raw rolling statistics and the physics
   features, to measure what knowing the robot adds.
2. Anomaly detection: an Isolation Forest fitted on normal operation only, no labels.
3. Alerting: alert smoothing and an alarm-rate threshold, to cut false alarms.

Every PR-AUC comes with a block-bootstrap interval, because the test period holds only a few
dozen stops and small differences are inside the noise.

Usage: uv run cobot-experiments [--save-figures] [--tracking-uri URI]
"""

import argparse
import os
import sys

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.base import clone
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline

from cobot.config import Config, load_config
from cobot.data import CURRENTS, SPEEDS
from cobot.evaluate import (
    alert_metrics,
    best_threshold,
    block_bootstrap,
    bootstrap_scores,
    interval,
    out_of_fold_proba,
    smooth_alerts,
    threshold_for_alarm_rate,
)
from cobot.features import (
    MeanTemperature,
    RollingFeatures,
    SelectModelInputs,
    make_feature_pipeline,
)
from cobot.models import build_model
from cobot.plotting import INK_SECONDARY, MUTED, SERIES, apply_style, save
from cobot.train import FIGURES_DIR, Dataset, prepare

TARGET = "protective_stop"
RAW_SIGNALS = [*CURRENTS, *SPEEDS, "tool_current"]
REFERENCE = "physics_rolling"  # the project's feature set; every other score is compared with it
LABELS = {
    "chance": "Chance (class prior)",
    "raw": "Forest, raw sensors",
    "raw_rolling": "Forest, raw + rolling stats",
    "physics_rolling": "Forest, physics + rolling stats",
    "isolation_forest": "Isolation Forest (no labels)",
}


def feature_sets(cfg: Config) -> dict[str, Pipeline]:
    """Three levels of feature engineering, from none to the project's physics-informed set."""
    f = cfg.features
    return {
        "raw": Pipeline([("select", SelectModelInputs())]),
        "raw_rolling": Pipeline(
            [
                ("temperature", MeanTemperature()),
                ("rolling", RollingFeatures(RAW_SIGNALS, f.windows, f.temperature_window)),
                ("select", SelectModelInputs()),
            ]
        ),
        "physics_rolling": make_feature_pipeline(**f.model_dump()),
    }


def forest_scores(cfg: Config, data: Dataset) -> pd.DataFrame:
    """Test-period probabilities of the same forest under each configured seed (one column each)."""
    scores = {}
    for seed in cfg.experiments.seeds:
        forest = build_model("random_forest", {**cfg.experiments.rf_params, "random_state": seed})
        forest.fit(data.train.X, data.train.y)
        scores[seed] = forest.predict_proba(data.test.X)[:, 1]
    return pd.DataFrame(scores, index=data.test.X.index)


def anomaly_scores(data: Dataset, seed: int) -> pd.Series:
    """Isolation Forest fitted on normal training samples only; a higher score is more unusual."""
    normal = data.train.X[data.train.y.eq(0)]
    forest = IsolationForest(random_state=seed).fit(normal)
    return pd.Series(-forest.score_samples(data.test.X), index=data.test.X.index)


def compare_scores(cfg: Config, y: pd.Series, scores: dict[str, pd.Series]) -> pd.DataFrame:
    """PR-AUC and ROC-AUC with bootstrap intervals, and the paired difference to the reference."""
    exp = cfg.experiments
    samples = block_bootstrap(len(y), exp.bootstrap_block_s, exp.bootstrap_resamples, seed=0)
    boot = {name: bootstrap_scores(y, s, samples) for name, s in scores.items()}
    rows = {}
    for name, score in scores.items():
        low, high = interval(boot[name])
        diff = interval(boot[name] - boot[REFERENCE])
        rows[name] = {
            "pr_auc": average_precision_score(y, score),
            "pr_auc_low": low,
            "pr_auc_high": high,
            "roc_auc": roc_auc_score(y, score),
            "diff_vs_reference": float(np.nanmean(boot[name] - boot[REFERENCE])),
            "diff_low": diff[0],
            "diff_high": diff[1],
        }
    return pd.DataFrame(rows).T


def run_comparison(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, Dataset]:
    """Ablation plus anomaly detection on one shared train/test split.

    Returns the comparison table, the per-seed PR-AUC of each forest, and the reference dataset.
    """
    scores, per_seed = {}, {}
    reference = None
    for name, features in feature_sets(cfg).items():
        data = prepare(cfg, TARGET, features)
        probas = forest_scores(cfg, data)
        scores[name] = probas.mean(axis=1)
        per_seed[name] = probas.apply(lambda s, y=data.test.y: average_precision_score(y, s))
        if name == REFERENCE:
            reference = data
            scores["isolation_forest"] = anomaly_scores(data, seed=cfg.experiments.seeds[0])
    y = reference.test.y
    scores["chance"] = pd.Series(y.mean(), index=y.index)
    # Every feature set labels and splits the data identically, so their test rows line up.
    table = compare_scores(cfg, y, {name: scores[name] for name in LABELS})
    return table, pd.DataFrame(per_seed), reference


def run_alerting(cfg: Config, data: Dataset) -> pd.DataFrame:
    """Compare ways of turning the forest's probabilities into alerts, on the test period."""
    exp = cfg.experiments
    forest = build_model("random_forest", {**exp.rf_params, "random_state": 0})
    cv = TimeSeriesSplit(n_splits=cfg.model.cv_splits, gap=cfg.model.horizon_s)

    # Thresholds come from out-of-fold predictions on the training period, never the test period.
    oof = out_of_fold_proba(forest, data.train.X, data.train.y, cv)
    validated = oof.notna()
    f1_threshold = best_threshold(data.train.y[validated], oof[validated])
    budget_threshold = threshold_for_alarm_rate(
        data.train.y[validated], oof[validated], exp.max_false_alarms_per_hour
    )

    fitted = clone(forest).fit(data.train.X, data.train.y)
    proba = pd.Series(fitted.predict_proba(data.test.X)[:, 1], index=data.test.X.index)
    sessions = data.raw.loc[proba.index, "session_id"]

    def smoothed(alerts: pd.Series) -> pd.Series:
        return smooth_alerts(alerts, sessions, exp.min_consecutive_alerts)

    by_f1, by_budget = proba.ge(f1_threshold), proba.ge(budget_threshold)
    strategies = {
        "F1 threshold": by_f1,
        "F1 threshold + smoothing": smoothed(by_f1),
        "Alarm-budget threshold": by_budget,
        "Alarm-budget threshold + smoothing": smoothed(by_budget),
    }
    return pd.DataFrame(
        {
            name: alert_metrics(data.test.y, alerts, data.test.events)
            for name, alerts in strategies.items()
        }
    ).T


def plot_comparison(table: pd.DataFrame) -> Figure:
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    rows = table.sort_values("pr_auc")
    positions = np.arange(len(rows))
    for pos, (name, row) in zip(positions, rows.iterrows(), strict=True):
        colour = MUTED if name == "chance" else SERIES[0] if name == REFERENCE else SERIES[1]
        ax.hlines(pos, row.pr_auc_low, row.pr_auc_high, color=colour, linewidth=2.4)
        ax.plot(row.pr_auc, pos, "o", color=colour)
        ax.text(row.pr_auc_high + 0.01, pos, f"{row.pr_auc:.2f}", va="center", color=INK_SECONDARY)
    ax.set_yticks(positions, [LABELS[n] for n in rows.index])
    ax.set(
        xlabel="PR-AUC on the test period (dot) with 95% block-bootstrap interval", xlim=(0, None)
    )
    ax.set_title("What each approach adds")
    return fig


def plot_alerting(table: pd.DataFrame) -> Figure:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for colour, (name, row) in zip(SERIES, table.iterrows(), strict=False):
        ax.plot(row.false_alarms_per_hour, row.event_recall, "o", color=colour, markersize=9)
        ax.annotate(
            name,
            (row.false_alarms_per_hour, row.event_recall),
            textcoords="offset points",
            xytext=(8, -3),
            fontsize=8,
            color=INK_SECONDARY,
        )
    ax.set(
        xlabel="false-alarm episodes per hour (lower is better)",
        ylabel="share of stops warned of (higher is better)",
        ylim=(0, 1.02),
    )
    ax.set_title("Fewer false alarms, at what cost?")
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--save-figures", action="store_true", help=f"also write figures to {FIGURES_DIR}"
    )
    parser.add_argument("--tracking-uri", help="MLflow server (default: as cobot-train)")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="backslashreplace")

    cfg = load_config()
    apply_style()
    mlflow.set_tracking_uri(
        args.tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or cfg.mlflow.resolved_uri
    )
    mlflow.set_experiment(cfg.experiments.experiment)

    with mlflow.start_run(run_name=TARGET):
        table, per_seed, reference = run_comparison(cfg)
        alerting = run_alerting(cfg, reference)

        for name, row in table.iterrows():
            mlflow.log_metrics({f"{name}_{k}": v for k, v in row.items()})
        for name, row in alerting.iterrows():
            slug = name.lower().replace(" + ", "_").replace(" ", "_").replace("-", "_")
            mlflow.log_metrics({f"alerts_{slug}_{k}": v for k, v in row.items()})
        mlflow.log_text(table.to_csv(), "comparison.csv")
        mlflow.log_text(alerting.to_csv(), "alerting.csv")

        figures = {
            "ai_comparison": plot_comparison(table),
            "ai_alerting": plot_alerting(alerting),
        }
        for name, fig in figures.items():
            mlflow.log_figure(fig, f"{name}.png")
            if args.save_figures:
                save(fig, FIGURES_DIR / f"{name}.png")
            plt.close(fig)

    labels = table.rename(index=LABELS)
    print("Test period, protective stops:", len(reference.test.y), "samples,", end=" ")
    print(int(reference.test.events.nunique()), "stops\n")
    print(labels.round(3).to_string(), "\n")
    print("PR-AUC of each forest by seed:")
    print(per_seed.round(3).to_string(), "\n")
    print(alerting.round(3).to_string())


if __name__ == "__main__":
    main()
