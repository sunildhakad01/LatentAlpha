"""Render the model comparison report. Every number comes from the run."""

from __future__ import annotations

import numpy as np

from latentalpha.factors.report import WARNING, _table

NAMES = {
    "random": "Random",
    "momentum_20": "Momentum, 20 sessions",
    "momentum_12_1": "Momentum, 12-1 months",
    "equal_weight": "Equal-weight factor ranks",
    "ridge": "Ridge",
    "elastic_net": "Elastic Net",
    "lgbm_regressor": "LightGBM regressor, starting values",
    "lgbm_ranker": "LambdaRank, starting values",
    "lgbm_regressor_tuned": "LightGBM regressor, tuned",
    "lgbm_ranker_tuned": "LambdaRank, tuned",
}
SETS = {
    "selected": "Selected (correlation-filtered)",
    "approved": "Approved, before the correlation filter",
    "pca": "Approved, then PCA",
    "all_families": "All families combined, every factor",
    "family_momentum": "Momentum only",
    "family_mean_reversion": "Mean reversion only",
    "family_volatility": "Volatility only",
    "family_volume_liquidity": "Volume and liquidity only",
    "family_statistical": "Statistical only",
}


def _interval(row: dict) -> str:
    return f"{row['ci_low']:+.4f} to {row['ci_high']:+.4f}"


def _optional(value: float | None, style: str) -> str:
    return "n/a" if value is None or np.isnan(value) else format(value, style)


def render(record: dict, result: dict) -> str:
    rows = {r["model"]: r for r in result["metrics"]}
    main = [rows[m] for m in NAMES]
    years = [f.year for f in result["folds"]]
    decision = record["decision"]
    h2 = [c for c in result["comparisons"] if c["purpose"] == "h2"]
    against_random = {
        c["model"]: c for c in result["comparisons"] if c["purpose"] == "against_random"
    }
    ablation = {c["model"]: c for c in result["comparisons"] if c["purpose"] == "ablation"}
    tuning = [c for c in result["comparisons"] if c["purpose"] == "tuning"]

    verdict = (
        "**H2 is supported within this sample.** "
        + " and ".join(NAMES[m] for m, won in decision["h2_by_model"].items() if won)
        + " beat ridge, Elastic Net and 12-1 month momentum."
        if decision["h2_supported"]
        else "**H2 is not supported.** Neither tuned LightGBM model reliably beats ridge, "
        "Elastic Net and 12-1 month momentum."
    )
    doubt = (
        "Its own interval is above zero."
        if decision["candidate_interval_above_zero"]
        else "**Its own interval includes zero, so even the candidate has no proven skill.**"
    )
    overview = _table(
        ["Model", "Mean IC", "95% interval", "t", "IR", *map(str, years), "Penalised IC"],
        [
            [
                NAMES[r["model"]],
                f"{r['mean_ic']:+.4f}",
                _interval(r),
                _optional(r["hac_t"], "+.2f"),
                f"{r['ic_ir']:+.3f}",
                *(f"{r[f'ic_{y}']:+.4f}" for y in years),
                f"{r['penalised_ic']:+.4f}",
            ]
            for r in main
        ],
    )
    other = _table(
        ["Model", "NDCG@10", "NDCG@20", "Top minus bottom decile", "t", "MAE", "RMSE", "R²"],
        [
            [
                NAMES[r["model"]],
                f"{r['ndcg_10']:.4f}",
                f"{r['ndcg_20']:.4f}",
                f"{r['decile_spread'] * 1e4:+.0f} bps",
                f"{r['decile_spread_t']:+.2f}",
                _optional(r["mae"], ".4f"),
                _optional(r["rmse"], ".4f"),
                _optional(r["r2_vs_middle_rank"], "+.3%"),
            ]
            for r in main
        ],
    )
    h2_table = _table(
        ["LightGBM model", "Against", "IC difference", "97.5% interval", "Above zero"],
        [
            [
                NAMES[c["model"]],
                NAMES[c["baseline"]],
                f"{c['difference']:+.4f}",
                _interval(c),
                "yes" if c["ci_low"] > 0 else "no",
            ]
            for c in h2
        ],
    )

    def feature_table(kind: str) -> str:
        body = []
        for name, label in SETS.items():
            key = kind if name == "selected" else f"{kind}|{name}"
            r, c = rows[key], ablation.get(key)
            body.append(
                [
                    label,
                    f"{r['mean_ic']:+.4f}",
                    f"{r['worst_fold_ic']:+.4f}",
                    f"{c['difference']:+.4f}" if c else "reference",
                    _interval(c) if c else "",
                ]
            )
        header = ["Features", "Mean IC", "Worst year", "Against selected", "95% interval"]
        return _table(header, body)

    tails = _table(
        ["Model", "Top decile that ended in the best fifth", "in the worst fifth", "Difference"],
        [
            [
                NAMES[r["model"]],
                f"{r['top_decile_best_fifth']:.1%}",
                f"{r['top_decile_worst_fifth']:.1%}",
                f"{r['top_decile_best_fifth'] - r['top_decile_worst_fifth']:+.1%}",
            ]
            for r in main
        ],
    )
    at_edge = [
        family
        for family in ("ridge", "elastic_net")
        if result["searches"][family].best["params"]["alpha"]
        == max(t["params"]["alpha"] for t in result["searches"][family].trials)
    ]
    edge_note = (
        f"{' and '.join(NAMES[f] for f in at_edge)} chose the strongest penalty in the grid, "
        "so an even stronger one might do better. The grid was not extended after the fact."
        if at_edge
        else "No linear model chose the strongest penalty in its grid."
    )
    clear = [
        f"{NAMES[k.split('|')[0]]} with {SETS[k.split('|')[1]].lower()} "
        f"({'better' if c['difference'] > 0 else 'worse'})"
        for k, c in ablation.items()
        if c["ci_low"] > 0 or c["ci_high"] < 0
    ]
    searched = _table(
        ["Family", "Configurations", "Best objective", "Best mean IC", "Worst mean IC", "Chosen"],
        [
            [
                NAMES[family].split(",")[0],
                len(found.trials),
                f"{found.best['objective']:+.4f}",
                f"{max(t['mean_ic'] for t in found.trials):+.4f}",
                f"{min(t['mean_ic'] for t in found.trials):+.4f}",
                ", ".join(
                    f"{k} {v:.4g}" for k, v in found.best["params"].items() if k != "n_estimators"
                ),
            ]
            for family, found in result["searches"].items()
        ],
    )
    trees = {
        m: [x["trees"] for x in record["models"] if x["model"] == m]
        for m in ("lgbm_regressor_tuned", "lgbm_ranker_tuned")
    }
    cost = _table(
        ["Model", "Training", "Scoring", "Feature stability"],
        [
            [
                NAMES[r["model"]],
                f"{r['train_seconds']:.1f} s",
                f"{r['predict_seconds']:.2f} s",
                _optional(r["feature_stability"], ".2f"),
            ]
            for r in main
            if r["train_seconds"]
        ],
    )
    counts = [len(s["selected"]) for s in result["sets"]]
    approved = [len(s["approved"]) for s in result["sets"]]
    sessions = main[0]["sessions"]
    low, high = record["random_ic_range"]
    better = [m for m, c in against_random.items() if c["ci_low"] > 0]
    tried = sum(record["configurations_tried"].values())
    return f"""# Model comparison report

Generated by `latentalpha-models`. Configuration `{record["config_sha256"][:16]}`, commit `{record["git_commit"][:7]}`, data {record["dataset_version"]}. The design was fixed beforehand in the [research protocol](../../../docs/RESEARCH_PROTOCOL.md). Dates are in the [split manifest](split_manifest.json).

{WARNING}

Models were trained on earlier years and scored on {years[0]} to {years[-1]}, one year at a time: {sessions:,} sessions, the same rows for every model. No price from 2015 or later was loaded; the last session read was {record["performance"]["last_session_loaded"]}. The target is a stock's rank by {record["horizon_sessions"]}-session adjusted-price return within its session.

## Result

{verdict}

**Candidate model: {NAMES[decision["candidate"]]}.** The rule keeps the simple model with the highest penalised IC unless a tuned LightGBM model passes H2. {doubt}

{overview}

Penalised IC is the average of the yearly ICs less half their standard deviation. {RANDOM_NOTE.format(low=low, high=high)}

Models whose advantage over the random ranking has a 95% interval above zero: {", ".join(NAMES[m] for m in better) or "none"}. These {len(against_random)} intervals are not corrected for multiple comparisons.

### H2: LightGBM against simple models

{h2_table}

The intervals are 97.5% because two LightGBM models are tested. A paired moving-block bootstrap is used on daily IC differences.

### Ranking, returns and errors

{other}

- **Top minus bottom decile** is the average {record["horizon_sessions"]}-session return before costs.
- **MAE, RMSE and R²** are in rank units, not returns. The reference always predicts the middle rank: MAE {record["reference"]["mae"]:.4f}, RMSE {record["reference"]["rmse"]:.4f}, R² 0. Values near zero are normal, because weekly returns are mostly noise.
- **LambdaRank scores have no units**, so error metrics do not apply. No score here is an expected return.

### What NDCG hides

This check was **added after the results were seen**. NDCG rewards finding the best stocks but does not punish picking the worst ones. A model that simply prefers volatile stocks therefore scores well on NDCG without any skill.

{tails}

A useful ranking holds many more of the best fifth than of the worst.

## Do feature choices matter?

These comparisons describe the validation years and did not change any model. Ridge keeps its chosen penalty; LightGBM uses the starting values.

**Ridge**

{feature_table("ridge")}

**LightGBM regressor, starting values**

{feature_table("lgbm_regressor")}

Differences whose 95% interval excludes zero: {"; ".join(clear) or "none"}. With {len(ablation)} comparisons, about {0.05 * len(ablation):.0f} would do so by chance.

Selection kept {", ".join(map(str, counts))} factors for {years[0]} to {years[-1]}, from {", ".join(map(str, approved))} approved.

## Tuning

{tried} configurations were tried, all on years before {years[0]}.

{searched}

{edge_note}

Trees used after early stopping: regressor {", ".join(map(str, trees["lgbm_regressor_tuned"]))}; LambdaRank {", ".join(map(str, trees["lgbm_ranker_tuned"]))}.

Tuning changed validation IC by {" and ".join(f"{c['difference']:+.4f} ({NAMES[c['baseline']].split(',')[0]}, interval {_interval(c)})" for c in tuning)}.

## Runtime and stability

{cost}

Training covers all {len(years)} years from a dataset of {record["performance"]["rows"]:,} rows. The full experiment took {record["performance"]["run_seconds"] / 60:.1f} minutes and {record["performance"]["peak_rss_mb"] / 1000:.1f} GB of memory. Feature stability is the average rank correlation of feature importance between years; 1 means the same order every year.

## Limits

- The four validation years were mostly calm. The 2008 crisis is used only for training and tuning.
- Training data mostly excludes dividends and validation data mostly includes them.
- Stage 03 had already reported factor statistics that cover 2011 to 2014. Factor selection here was redone inside each training window, but the list of 60 candidates was not new.
"""


RANDOM_NOTE = (
    "Twenty random rankings gave mean ICs between {low:+.4f} and {high:+.4f}, which shows the "
    "size of pure luck for scores that change every day. Slow-moving scores vary more."
)
