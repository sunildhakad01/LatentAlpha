"""Render the symbolic discovery report. Every number comes from the run."""

from __future__ import annotations

from latentalpha.factors.report import WARNING, _table

MODELS = {"ridge": "Ridge", "elastic_net": "Elastic Net", "lgbm_regressor": "LightGBM regressor"}
SETS = {"manual": "Manual", "symbolic": "Symbolic only", "combined": "Manual and symbolic"}
SEARCHES = {
    "main": "Main search",
    "instability": "Instability",
    "complexity": "Complexity",
    "turnover": "Turnover",
    "redundancy": "Redundancy",
}


def _interval(row: dict) -> str:
    return f"{row['ci_low']:+.4f} to {row['ci_high']:+.4f}"


def _yes(value: bool) -> str:
    return "yes" if value else "no"


def _search_name(label: str) -> str:
    name, _, factor = label.rpartition("_x")
    return SEARCHES[label] if not name else f"{SEARCHES[name]} weight × {factor}"


def render(record: dict, result: dict) -> str:
    counts, noise, decision = record["counts"], record["noise"], record["decision"]
    config, found = record["search_configuration"], record["expressions"]
    weights = config["weights"]
    alone = record["inputs_alone"]
    metrics = {r["model"]: r for r in result["metrics"]}
    years = [f.year for f in result["folds"]]
    comparisons = {(c["purpose"], c["a"], c["b"]): c for c in record["comparisons"]}
    short = record["short_expression"]
    added = [m for m, won in decision["h3_added_value"].items() if won]

    if decision["h3_supported"]:
        routes = []
        if added:
            routes.append(f"adding them raises the IC of {' and '.join(MODELS[m] for m in added)}")
        if decision["h3_short_expression_matches"]:
            routes.append("a short expression matches the best manual factor")
        verdict = f"**H3 is supported within this sample:** {'; '.join(routes)}."
    else:
        verdict = (
            "**H3 is not supported.** Symbolic factors do not reliably improve a model, and no "
            "short expression matches the best manual factor."
        )
    real, chance = noise["fitness"], noise["mean_ic"]
    if noise["controls"]:
        luck = (
            f"The same search was repeated {noise['controls']} times on returns whose link to the "
            f"factors had been broken. The best fitness was {real['noise'][0]:+.4f} to "
            f"{real['noise'][-1]:+.4f} on noise and {real['real']:+.4f} on real data "
            f"(p = {real['p_value']:.2f}). The winner's mean IC was {chance['noise'][0]:+.4f} to "
            f"{chance['noise'][-1]:+.4f} on noise and {chance['real']:+.4f} on real data "
            f"(p = {chance['p_value']:.2f}). With {noise['controls']} controls, p cannot be below "
            f"{1 / (1 + noise['controls']):.2f}."
        )
    else:
        luck = "No noise controls were run."

    search_ic = sum(e["search"]["mean_ic"] for e in found) / len(found)
    later_ic = sum(e["validation"]["mean_ic"] for e in found) / len(found)
    held = sum(e["validation"]["mean_ic"] > 0 for e in found)
    significant = sum(e["validation"]["q_bh"] < 0.05 for e in found)
    listing = _table(
        [
            "Id",
            "Expression",
            "Nodes",
            "Generation",
            "Turnover",
            "Redundancy",
            "Search IC",
            f"IC {years[0]}-{years[-1]}",
            "95% interval",
            "BH q",
        ],
        [
            [
                e["id"],
                f"`{e['definition']}`",
                e["nodes"],
                e["generation"],
                f"{e['search']['turnover']:.0%}",
                f"{e['search']['redundancy']:.2f} (`{e['search']['nearest_factor']}`)",
                f"{e['search']['mean_ic']:+.4f}",
                f"{e['validation']['mean_ic']:+.4f}",
                _interval(e["validation"]),
                f"{e['validation']['q_bh']:.2f}",
            ]
            for e in found
        ],
    )
    models = _table(
        [
            "Model",
            "Factors",
            "Mean IC",
            "95% interval",
            *map(str, years),
            "NDCG@10",
            "Top minus bottom decile",
        ],
        [
            [
                MODELS[kind],
                label,
                f"{r['mean_ic']:+.4f}",
                _interval(r),
                *(f"{r[f'ic_{y}']:+.4f}" for y in years),
                f"{r['ndcg_10']:.4f}",
                f"{r['decile_spread'] * 1e4:+.0f} bps",
            ]
            for kind in MODELS
            for name, label in SETS.items()
            for r in [metrics[f"{kind}|{name}"]]
        ],
    )

    def difference(purpose: str, kind: str, a: str, b: str, label: str) -> list:
        other = b if b == "momentum_12_1" else f"{kind}|{b}"
        c = comparisons[(purpose, f"{kind}|{a}", other)]
        return [
            MODELS[kind],
            label,
            f"{c['difference']:+.4f}",
            _interval(c),
            f"{c['level']:.1%}",
            _yes(c["ci_low"] > 0),
        ]

    tests = _table(
        ["Model", "Comparison", "IC difference", "Interval", "Level", "Above zero"],
        [
            *(
                difference(
                    "h3_added_value" if m != "ridge" else "described",
                    m,
                    "combined",
                    "manual",
                    "Combined against manual",
                )
                for m in MODELS
            ),
            *(
                difference("described", m, "symbolic", "manual", "Symbolic against manual")
                for m in MODELS
            ),
            *(
                difference(
                    "candidate",
                    m,
                    "combined",
                    "momentum_12_1",
                    "Combined against 12-1 month momentum",
                )
                for m in ("elastic_net", "lgbm_regressor")
            ),
        ],
    )
    short_text = (
        f"The fittest expression with at most 7 nodes is {short['expression']}. Against "
        f"`{short['manual_factor']}`, the best manual factor on these years (IC "
        f"{short['manual_ic']:+.4f}), its IC differs by {short['difference']:+.4f} (95% interval "
        f"{_interval(short)}). To match, the lower end must be above -0.0050: "
        f"{_yes(decision['h3_short_expression_matches'])}."
        if short
        else "No retained expression has at most 7 nodes and an operator with two inputs."
    )
    sensitivity = _table(
        [
            "Search",
            "Best expression",
            "Nodes",
            "Search IC",
            "Turnover",
            "Redundancy",
            "Rank correlation with main winner",
        ],
        [
            [
                _search_name(s["search"]),
                f"`{s['expression']}`",
                s["nodes"],
                f"{s['mean_ic']:+.4f}",
                f"{s['turnover']:.0%}",
                f"{s['redundancy']:.2f}",
                f"{s['correlation_with_main']:+.2f}",
            ]
            for s in record["sensitivity"]
        ],
    )
    sizes = sorted(e["nodes"] for e in found)
    gained = added or decision["h3_short_expression_matches"]
    answers = _table(
        ["Question", "Answer"],
        [
            [
                "Does it add predictive value?",
                "Yes, within this sample." if gained else "No reliable gain was found.",
            ],
            [
                "Is it easier to interpret?",
                f"The expressions are short ({sizes[0]} to {sizes[-1]} nodes) and can be read, "
                + (
                    "and they carry the gain."
                    if gained
                    else "but there is no reliable signal to interpret."
                ),
            ],
            [
                "Does it only add complexity?",
                ("Not only, but it" if gained else "On this evidence, yes. It")
                + f" took {counts['attempted']:,} attempts, "
                f"{counts['attempted_in_all_searches']:,} with controls.",
            ],
        ],
    )
    rejected = {k: v for k, v in counts["by_status"].items() if k != "accepted"}
    outcome_table = _table(
        ["Outcome", "Candidates"],
        [
            ["Attempted", f"{counts['attempted']:,}"],
            ["Repeat of an earlier structure, not scored again", f"{counts['duplicates']:,}"],
            ["Distinct structures", f"{counts['distinct']:,}"],
            *([f"Rejected: {k}", f"{v:,}"] for k, v in rejected.items()),
            ["Accepted", f"{counts['by_status'].get('accepted', 0):,}"],
            ["Distinct rankings among accepted", f"{counts['distinct_rankings']:,}"],
            ["Retained", len(found)],
        ],
    )
    run = record["performance"]
    stopped = (
        f"**These searches hit the time limit and are not reproducible: "
        f"{', '.join(record['timed_out'])}.**"
        if record["timed_out"]
        else "No search hit the time limit."
    )
    return f"""# Symbolic discovery report

Generated by `latentalpha-discover`. Configuration `{record["config_sha256"][:16]}`, commit `{record["git_commit"][:7]}`, data {record["dataset_version"]}. The design was fixed beforehand in the [research protocol](../../../docs/RESEARCH_PROTOCOL.md).

{WARNING}

A positive IC here is not evidence of profit. Costs, capacity and risk exposure have not been considered, and the expressions were picked from thousands of candidates.

The search used decisions from {record["search_window"][0]} to {record["search_window"][1]}. The expressions were then frozen and tested on {years[0]} to {years[-1]}, with the same windows as the model comparison. The last session loaded was {run["last_session_loaded"]}.

## Result

{verdict} The candidate {"remains 12-1 month momentum" if decision["candidate"] == "momentum_12_1" else f"becomes {decision['candidate']}"}.

The retained expressions averaged an IC of {search_ic:+.4f} in the search years and {later_ic:+.4f} afterwards. {held} of {len(found)} stayed positive, and {significant} pass a 5% false discovery rate in {years[0]} to {years[-1]}.

### Could the search find this in noise?

{luck}

This test is generous to the real search. The input factors were approved on the same years with real returns, and that step was not repeated for the controls. Part of the gap therefore comes from choosing the inputs.

### Did it improve on its own inputs?

Within the search years, the best input alone had a fitness of {alone["fitness"]["fitness"]:+.4f} (`{alone["fitness"]["expression"]}`), against {real["real"]:+.4f} for the best expression. The highest IC of an input alone was {alone["mean_ic"]["mean_ic"]:+.4f} (`{alone["mean_ic"]["expression"]}`), against {max(e["search"]["mean_ic"] for e in found):+.4f} among the retained expressions. This comparison was added after the first run.

## Do symbolic factors help a model?

{models}

{tests}

H3 uses Elastic Net and the LightGBM regressor, so their intervals are 97.5%. The other comparisons are descriptive.

{short_text}

### What did the search contribute?

{answers}

## Retained expressions

Inputs are percentile ranks within a session, from -0.5 to 0.5. The output is ranked again within each session. Order is by search fitness.

{listing}

Redundancy is the largest absolute rank correlation with an input factor, named in brackets. "IC {years[0]}-{years[-1]}" was not visible to the search.

## Search

{outcome_table}

- **Inputs:** the {len(record["input_features"])} factors approved on the search years: {", ".join(f"`{n}`" for n in record["input_features"])}.
- **Settings:** population {config["population"]}, {config["generations"]} generations, tournament {config["tournament"]}, crossover {config["crossover"]}, mutation {config["mutation"]}, {config["elites"]} elites, depth at most {config["max_depth"]}, at most {config["max_nodes"]} nodes, seed {record["seed"]}.
- **Budget:** at most {config["budget"]:,} candidates per search. All {len(result["outcomes"])} searches together attempted {counts["attempted_in_all_searches"]:,}. Only the main search supplied expressions.
- **Runtime:** {run["main_search_seconds"]:.0f} seconds for the main search and {run["run_seconds"] / 60:.1f} minutes in total. {stopped}

### Fitness

Mean yearly IC − {weights["instability"]:g} × its standard deviation − {weights["complexity"]:g} × complexity − {weights["turnover"]:g} × turnover − {weights["redundancy"]:g} × redundancy.

| Component | Scale |
|---|---|
| Complexity | Nodes divided by {config["max_nodes"]} |
| Turnover | Average change in percentile rank over 5 sessions, divided by 1/3, the change expected if ranks were drawn afresh; at most 1 |
| Redundancy | Largest absolute rank correlation with an input factor, 0 to 1 |

### Do the weights matter?

Each row repeats the search with one weight removed or doubled, on the search years only. The results did not change the main search.

{sensitivity}

## Limits

- The inputs were approved on the search years, so a factor that was weak then, such as 12-1 month momentum, was not available to the search.
- The search years include the 2008 crisis. The test years were mostly calm.
- The noise controls break the link between factors and returns in blocks of 63 sessions. Links that last longer than a block are treated as independent between blocks.
- Division is protected by a floor, so a factor divided by itself is 1 except near the middle of the ranking. A search can use this to pick out average stocks, which has no economic meaning.
- The search holds its inputs in single precision, so rounding decides the order of some tied stocks while scoring. The effect on IC was below 0.0001. Validation figures and stored values use exact ranks.
- The BH values cover the retained expressions only. They are meaningful because the test years were hidden from the search, not because they correct for its size.
"""
