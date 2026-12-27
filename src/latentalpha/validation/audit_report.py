"""Render the negative-control report. Every number comes from the run."""

from __future__ import annotations

from latentalpha.factors.report import WARNING, _table

NAMES = {"ridge": "Ridge", "lgbm_regressor_tuned": "LightGBM, tuned"}


def _yes(value: bool) -> str:
    return "yes" if value else "**no**"


def _controls(found: dict) -> str:
    return _table(
        [
            "Model",
            "Real IC",
            "Control IC, average",
            "Control IC, range",
            "Controls with |t| > 1.96",
            "Controls at least as good",
        ],
        [
            [
                NAMES[n],
                f"{found[n]['real_ic']:.4f}",
                f"{found[n]['control_mean']:.4f}",
                f"{found[n]['control_range'][0]:.4f} to {found[n]['control_range'][1]:.4f}",
                f"{found[n]['controls_beyond_t_2']} of {found['runs']}",
                f"{found[n]['controls_as_good_as_real']} of {found['runs']}",
            ]
            for n in NAMES
        ],
    ).replace("|t|", "\\|t\\|")


def render(c: dict) -> str:
    perturbed = _table(
        [
            "Changed after",
            "Training rows compared",
            "Rows identical",
            "Factor choices identical",
            "Scores identical",
            "Decisions compared",
            "Largest weight gap",
        ],
        [
            [
                r["cut"],
                f"{r['training_rows_compared']:,}",
                _yes(r["training_rows_identical"]),
                _yes(r["factor_choices_identical"]),
                _yes(r["scores_identical"]),
                r["decisions_compared"],
                f"{r['largest_target_weight_gap']:.1g}",
            ]
            for r in c["future_perturbation"]
        ],
    )
    calibrated = _table(
        [
            "Signal changes over",
            "Standard deviation of mean IC",
            "Share with \\|t\\| > 1.96 (5% expected)",
            "Share with \\|t\\| > 3 (0.3% expected)",
        ],
        [
            [
                r["signal_memory"],
                f"{r['ic_standard_deviation']:.4f}",
                f"{r['beyond_t_1_96']:.1%}",
                f"{r['beyond_t_3']:.1%}",
            ]
            for r in c["calibration"]
        ],
    )
    invented = _table(
        [
            "Planted effect per day",
            "IC of the hidden signal",
            "Ridge IC",
            "Ridge t > 3",
            "LightGBM IC",
            "LightGBM t > 3",
        ],
        [
            [
                f"{r['planted_daily_return_per_unit'] * 1e4:.0f} bps",
                f"{r['ic_of_the_hidden_signal']:.4f}",
            ]
            + [
                cell
                for n in NAMES
                for cell in (
                    f"{r[n]['mean_ic']:.4f}",
                    f"{r[n]['markets_with_t_above_3']} of {r['markets']}",
                )
            ]
            for r in c["synthetic_markets_not_real_data"]
        ],
    )
    luck, book = (
        c["momentum_against_random_signals"],
        c["momentum_top_10_against_random_portfolios"],
    )
    low, high = luck["random_middle_95_percent"]
    places = _table(
        [
            "Measure",
            "Momentum top 10",
            "Random portfolios, middle 95%",
            "Median",
            "Share of random at least as good",
        ],
        [
            [
                label,
                f"{book[k]['momentum']:{style}}",
                " to ".join(f"{v:{style}}" for v in book[k]["random_middle_95_percent"]),
                f"{book[k]['random_median']:{style}}",
                f"{book[k]['one_sided_p']:.1%}",
            ]
            for k, label, style in (
                ("cagr", "CAGR", ".1%"),
                ("sharpe", "Sharpe, no risk-free rate for random", ".2f"),
            )
        ],
    )
    return f"""# Negative controls

{WARNING}

Development period only. The last session loaded is {c["last_session_loaded"]}.

## Changing the future

All later prices, volumes and memberships were rewritten. Nothing decided earlier may change.

{perturbed}

## Random features

Every factor was replaced by a random signal. Selection and both models then ran as usual.

{_controls(c["random_features"])}

## Permuted labels

Whole return paths were swapped between stocks inside blocks of 63 sessions.

{_controls(c["permuted_labels"])}

## Are the significance tests honest?

Random signals on the real returns of 2011 to 2014. The tests are too lenient for signals that change slowly, as momentum, volatility and beta do.

{calibrated}

## Is momentum more than luck?

- **IC.** 12-1 month momentum had a mean IC of {luck["momentum_ic"]:.4f}. Of {luck["draws"]:,} random signals that change as slowly, 95% lay between {low:.4f} and {high:.4f}; {luck["one_sided_p"]:.1%} did as well.
- **Portfolio.** {book["draws"]} portfolios of ten random stocks, with similar turnover and the same costs:

{places}

**This is a low bar.** Random signals treat every stock separately. Momentum bets on groups of similar stocks that rise and fall together, so its result is far less certain than these shares suggest. The usual test, with t near 2.7 for the IC, allows for that and is the stricter one here. Momentum was also picked as the best of many candidates.

## Invented markets

**Synthetic data, not market research.** Shows what the software can detect in four years of data. 200 invented stocks on the real calendar, {c["synthetic_markets_not_real_data"][0]["markets"]} markets for each effect size.

{invented}
"""
