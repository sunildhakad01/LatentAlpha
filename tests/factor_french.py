"""Invented factor returns in the layout of the French tables."""

import numpy as np
import polars as pl


def write_noise_factors(folder, dates):
    rng = np.random.default_rng(9)
    folder.mkdir(parents=True, exist_ok=True)

    def table(name, columns):
        values = {c: rng.normal(0.0002, 0.008, len(dates)) for c in columns}
        if "rf" in values:
            values["rf"] = np.full(len(dates), 0.00001)
        frame = pl.DataFrame({"session_date": dates} | values)
        frame.write_parquet(folder / f"{name}.parquet")

    table("ff3_daily", ["mkt_rf", "smb", "hml", "rf"])
    table("ff5_daily", ["mkt_rf", "smb", "hml", "rmw", "cma", "rf"])
    table("mom_daily", ["mom"])
    return folder
