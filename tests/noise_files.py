"""Raw price files holding random noise, in the layout of the real archive. Not market data."""

import numpy as np
from factor_data import noise_market
from helpers import HEADER

from latentalpha.data.calendar import sessions


def write_noise_files(folder, start, end, securities=36):
    """One file per invented stock ``noise00``, ``noise01``, … and one for the benchmark."""
    days = sessions(start, end)["session_date"].to_list()
    m = noise_market(securities=securities, sessions=len(days), seed=11)

    def write(kind, name, columns):
        path = folder / kind / f"{name}.us.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = (
            f"{day},{o:.4f},{h:.4f},{low:.4f},{c:.4f},{v:.0f},0"
            for day, o, h, low, c, v in zip(days, *columns, strict=True)
        )
        path.write_text(HEADER + "\n".join(rows) + "\n")

    for i in range(securities):
        write("Stocks", f"noise{i:02d}", (m.open[i], m.high[i], m.low[i], m.close[i], m.volume[i]))
    high, low = np.maximum(m.market_open, m.market_close), np.minimum(m.market_open, m.market_close)
    volume = np.full(len(days), 1e6)
    write("ETFs", "spy", (m.market_open, high * 1.001, low * 0.999, m.market_close, volume))
    return days
