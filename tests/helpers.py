"""Builders for synthetic price files. These are format fixtures, not market data."""

HEADER = "Date,Open,High,Low,Close,Volume,OpenInt\n"


def csv_rows(days, *, price=10.0, volume=1000):
    return [f"{d},{price},{price + 1},{price - 1},{price},{volume},0" for d in days]
