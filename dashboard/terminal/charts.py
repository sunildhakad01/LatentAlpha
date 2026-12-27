"""Chart building blocks in the terminal's colours."""

import pandas as pd
import plotly.graph_objects as go

TEAL, BLUE, ORANGE, PINK = "#14B8A6", "#60A5FA", "#D9822B", "#D9679F"
SERIES = (TEAL, BLUE, ORANGE, PINK)
UP, DOWN = "#3FA66B", "#D1605E"
TEXT, MUTED, GRID, SURFACE = "#E5E7EB", "#94A3B8", "#1E2B42", "#111C2E"
QUIET = "#475569"
DIVERGING = [[0, BLUE], [0.5, SURFACE], [1, ORANGE]]


def style(
    figure: go.Figure,
    *,
    height: int = 300,
    y: str = "",
    x: str = "",
    yformat: str | None = None,
    xformat: str | None = None,
    legend: bool | None = None,
) -> go.Figure:
    named = sum(1 for t in figure.data if t.name and t.showlegend is not False)
    figure.update_layout(
        height=height,
        margin={"l": 8, "r": 12, "t": 28 if named > 1 else 10, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": MUTED, "size": 12},
        hoverlabel={"bgcolor": SURFACE, "bordercolor": GRID, "font": {"color": TEXT}},
        showlegend=named > 1 if legend is None else legend,
        legend={"orientation": "h", "y": 1.0, "yanchor": "bottom", "x": 0, "title": None},
        bargap=0.35,
    )
    figure.update_xaxes(
        title=x or None, gridcolor=GRID, zeroline=False, automargin=True, tickformat=xformat
    )
    figure.update_yaxes(
        title=y or None, gridcolor=GRID, zeroline=False, automargin=True, tickformat=yformat
    )
    return figure


def lines(
    series: dict[str, tuple], colours: dict[str, str] | None = None, *, zero=False, **layout
) -> go.Figure:
    """``series`` maps a name to its x and y values."""
    figure = go.Figure()
    for i, (name, (x, y)) in enumerate(series.items()):
        colour = (colours or {}).get(name, SERIES[i % len(SERIES)])
        figure.add_scatter(x=x, y=y, name=name, mode="lines", line={"color": colour, "width": 1.8})
    if zero:
        figure.add_hline(y=0, line_color=QUIET, line_width=1)
    figure.update_layout(hovermode="x unified")
    return style(figure, **layout)


def area(x, y, colour: str = DOWN, /, **layout) -> go.Figure:
    figure = go.Figure(
        go.Scatter(
            x=x, y=y, mode="lines", line={"color": colour, "width": 1.2}, fill="tozeroy",
            fillcolor="rgba(209,96,94,0.18)",
        )
    )  # fmt: skip
    return style(figure, **layout)


def bars(x, y, colour=TEAL, /, *, horizontal=False, zero=False, text=None, **layout) -> go.Figure:
    figure = go.Figure(
        go.Bar(
            x=y if horizontal else x,
            y=x if horizontal else y,
            orientation="h" if horizontal else "v",
            marker_color=colour,
            text=text,
            textposition="outside" if text is not None else None,
            cliponaxis=False,
        )
    )
    style(figure, **layout)
    if isinstance(next(iter(x)), str):
        # Otherwise labels such as "2" are read as numbers and the others disappear.
        axis = figure.update_yaxes if horizontal else figure.update_xaxes
        axis(type="category")
    if text is not None:  # room for the labels
        values = [float(v) for v in y]
        low, high = min(0.0, *values), max(0.0, *values)
        room = 0.2 * (high - low)
        axis = figure.update_xaxes if horizontal else figure.update_yaxes
        axis(range=[low - room * (low < 0), high + room])
    if zero:
        add = figure.add_vline if horizontal else figure.add_hline
        add(**{"x" if horizontal else "y": 0}, line_color=QUIET, line_width=1)
    return figure


def intervals(
    data: pd.DataFrame, label: str, middle: str, low: str, high: str, marked=(), **layout
) -> go.Figure:
    """Estimates with their intervals, one row each. ``marked`` rows are highlighted."""
    data = data.iloc[::-1]
    colours = [TEAL if v in marked or not len(marked) else QUIET for v in data[label]]
    figure = go.Figure()
    for (_, row), colour in zip(data.iterrows(), colours, strict=True):
        figure.add_scatter(
            x=[row[low], row[high]], y=[row[label]] * 2, mode="lines",
            line={"color": colour, "width": 2}, hoverinfo="skip", showlegend=False,
        )  # fmt: skip
    figure.add_scatter(
        x=data[middle],
        y=data[label],
        mode="markers",
        marker={"color": colours, "size": 8},
        customdata=data[[low, high]],
        hovertemplate="%{y}: %{x:.4f}<br>%{customdata[0]:.4f} to %{customdata[1]:.4f}<extra></extra>",
        showlegend=False,
    )
    layout.setdefault("height", 60 + 24 * len(data))
    style(figure, **layout)
    left, right = min(0.0, data[low].min()), max(0.0, data[high].max())
    room = 0.05 * (right - left)
    figure.update_xaxes(range=[left - room, right + room])
    figure.add_vline(x=0, line_color=MUTED, line_width=1)
    figure.update_yaxes(type="category", showgrid=False)
    return figure


def heatmap(z, x, y, /, *, limit: float, text=False, digits: int = 2, **layout) -> go.Figure:
    figure = go.Figure(
        go.Heatmap(
            z=z, x=x, y=y, zmin=-limit, zmax=limit, colorscale=DIVERGING, xgap=1, ygap=1,
            texttemplate=f"%{{z:.{digits}f}}" if text else None,
            textfont={"color": TEXT},
            hovertemplate=f"%{{y}} · %{{x}}: %{{z:.{digits + 1}f}}<extra></extra>",
            colorbar={"thickness": 8, "outlinewidth": 0, "tickfont": {"color": MUTED}},
        )
    )  # fmt: skip
    style(figure, **layout)
    figure.update_xaxes(showgrid=False, type="category")
    figure.update_yaxes(showgrid=False, type="category", autorange="reversed")
    return figure


def expression_tree(nodes, edges) -> go.Figure:
    figure = go.Figure()
    for a, b in edges:
        figure.add_scatter(
            x=[nodes[a][0], nodes[b][0]], y=[-nodes[a][1], -nodes[b][1]], mode="lines",
            line={"color": QUIET, "width": 1.5}, hoverinfo="skip",
        )  # fmt: skip
    parents = {a for a, _ in edges}
    names = [f"  {n[2]}" if i in parents else n[2] for i, n in enumerate(nodes)]
    figure.add_scatter(
        x=[n[0] for n in nodes],
        y=[-n[1] for n in nodes],
        mode="markers+text",
        text=names,
        textposition=[
            "middle right" if i in parents else "bottom center" for i in range(len(nodes))
        ],
        textfont={"color": TEXT, "size": 12},
        marker={
            "size": 12,
            "color": [BLUE if i in parents else TEAL for i in range(len(nodes))],
        },
        hoverinfo="text",
    )
    depth = max(n[1] for n in nodes)
    style(figure, height=120 + 75 * depth, legend=False)
    width = max(n[0] for n in nodes)
    figure.update_xaxes(visible=False, range=[-0.7, width + 0.7])
    figure.update_yaxes(visible=False, range=[-depth - 0.5, 0.3])
    return figure
