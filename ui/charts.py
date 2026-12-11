"""Interactive Altair charts, with the same styles as the report figures."""
from __future__ import annotations

import altair as alt
import pandas as pd

from src.visualization import (BLUE, JUDGMENT_COLORS, MODEL_STYLE, ORANGE, AQUA,
                               RED, short_label)

LEGEND = alt.Legend(title=None, orient="bottom", columns=5, symbolSize=500,
                    symbolStrokeWidth=2.5, labelLimit=200, symbolType="stroke")

CATEGORY_AXIS = alt.Axis(labelLimit=220, labelOverlap=False)


def best_first(data: pd.DataFrame) -> list:
    return data.sort_values("value", ascending=False)["label"].tolist()


def curve_chart(curves: pd.DataFrame, keys: list, height: int = 430,
                points: bool = False, order: str | None = None) -> alt.Chart:
    """Precision against recall, one line per model."""
    data = curves[curves["model"].isin(keys)].assign(
        label=lambda d: d["model"].map(short_label))
    labels = [short_label(k) for k in keys]
    colors = [MODEL_STYLE[k][1] for k in keys]
    dashes = [list(MODEL_STYLE[k][2]) or [1, 0] for k in keys]
    encoding = {
        "x": alt.X("recall:Q", title="Recall", scale=alt.Scale(domain=[0, 1])),
        "y": alt.Y("precision:Q", title="Precision", scale=alt.Scale(domain=[0, 1.02])),
        "color": alt.Color("label:N", scale=alt.Scale(domain=labels, range=colors),
                           legend=LEGEND),
        "strokeDash": alt.StrokeDash(
            "label:N", scale=alt.Scale(domain=labels, range=dashes), legend=LEGEND),
        "tooltip": [alt.Tooltip("label:N", title="Model"),
                    alt.Tooltip("recall:Q", format=".3f"),
                    alt.Tooltip("precision:Q", format=".3f")],
    }
    if order:
        encoding["order"] = alt.Order(f"{order}:Q")
    mark = alt.Chart(data).mark_line(
        strokeWidth=2.2, point=alt.OverlayMarkDef(size=45) if points else False)
    return mark.encode(**encoding).properties(height=height)


def judgment_bars(values: pd.Series, judgments: dict, title: str) -> alt.Chart:
    """Models ranked on one metric, coloured by the judgments they used."""
    data = pd.DataFrame({
        "label": [short_label(k) for k in values.index],
        "value": values.to_numpy(),
        "judgments": [JUDGMENT_COLORS[judgments[k]][1] for k in values.index],
    })
    present = [(color, label) for key, (color, label) in JUDGMENT_COLORS.items()
               if label in set(data["judgments"])]
    base = alt.Chart(data).encode(
        y=alt.Y("label:N", sort=best_first(data), title=None, axis=CATEGORY_AXIS),
        x=alt.X("value:Q", title=title,
                scale=alt.Scale(domain=[0, float(data["value"].max()) * 1.12])),
        tooltip=[alt.Tooltip("label:N", title="Model"),
                 alt.Tooltip("value:Q", title=title, format=".4f"),
                 alt.Tooltip("judgments:N", title="Judgments")])
    bars = base.mark_bar(cornerRadiusEnd=4).encode(color=alt.Color(
        "judgments:N", scale=alt.Scale(domain=[l for _, l in present],
                                       range=[c for c, _ in present]),
        legend=alt.Legend(title=None, orient="bottom", columns=1, labelLimit=400)))
    text = base.mark_text(align="left", dx=4, fontSize=11, color="#191919").encode(
        text=alt.Text("value:Q", format=".3f"))
    # the height given to Streamlit includes the axis and the legend
    return (bars + text).properties(height=26 * len(data) + 140)


def grouped_bars(table: pd.DataFrame, metrics: list) -> alt.Chart:
    """``table``: rows = model keys, columns = metric labels."""
    table = table[metrics].rename(index=short_label)
    order = table[metrics[0]].sort_values(ascending=False).index.tolist()
    data = table.rename_axis("label").reset_index().melt(
        "label", var_name="metric", value_name="value")
    return alt.Chart(data).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("label:N", title=None, sort=order, axis=CATEGORY_AXIS),
        yOffset=alt.YOffset("metric:N", sort=metrics),
        x=alt.X("value:Q", title=None),
        color=alt.Color("metric:N", sort=metrics,
                        scale=alt.Scale(domain=metrics,
                                        range=[BLUE, ORANGE, AQUA][:len(metrics)]),
                        legend=alt.Legend(title=None, orient="bottom")),
        tooltip=[alt.Tooltip("label:N", title="Model"), "metric:N",
                 alt.Tooltip("value:Q", format=".4f")],
    ).properties(height=len(order) * (11 * len(metrics) + 8) + 100)


def signed_bars(values: pd.Series, title: str, number_format: str = "+.1f",
                height: int | None = None) -> alt.Chart:
    """Bars around zero: blue above, red below."""
    data = pd.DataFrame({"label": values.index.astype(str), "value": values.to_numpy()})
    return alt.Chart(data).mark_bar(cornerRadius=3).encode(
        y=alt.Y("label:N", sort=best_first(data), title=None, axis=CATEGORY_AXIS),
        x=alt.X("value:Q", title=title),
        color=alt.condition(alt.datum.value >= 0, alt.value(BLUE), alt.value(RED)),
        tooltip=[alt.Tooltip("label:N", title=""),
                 alt.Tooltip("value:Q", title=title, format=number_format)],
    ).properties(height=height or 24 * len(data) + 80)


def column_bars(data: pd.DataFrame, x: str, y: str, x_title: str,
                y_title: str, height: int = 230) -> alt.Chart:
    return alt.Chart(data).mark_bar(color=BLUE, cornerRadiusEnd=3).encode(
        x=alt.X(f"{x}:O", title=x_title, axis=alt.Axis(labelAngle=0, labelOverlap=True)),
        y=alt.Y(f"{y}:Q", title=y_title),
        tooltip=[alt.Tooltip(f"{x}:O", title=x_title),
                 alt.Tooltip(f"{y}:Q", title=y_title)],
    ).properties(height=height)


def rank_strip(rows: pd.DataFrame, model_order: list) -> alt.Chart:
    """One cell per (model, rank): filled when the document is relevant."""
    return alt.Chart(rows).mark_rect(stroke="white", strokeWidth=2,
                                     cornerRadius=3).encode(
        x=alt.X("rank:O", title="Rank", axis=alt.Axis(labelAngle=0, labelOverlap=True)),
        y=alt.Y("label:N", title=None, sort=model_order, axis=CATEGORY_AXIS),
        color=alt.Color("status:N", scale=alt.Scale(
            domain=["Relevant", "Not relevant"], range=[BLUE, "#e7e7e7"]),
            legend=alt.Legend(title=None, orient="bottom")),
        tooltip=[alt.Tooltip("label:N", title="Model"), "rank:O",
                 alt.Tooltip("doc_id:Q", title="Document"), "status:N"],
    ).properties(height=32 * len(model_order) + 110)
