"""Cached experiment and widgets shared by the pages."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src import evaluation, evaluation_runner as runner


@st.cache_resource(show_spinner="Indexing MEDLINE, running the 11 models and "
                                "training Learning to Rank (first start only)...")
def load_experiment() -> runner.Experiment:
    """The same pipeline as run_experiments.py; computed once per server."""
    return runner.run_experiment()


@st.cache_data(show_spinner=False)
def interpolated_curves() -> pd.DataFrame:
    return runner.interpolated_curves(load_experiment())


@st.cache_data(show_spinner=False)
def rank_averaged_curves() -> pd.DataFrame:
    curves = runner.rank_averaged_curves(load_experiment())
    keep = (curves["rank"] <= 100) | (curves["rank"] % 10 == 0) | (
        curves["rank"] == curves["rank"].max())      # lighter to draw
    return curves[keep]


def query_selector(experiment, widget_key: str) -> int:
    """Query drop-down whose choice is remembered from page to page."""
    queries = experiment.dataset.queries
    ids = sorted(queries)

    def remember():
        st.session_state["query_id"] = st.session_state[widget_key]

    def label(query_id):
        text = " ".join(queries[query_id].split())
        return f"I{query_id}  -  {text[:90]}{'...' if len(text) > 90 else ''}"

    current = st.session_state.get("query_id", ids[0])
    return st.selectbox("Query", ids, index=ids.index(current), format_func=label,
                        key=widget_key, on_change=remember)


def model_multiselect(experiment, widget_key: str,
                      default=("vsm", "lsi", "bm25", "lm_jm", "ltr")) -> list[str]:
    options = list(experiment.rankings)
    chosen = st.multiselect(
        "Models", options, default=[k for k in default if k in options],
        format_func=experiment.names.get, key=widget_key)
    return [k for k in options if k in chosen]      # keep the assignment order


# narrower headers, so that all eleven metrics fit on screen
COMPACT_HEADERS = {
    evaluation.METRIC_LABELS["precision"]: "Prec@20",
    evaluation.METRIC_LABELS["recall"]: "Rec@20",
    evaluation.METRIC_LABELS["f1"]: "F1@20",
    "Interpolated MAP": "Int. MAP",
    "Interpolated AP": "Int. AP",
    "R-Precision": "R-Prec",
}


def table_height(rows: int) -> int:
    """Pixel height showing ``rows`` data rows of a st.dataframe."""
    return 35 * (rows + 1) + 3


def metric_columns(table: pd.DataFrame) -> dict:
    """column_config giving the metric columns their short headers."""
    return {name: st.column_config.Column(COMPACT_HEADERS[name])
            for name in table.columns if name in COMPACT_HEADERS}


def highlight_best(table: pd.DataFrame, digits: int = 4):
    """Pandas Styler with the best value of every numeric column in bold."""
    numeric = list(table.select_dtypes("number").columns)

    def mark(column):
        best = column.max()
        return ["font-weight: 700; background-color: #dcecfc; color: #191919"
                if value == best else "" for value in column]

    return table.style.apply(mark, subset=numeric).format(
        precision=digits, subset=numeric)


def summary_table(experiment, keys) -> pd.DataFrame:
    table = experiment.table(experiment.summary.loc[keys])
    table.index.name = "Model"
    return table


def judgment_note(experiment, key: str) -> None:
    if experiment.judgments[key] == runner.SAME_QUERY:
        st.warning("This model estimates its weights from the relevance judgments "
                   "of the very query it is scored on, so its results are "
                   "optimistic (required by the assignment).")
    elif experiment.judgments[key] == runner.OTHER_QUERIES:
        st.caption("Learning to Rank: each query is ranked by a forest trained on "
                   "the other folds only.")


def per_query_metrics(experiment, query_id: int, keys) -> pd.DataFrame:
    rows = experiment.per_query[(experiment.per_query["query_id"] == query_id)
                                & experiment.per_query["model"].isin(keys)]
    table = rows.set_index("model").loc[keys].drop(columns="query_id")
    table = table.rename(index=experiment.names,
                         columns=evaluation.QUERY_METRIC_LABELS)
    table.index.name = "Model"
    return table
