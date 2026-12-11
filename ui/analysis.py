"""How different models behave on one query."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src import config, evaluation
from src.visualization import short_label

from . import charts, common


def curves_for_query(experiment, query_id, keys):
    """Raw and 11-point curves of one query as two long tables."""
    relevant = experiment.dataset.qrels[query_id]
    raw, interpolated = [], []
    for key in keys:
        ranking = [d for d, _ in experiment.rankings[key][query_id]]
        recall, precision = evaluation.precision_recall_points(ranking, relevant)
        if recall.size:
            end = int(recall.argmax()) + 1        # stop once recall stops rising
            raw.append(pd.DataFrame({"model": key, "rank": range(1, end + 1),
                                     "recall": recall[:end], "precision": precision[:end]}))
        interpolated.append(pd.DataFrame({
            "model": key, "recall": config.RECALL_LEVELS,
            "precision": evaluation.interpolated_precision(ranking, relevant)}))
    empty = pd.DataFrame(columns=["model", "rank", "recall", "precision"])
    return (pd.concat(raw) if raw else empty), pd.concat(interpolated)


def render():
    experiment = common.load_experiment()
    dataset = experiment.dataset
    st.title("Query analysis")

    query_id = common.query_selector(experiment, "analysis_query")
    keys = common.model_multiselect(experiment, "analysis_models",
                                    ("vsm", "lsi", "bm25", "lm_dirichlet", "ltr"))
    relevant = dataset.qrels[query_id]
    st.info(f"**I{query_id}**: {' '.join(dataset.queries[query_id].split())}")
    if not keys:
        st.warning("Select at least one model.")
        return

    orders = {k: [d for d, _ in experiment.rankings[k][query_id]] for k in keys}
    table = common.per_query_metrics(experiment, query_id, keys)
    best = table["AP"].idxmax()
    unseen = sorted(relevant - set().union(*(set(o[:20]) for o in orders.values())))
    st.markdown(
        f"**{len(relevant)}** relevant documents. Best average precision among the "
        f"selected models: **{best}** ({table['AP'].max():.3f}). "
        f"**{len(unseen)}** relevant documents are in no selected model's top 20.")

    st.subheader("Where the relevant documents are ranked")
    depth = st.slider("Ranks shown", 10, 50, 20, step=5, key="analysis_depth")
    cells = [{"label": short_label(k), "rank": position, "doc_id": doc,
              "status": "Relevant" if doc in relevant else "Not relevant"}
             for k in keys for position, doc in enumerate(orders[k][:depth], 1)]
    if cells:
        st.altair_chart(charts.rank_strip(
            pd.DataFrame(cells), [short_label(k) for k in keys]), width="stretch")
    st.caption("Filled cells early (left) mean relevant documents are found first. "
               "An empty row means the model retrieved nothing for this query.")

    st.subheader("Metrics for this query")
    st.dataframe(common.highlight_best(table), width="stretch",
                 height=common.table_height(len(table)),
                 column_config=common.metric_columns(table))

    raw, interpolated = curves_for_query(experiment, query_id, keys)
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Precision-Recall**")
        st.altair_chart(charts.curve_chart(raw, keys, 360, order="rank"), width="stretch")
    with right:
        st.markdown("**Interpolated Precision-Recall**")
        st.altair_chart(charts.curve_chart(interpolated, keys, 360, points=True),
                        width="stretch")

    st.subheader("Relevant and retrieved documents")
    rows = {"Document": sorted(relevant)}
    for key in keys:
        position = {doc: i for i, doc in enumerate(orders[key], 1)}
        rows[short_label(key)] = [position.get(d) for d in sorted(relevant)]
    ranks = pd.DataFrame(rows)
    ranks["Beginning of the text"] = [
        " ".join(dataset.documents[d].split())[:100] for d in sorted(relevant)]
    st.caption("Rank given to each relevant document (empty: not retrieved).")
    st.dataframe(ranks, hide_index=True, width="stretch",
                 column_config={short_label(k): st.column_config.NumberColumn(format="%d")
                                for k in keys})

    wrong = {short_label(k): [d for d in orders[k][:10] if d not in relevant]
             for k in keys}
    st.markdown("**Non-relevant documents in each top 10**")
    st.dataframe(pd.DataFrame({
        "Model": list(wrong),
        "Count": [len(v) for v in wrong.values()],
        "Documents": [", ".join(map(str, v)) or "none" for v in wrong.values()],
    }), hide_index=True, width="stretch")
