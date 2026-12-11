"""Precision-Recall curves and the metric charts."""
from __future__ import annotations

import streamlit as st

from src import evaluation

from . import charts, common

BAR_GROUPS = {
    "P@5 and P@10": ["p_at_5", "p_at_10"],
    "RR and R-Precision": ["reciprocal_rank", "r_precision"],
    "Precision, Recall, F1": ["precision", "recall", "f1"],
}


def render():
    experiment = common.load_experiment()
    st.title("Evaluation visualizations")
    st.caption("Averages over the 30 queries. Hover for values.")

    keys = common.model_multiselect(experiment, "visuals_models")
    tabs = st.tabs(["Precision-Recall", "Interpolated Precision-Recall", "MAP",
                    "nDCG@20", *BAR_GROUPS])

    with tabs[0]:
        if keys:
            st.altair_chart(charts.curve_chart(
                common.rank_averaged_curves(), keys, order="rank"), width="stretch")
        else:
            st.info("Select at least one model.")
        st.caption("For every rank k: mean Recall@k against mean Precision@k.")

    with tabs[1]:
        if keys:
            st.altair_chart(charts.curve_chart(
                common.interpolated_curves(), keys, points=True), width="stretch")
        else:
            st.info("Select at least one model.")
        st.caption("11 recall levels; at each level the highest precision reached at "
                   "that recall or beyond, averaged over the queries.")

    summary = experiment.summary
    with tabs[2]:
        st.altair_chart(charts.judgment_bars(
            summary["average_precision"], experiment.judgments, "MAP"), width="stretch")
        st.altair_chart(charts.judgment_bars(
            summary["interpolated_ap"], experiment.judgments, "Interpolated MAP"),
            width="stretch")
    with tabs[3]:
        st.altair_chart(charts.judgment_bars(
            summary["ndcg"], experiment.judgments, "nDCG@20"), width="stretch")
    for tab, metrics in zip(tabs[4:], BAR_GROUPS.values()):
        with tab:
            labelled = summary.rename(columns=evaluation.METRIC_LABELS)
            st.altair_chart(charts.grouped_bars(
                labelled, [evaluation.METRIC_LABELS[m] for m in metrics]),
                width="stretch")

    with st.expander("Table view of the plotted values"):
        table = common.summary_table(experiment, list(experiment.rankings))
        st.dataframe(table.style.format(precision=4), width="stretch")
