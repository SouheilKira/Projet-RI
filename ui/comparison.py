"""All models side by side: table, charts, Gain (%), significance."""
from __future__ import annotations

import streamlit as st

from src import config, evaluation, evaluation_runner as runner
from src.visualization import short_label

from . import charts, common


def render():
    experiment = common.load_experiment()
    st.title("Model comparison")

    hide = st.toggle("Hide the models that use the query's own relevance judgments",
                     key="comparison_hide")
    keys = [k for k in experiment.rankings
            if not (hide and experiment.judgments[k] == runner.SAME_QUERY)]
    table = common.summary_table(experiment, keys)
    st.dataframe(common.highlight_best(table), width="stretch",
                 height=common.table_height(len(table)),
                 column_config=common.metric_columns(table))
    st.caption(
        "Averages over the 30 queries; the best value of each column is highlighted. "
        f"Precision, Recall and F1 use the top {config.RETRIEVED_CUTOFF} documents "
        "(fewer if the model retrieves fewer). MAP, Interpolated MAP and MRR use the "
        "whole ranking.")
    st.download_button("Download this table (CSV)", table.to_csv(),
                       "metrics.csv", "text/csv")

    chart_tab, gain_tab, test_tab, dcg_tab = st.tabs(
        ["Charts", "Gain (%)", "Statistical significance", "DCG formulas"])

    with chart_tab:
        metric = st.selectbox("Metric", list(evaluation.METRIC_LABELS),
                              index=list(evaluation.METRIC_LABELS).index("average_precision"),
                              format_func=evaluation.METRIC_LABELS.get,
                              key="comparison_metric")
        st.altair_chart(charts.judgment_bars(
            experiment.summary.loc[keys, metric], experiment.judgments,
            evaluation.METRIC_LABELS[metric]), width="stretch")

    with gain_tab:
        options = list(experiment.rankings)
        baseline = st.selectbox(
            "Baseline model", options, index=options.index(config.GAIN_BASELINE),
            format_func=experiment.names.get, key="comparison_baseline")
        st.latex(r"Gain(\%)=\frac{\overline{nDCG@20}_{model}-"
                 r"\overline{nDCG@20}_{baseline}}{\overline{nDCG@20}_{baseline}}"
                 r"\times 100\qquad\text{(queries I1 to I10)}")
        gains = runner.gain_table(experiment, baseline).loc[keys]
        others = gains.drop(index=baseline, errors="ignore")["gain_percent"]
        st.altair_chart(charts.signed_bars(
            others.rename(short_label),
            f"Gain over {short_label(baseline)} (%)"), width="stretch")
        shown = gains.rename(index=experiment.names, columns={
            "mean_ndcg": "Mean nDCG@20 (I1-I10)", "gain_percent": "Gain (%)"})
        shown.index.name = "Model"
        st.dataframe(common.highlight_best(shown), width="stretch",
                     height=common.table_height(len(shown)))
        st.markdown("**nDCG@20 of each query I1-I10**")
        detail = runner.gain_per_query(experiment)[keys].rename(columns=short_label)
        detail.index = [f"I{q}" for q in detail.index]
        st.dataframe(detail.style.format(precision=3), width="stretch",
                     height=common.table_height(len(detail)))
        with st.expander("Gain of every model over every other model (%)"):
            matrix = runner.gain_matrix(experiment).loc[keys, keys].rename(
                index=short_label, columns=short_label)
            st.dataframe(matrix.style.format(precision=1), width="stretch",
                         height=common.table_height(len(matrix)))
            st.caption("Row model compared with column model.")

    with test_tab:
        reference = runner.reference_model(experiment)
        st.markdown(
            f"Each model against **{experiment.names[reference]}** (best MAP without "
            "judgments), paired on the 30 per-query AP values. A p-value below 0.05 "
            "suggests the difference is not due to the choice of queries. No "
            "correction is applied for making several comparisons.")
        tests = runner.significance(experiment).drop(columns="reference")
        tests = tests.loc[[k for k in keys if k != reference]].rename(
            index=experiment.names, columns={
                "map_difference": "MAP difference", "queries_better": "Queries better",
                "queries_worse": "Queries worse", "t_test_p": "t-test p",
                "wilcoxon_p": "Wilcoxon p"})
        tests.index.name = "Model"
        st.dataframe(tests.style.format({"MAP difference": "{:+.4f}", "t-test p": "{:.2g}",
                                         "Wilcoxon p": "{:.2g}"}), width="stretch",
                     height=common.table_height(len(tests)))

    with dcg_tab:
        st.markdown(
            "Two DCG formulas are common. The project uses **log2(i+1)**; check which "
            "one the lecture notes give (`DCG_DISCOUNT` in `src/config.py`).")
        variants = runner.dcg_variants(experiment).loc[keys].rename(index=experiment.names)
        variants.index.name = "Model"
        st.dataframe(common.highlight_best(variants), width="stretch",
                     height=common.table_height(len(variants)))
