"""Learning to Rank: method, features and comparison with the 11 models."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src import config, evaluation_runner as runner
from src.visualization import short_label

from . import charts, common


def render():
    experiment = common.load_experiment()
    ltr = experiment.ltr
    st.title("Learning to Rank")
    st.markdown(
        f"**Pointwise** approach: a Random Forest regressor "
        f"({config.LTR_FOREST_PARAMS['n_estimators']} trees) predicts whether a "
        f"(query, document) pair is relevant from {len(ltr.feature_names)} features; "
        "documents are ranked by the prediction.\n\n"
        f"**No leakage:** {config.LTR_FOLDS}-fold cross-validation by query. A query "
        "is always ranked by a forest trained on the other folds, features never "
        "receive relevance judgments, and the settings were fixed before testing.")

    reference = runner.reference_model(experiment)
    test = runner.paired_test(experiment, "ltr", reference)
    cards = st.columns(4)
    cards[0].metric("LTR MAP", f"{experiment.summary.loc['ltr', 'average_precision']:.4f}",
                    border=True)
    cards[1].metric(f"{short_label(reference)} MAP",
                    f"{experiment.summary.loc[reference, 'average_precision']:.4f}",
                    border=True)
    cards[2].metric("Difference", f"{test['map_difference']:+.4f}", border=True)
    cards[3].metric("Wilcoxon p-value", f"{test['wilcoxon_p']:.2g}", border=True)
    if test["wilcoxon_p"] >= 0.05:
        st.info(f"No significant difference from {experiment.names[reference]}, the "
                "best model without judgments.")

    st.subheader("LTR against each of the 11 models")
    comparison = pd.DataFrame(
        [runner.paired_test(experiment, "ltr", k) for k in experiment.models])
    comparison["reference"] = comparison["reference"].map(experiment.names)
    comparison = comparison.drop(columns="model").rename(columns={
        "reference": "Compared with", "map_difference": "MAP difference (LTR - model)",
        "queries_better": "Queries LTR wins", "queries_worse": "Queries LTR loses",
        "t_test_p": "t-test p", "wilcoxon_p": "Wilcoxon p"})
    st.dataframe(comparison.style.format({
        "MAP difference (LTR - model)": "{:+.4f}", "t-test p": "{:.2g}",
        "Wilcoxon p": "{:.2g}"}), hide_index=True, width="stretch",
        height=common.table_height(len(comparison)))

    st.subheader("All metrics")
    metrics = common.summary_table(experiment, list(experiment.rankings))
    st.dataframe(common.highlight_best(metrics), width="stretch",
                 height=common.table_height(len(metrics)),
                 column_config=common.metric_columns(metrics))

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Feature importance")
        importance = pd.Series(ltr.importances.mean(axis=0), index=ltr.feature_names)
        st.altair_chart(charts.signed_bars(importance, "Mean impurity decrease",
                                           ".3f", height=640), width="stretch")
        st.caption("Impurity-based; correlated features share the credit.")
    with right:
        st.subheader(f"AP per query: LTR minus {short_label(reference)}")
        ap = experiment.per_query.pivot(index="query_id", columns="model",
                                        values="average_precision")
        difference = (ap["ltr"] - ap[reference]).rename(lambda q: f"I{q}")
        st.altair_chart(charts.signed_bars(difference, "AP difference", "+.3f",
                                           height=640), width="stretch")

    st.subheader("Folds")
    st.dataframe(pd.DataFrame({
        "Fold": range(1, len(ltr.folds) + 1),
        "Queries ranked by this fold's forest (held out from its training)":
            [", ".join(f"I{q}" for q in fold) for fold in ltr.folds],
    }), hide_index=True, width="stretch")
