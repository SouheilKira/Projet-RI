"""Project overview, dataset statistics and index look-up."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src import config, evaluation_runner as runner

from . import charts, common


def render():
    experiment = common.load_experiment()
    stats = runner.dataset_statistics(experiment)
    st.title("MEDLINE retrieval systems evaluation")
    st.caption("LAB 5  |  Information Retrieval, M2 SII, USTHB  |  "
               "11 retrieval models + Learning to Rank on 30 queries")

    cards = [
        ("Documents", f"{stats['documents']:,}"),
        ("Queries", stats["queries"]),
        ("Judgments", stats["judgments"]),
        ("Index terms", f"{stats['vocabulary_size']:,}"),
        ("Avg. length", f"{stats['average_document_length']:.1f}"),
        ("Rel. / query", f"{stats['relevant_per_query_mean']:.1f}"),
    ]
    for column, (label, value) in zip(st.columns(len(cards)), cards):
        column.metric(label, value, border=True)

    summary = experiment.summary
    reference = runner.reference_model(experiment)
    st.success(
        f"Best model that uses no relevance judgment: **{experiment.names[reference]}** "
        f"(MAP {summary.loc[reference, 'average_precision']:.3f}, "
        f"nDCG@20 {summary.loc[reference, 'ndcg']:.3f}).")

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Mean Average Precision")
        st.altair_chart(charts.judgment_bars(
            summary["average_precision"], experiment.judgments, "MAP"),
            width="stretch")
    with right:
        st.subheader("Available models")
        st.dataframe(pd.DataFrame({
            "Model": [experiment.names[k] for k in experiment.rankings],
            "Judgments used": [experiment.judgments[k] for k in experiment.rankings],
        }), hide_index=True, width="stretch",
            height=common.table_height(len(experiment.rankings)))

    st.subheader("Collection")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Relevant documents per query** (MED.REL)")
        relevant = pd.DataFrame(
            [(q, len(d)) for q, d in sorted(experiment.dataset.qrels.items())],
            columns=["query", "relevant"])
        st.altair_chart(charts.column_bars(
            relevant, "query", "relevant", "Query", "Relevant documents"),
            width="stretch")
    with right:
        st.markdown("**Document lengths** (index terms per document)")
        counts, edges = np.histogram(experiment.index.doc_len, bins=20)
        histogram = pd.DataFrame({"length": edges[:-1].astype(int), "documents": counts})
        st.altair_chart(charts.column_bars(
            histogram, "length", "documents", "Length (from)", "Documents"),
            width="stretch")

    st.subheader("Indexing and preprocessing")
    st.markdown("Regex tokenization, NLTK English stop words, Porter stemming, then "
                "TF-IDF with the Lab 1 formula:")
    st.latex(r"w(t,d)=\frac{freq(t,d)}{\max_{t'} freq(t',d)}\times"
             r"\log_{10}\!\left(1+\frac{N}{n_t}\right)")
    with st.expander("Tokenizer regular expression"):
        st.code(config.TOKEN_REGEX, language=None)

    st.markdown("**Inverted index look-up**")
    word = st.text_input("Word", value="lens", key="index_word")
    index = experiment.index
    stems = index.preprocessor(word)
    if not stems:
        st.info("This word is removed by preprocessing (stop word or no token).")
        return
    for stem in stems:
        if stem not in index.inverted_index:
            st.info(f"'{stem}' is not in the index.")
            continue
        postings = pd.DataFrame(
            [(doc, freq, weight)
             for doc, (freq, weight) in index.inverted_index[stem].items()],
            columns=["Document", "Frequency", "TF-IDF weight"]
        ).sort_values(["TF-IDF weight", "Document"], ascending=[False, True])
        st.caption(f"Stem '{stem}' appears in {len(postings)} documents.")
        st.dataframe(postings, hide_index=True, width="stretch", height=240)
