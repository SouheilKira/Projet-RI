"""Run one query with one model and read the retrieved documents."""
from __future__ import annotations

import html
import re

import pandas as pd
import streamlit as st

from src import evaluation

from . import common

TILES = [("average_precision", "AP"), ("p_at_5", "P@5"), ("p_at_10", "P@10"),
         ("r_precision", "R-Precision"), ("reciprocal_rank", "RR"),
         ("ndcg", "nDCG@20")]


def highlight_terms(text: str, preprocessor, query_stems: set) -> str:
    """HTML of ``text`` with the words matching a query term marked."""
    pieces, end = [], 0
    for match in re.finditer(preprocessor.pattern, text):
        token = match.group()
        matched = (token.lower() not in preprocessor.stopwords
                   and preprocessor.stem(token) in query_stems)
        pieces.append(html.escape(text[end:match.start()]))
        pieces.append(f"<mark>{html.escape(token)}</mark>" if matched
                      else html.escape(token))
        end = match.end()
    pieces.append(html.escape(text[end:]))
    return ("<div style='line-height:1.7; white-space:pre-line'>"
            + "".join(pieces) + "</div>")


def render():
    experiment = common.load_experiment()
    dataset = experiment.dataset
    st.title("Query explorer")

    query_id = common.query_selector(experiment, "explorer_query")
    left, middle = st.columns([2, 1])
    model_key = left.selectbox(
        "Retrieval model", list(experiment.rankings),
        format_func=experiment.names.get, key="explorer_model")
    top_n = middle.slider("Documents to show", 5, 100, 20, step=5, key="explorer_top")

    query = dataset.queries[query_id]
    relevant = dataset.qrels[query_id]
    stems = experiment.index.preprocessor(query)
    st.info(f"**I{query_id}**: {' '.join(query.split())}")
    st.caption(f"Index terms: {', '.join(stems)}   |   {len(relevant)} relevant "
               "documents in MED.REL")
    common.judgment_note(experiment, model_key)

    ranking = experiment.rankings[model_key][query_id]
    row = experiment.per_query.query(
        "model == @model_key and query_id == @query_id").iloc[0]
    for column, (metric, label) in zip(st.columns(len(TILES)), TILES):
        column.metric(label, f"{row[metric]:.3f}", border=True)

    if not ranking:
        st.warning("No document is retrieved: under this model every document has "
                   "probability zero (none contains all the query terms).")
        return

    shown = ranking[:top_n]
    results = pd.DataFrame({
        "Rank": range(1, len(shown) + 1),
        "Document": [doc for doc, _ in shown],
        "Score": [score for _, score in shown],
        "Relevant": ["✅ yes" if doc in relevant else "no" for doc, _ in shown],
        "Beginning of the text": [" ".join(dataset.documents[doc].split())[:120]
                                  for doc, _ in shown],
    })
    st.dataframe(results, hide_index=True, width="stretch",
                 height=common.table_height(min(len(results), 20)),
                 column_config={"Score": st.column_config.NumberColumn(format="%.4f")})
    found = sum(doc in relevant for doc, _ in shown)
    st.caption(f"{found} of the {len(relevant)} relevant documents are in these "
               f"{len(shown)} results. Score: higher is better"
               + (" (log probability)." if model_key.startswith("lm_") else "."))

    st.subheader("Inspect a document")
    doc_id = st.selectbox(
        "Document", [doc for doc, _ in shown], key="explorer_doc",
        format_func=lambda d: f"Document {d}" + ("  (relevant)" if d in relevant else ""))
    status = ("**Relevant** to this query according to MED.REL." if doc_id in relevant
              else "Not judged relevant to this query in MED.REL.")
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown(status)
        st.html(highlight_terms(dataset.documents[doc_id],
                                experiment.index.preprocessor, set(stems)))
    with right:
        st.markdown("**Rank of this document under every model**")
        positions = []
        for key, by_query in experiment.rankings.items():
            order = [d for d, _ in by_query[query_id]]
            positions.append(str(order.index(doc_id) + 1) if doc_id in order
                             else "not retrieved")
        st.dataframe(pd.DataFrame({
            "Model": [experiment.names[k] for k in experiment.rankings],
            "Rank": positions}), hide_index=True, width="stretch", height=458)

    missed = sorted(relevant - {doc for doc, _ in shown})
    with st.expander(f"Relevant documents not shown above ({len(missed)})"):
        order = [d for d, _ in ranking]
        st.dataframe(pd.DataFrame({
            "Document": missed,
            "Rank": [str(order.index(d) + 1) if d in order else "not retrieved"
                     for d in missed],
            "Beginning of the text": [" ".join(dataset.documents[d].split())[:120]
                                      for d in missed],
        }), hide_index=True, width="stretch")
    st.caption(f"{evaluation.METRIC_LABELS['ndcg']} uses binary gains and the "
               "log2(rank + 1) discount.")
