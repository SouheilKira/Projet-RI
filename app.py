"""Streamlit dashboard:   streamlit run app.py"""
import streamlit as st

from src.data_loader import DataError
from ui import analysis, common, comparison, dashboard, explorer, ltr_page, visuals

st.set_page_config(page_title="MEDLINE IR evaluation", page_icon="🔎", layout="wide")

PAGES = [
    st.Page(dashboard.render, title="Dashboard", url_path="dashboard", default=True),
    st.Page(explorer.render, title="Query explorer", url_path="explorer"),
    st.Page(comparison.render, title="Model comparison", url_path="comparison"),
    st.Page(visuals.render, title="Visualizations", url_path="visualizations"),
    st.Page(analysis.render, title="Query analysis", url_path="query-analysis"),
    st.Page(ltr_page.render, title="Learning to Rank", url_path="learning-to-rank"),
]

# use more of the window, so the metric tables fit without sideways scrolling
st.html("<style>[data-testid='stMainBlockContainer']"
        "{padding-left: 2.5rem; padding-right: 2.5rem;}</style>")
page = st.navigation(PAGES)
try:
    common.load_experiment()
except (DataError, FileNotFoundError) as error:
    st.error(f"The project data could not be loaded.\n\n{error}")
    st.stop()
page.run()
