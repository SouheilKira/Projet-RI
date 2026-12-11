"""The interface starts, every page renders, and shows the real results."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from ui.common import load_experiment

APP = str(Path(__file__).resolve().parents[1] / "app.py")
TIMEOUT = 300


def page_script(name):
    """AppTest runs a single page by calling its render function."""
    def script(module_name):
        import importlib
        importlib.import_module(f"ui.{module_name}").render()

    return AppTest.from_function(script, args=(name,), default_timeout=TIMEOUT)


def run_page(name):
    app = page_script(name).run()
    assert not app.exception, [e.value for e in app.exception]
    return app


def test_app_starts_on_the_dashboard():
    app = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert not app.exception
    assert app.title[0].value == "MEDLINE retrieval systems evaluation"
    values = {m.label: m.value for m in app.metric}
    assert values["Documents"] == "1,033"
    assert values["Queries"] == "30"
    assert values["Judgments"] == "696"


@pytest.mark.parametrize("name", ["dashboard", "explorer", "comparison",
                                  "visuals", "analysis", "ltr_page"])
def test_every_page_renders(name):
    run_page(name)


@pytest.mark.parametrize("model", ["vsm", "bm25", "bir_rel", "lm_dirichlet", "ltr"])
def test_explorer_shows_the_ranking_of_the_chosen_model(model):
    experiment = load_experiment()
    app = run_page("explorer")
    app.selectbox(key="explorer_query").set_value(3)
    app.selectbox(key="explorer_model").set_value(model)
    app.run()
    assert not app.exception
    table = app.dataframe[0].value
    ranking = experiment.rankings[model][3]
    assert table["Document"].tolist() == [d for d, _ in ranking[:20]]
    assert table["Score"].tolist() == pytest.approx([s for _, s in ranking[:20]])
    relevant = experiment.dataset.qrels[3]
    assert [v.endswith("yes") for v in table["Relevant"]] == [
        d in relevant for d, _ in ranking[:20]]


def test_explorer_handles_an_empty_ranking():
    experiment = load_experiment()
    empty = next(q for q, r in experiment.rankings["lm_mle"].items() if not r)
    app = run_page("explorer")
    app.selectbox(key="explorer_query").set_value(empty)
    app.selectbox(key="explorer_model").set_value("lm_mle")
    app.run()
    assert not app.exception
    assert any("No document is retrieved" in w.value for w in app.warning)


def test_comparison_table_shows_the_computed_metrics():
    experiment = load_experiment()
    app = run_page("comparison")
    table = app.dataframe[0].value
    assert len(table) == 12
    assert table["MAP"].tolist() == pytest.approx(
        experiment.summary["average_precision"].tolist())
    app.toggle(key="comparison_hide").set_value(True).run()
    assert len(app.dataframe[0].value) == 10


def test_comparison_baseline_can_change():
    app = run_page("comparison")
    app.selectbox(key="comparison_baseline").set_value("bm25").run()
    assert not app.exception


@pytest.mark.parametrize("name,key", [("analysis", "analysis_models"),
                                      ("visuals", "visuals_models")])
def test_pages_cope_with_no_model_and_all_models(name, key):
    app = run_page(name)
    app.multiselect(key=key).set_value([]).run()
    assert not app.exception
    app = run_page(name)
    app.multiselect(key=key).set_value(list(load_experiment().rankings)).run()
    assert not app.exception


def test_analysis_of_a_query_where_mle_retrieves_nothing():
    experiment = load_experiment()
    empty = next(q for q, r in experiment.rankings["lm_mle"].items() if not r)
    app = run_page("analysis")
    app.selectbox(key="analysis_query").set_value(empty)
    app.multiselect(key="analysis_models").set_value(["lm_mle"])
    app.run()
    assert not app.exception


def test_index_lookup_on_the_dashboard():
    experiment = load_experiment()
    app = run_page("dashboard")
    app.text_input(key="index_word").set_value("fatty").run()
    assert not app.exception
    stem = experiment.index.preprocessor("fatty")[0]
    assert len(app.dataframe[-1].value) == len(experiment.index.inverted_index[stem])
    app.text_input(key="index_word").set_value("the").run()
    assert any("removed by preprocessing" in i.value for i in app.info)


def test_missing_data_is_reported_not_crashed(monkeypatch):
    from src import evaluation_runner
    from src.data_loader import DataError

    def broken(*args, **kwargs):
        raise DataError("Missing file MED.ALL")

    load_experiment.clear()
    monkeypatch.setattr(evaluation_runner, "run_experiment", broken)
    app = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert not app.exception
    assert "Missing file MED.ALL" in app.error[0].value
    load_experiment.clear()
