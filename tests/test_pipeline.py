"""The integrated pipeline: models -> rankings -> metrics -> files."""
import numpy as np
import pandas as pd
import pytest

from src import evaluation_runner as runner
from src.visualization import MODEL_STYLE, save_report_figures


@pytest.fixture(scope="module")
def experiment():
    return runner.run_experiment(include_ltr=False)


def test_all_models_all_queries(experiment):
    assert len(experiment.rankings) == 11
    assert len(experiment.per_query) == 11 * 30
    values = experiment.summary.drop(columns="dcg").to_numpy()
    assert np.all((values >= 0) & (values <= 1))


def test_map_is_the_mean_of_average_precision(experiment):
    ap = experiment.per_query.query("model == 'bm25'")["average_precision"]
    assert experiment.summary.loc["bm25", "average_precision"] == pytest.approx(ap.mean())


def test_only_relevance_models_are_marked_as_using_judgments(experiment):
    used = {k for k, v in experiment.judgments.items() if v == runner.SAME_QUERY}
    assert used == {"bir_rel", "ext_bir_rel"}


def test_gain(experiment):
    table = runner.gain_table(experiment)
    assert table.loc["vsm", "gain_percent"] == 0
    first_ten = experiment.per_query.query("model == 'bm25' and query_id <= 10")["ndcg"]
    base = experiment.per_query.query("model == 'vsm' and query_id <= 10")["ndcg"]
    assert table.loc["bm25", "gain_percent"] == pytest.approx(
        (first_ten.mean() - base.mean()) / base.mean() * 100)
    assert runner.gain_per_query(experiment).index.tolist() == list(range(1, 11))


def test_curves(experiment):
    interpolated = runner.interpolated_curves(experiment)
    assert len(interpolated) == 11 * 11
    for _, curve in interpolated.groupby("model"):
        assert np.all(np.diff(curve["precision"]) <= 1e-12)
    by_rank = runner.rank_averaged_curves(experiment)
    last = by_rank.query("model == 'bm25'").iloc[-1]
    assert last["rank"] == 1033 and last["recall"] == pytest.approx(1.0)


def test_export_and_figures(experiment, tmp_path):
    runner.export(experiment, tmp_path)
    metrics = pd.read_csv(tmp_path / "metrics.csv", index_col=0)
    assert len(metrics) == 11 and "MAP" in metrics
    run = pd.read_csv(tmp_path / "rankings" / "bm25.csv")
    assert list(run.columns) == ["query_id", "rank", "doc_id", "score", "relevant"]
    assert len(run) == 30 * 1033 and run["relevant"].sum() == 696
    assert (tmp_path / "index" / "InvertedIndexWeighted.txt").is_file()
    figures = save_report_figures(experiment, tmp_path / "figures")
    assert all(p.stat().st_size > 10_000 for p in figures)


def test_every_model_has_a_unique_chart_style():
    styles = [(color, dash) for _, color, dash in MODEL_STYLE.values()]
    assert len(set(styles)) == len(styles) == 12


def test_committed_results_match_a_fresh_run(experiment):
    from src import config
    path = config.RESULTS_DIR / "metrics.csv"
    if not path.is_file():
        pytest.skip("run python run_experiments.py first")
    saved = pd.read_csv(path, index_col=0)
    fresh = experiment.table()
    np.testing.assert_allclose(saved.loc[fresh.index, "MAP"], fresh["MAP"], atol=1e-3)
