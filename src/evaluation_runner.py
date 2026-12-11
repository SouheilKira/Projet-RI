"""Run every model on every query, evaluate, and export the results."""
from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import config, evaluation
from .data_loader import Dataset, load_dataset
from .indexing import Index
from .ltr.features import extract_features
from .ltr.ranker import LTRResult, cross_validated_ranking
from .models import build_models
from .preprocessing import Preprocessor

LTR_KEY = "ltr"
LTR_NAME = "LTR - Random Forest (pointwise)"
NO_JUDGMENTS = "none"
SAME_QUERY = "same query"
OTHER_QUERIES = "other queries (CV)"
METRICS = list(evaluation.METRIC_LABELS)


@dataclass
class Experiment:
    dataset: Dataset
    index: Index
    models: dict                 # key -> RetrievalModel (the 11 models)
    names: dict                  # key -> label, includes "ltr"
    judgments: dict              # key -> which relevance judgments it used
    rankings: dict               # key -> {query id: [(doc id, score)]}
    ltr: LTRResult | None
    per_query: pd.DataFrame      # model, query_id, one column per metric
    summary: pd.DataFrame        # one row per model (index), macro-averages

    def table(self, frame: pd.DataFrame | None = None) -> pd.DataFrame:
        """Summary with readable model names and metric labels."""
        frame = self.summary if frame is None else frame
        return frame.rename(index=self.names, columns=evaluation.METRIC_LABELS)


# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------
def rank_all_queries(models: dict, dataset: Dataset) -> dict:
    """Judgments are passed only to the models declared as using them."""
    return {
        key: {
            query_id: model.rank(
                text, dataset.qrels[query_id] if model.uses_relevance else None)
            for query_id, text in dataset.queries.items()
        }
        for key, model in models.items()
    }


def run_ltr(models: dict, dataset: Dataset, **options) -> LTRResult:
    features = {q: extract_features(models, text)
                for q, text in dataset.queries.items()}
    return cross_validated_ranking(
        features, dataset.qrels, models["vsm"].index.doc_ids, **options)


def evaluate_rankings(rankings: dict, qrels: dict) -> pd.DataFrame:
    rows = []
    for key, by_query in rankings.items():
        for query_id, ranking in sorted(by_query.items()):
            ids = [doc for doc, _ in ranking]
            rows.append({"model": key, "query_id": query_id,
                         **evaluation.evaluate_query(ids, qrels[query_id])})
    return pd.DataFrame(rows)


def aggregate(per_query: pd.DataFrame) -> pd.DataFrame:
    """Macro-average of each metric over the queries (NaN left out).

    The mean of AP is MAP, of RR is MRR, of interpolated AP is interpolated MAP.
    """
    order = list(dict.fromkeys(per_query["model"]))
    return per_query.groupby("model")[METRICS].mean().loc[order]


def run_experiment(data_dir: Path = config.DATA_DIR, include_ltr: bool = True,
                   token_pattern: str = config.TOKEN_REGEX) -> Experiment:
    dataset = load_dataset(data_dir)
    index = Index(dataset.documents, Preprocessor(token_pattern))
    models = build_models(index)
    rankings = rank_all_queries(models, dataset)
    names = {key: model.name for key, model in models.items()}
    judgments = {key: SAME_QUERY if model.uses_relevance else NO_JUDGMENTS
                 for key, model in models.items()}
    ltr = None
    if include_ltr:
        ltr = run_ltr(models, dataset)
        rankings[LTR_KEY] = ltr.rankings
        names[LTR_KEY] = LTR_NAME
        judgments[LTR_KEY] = OTHER_QUERIES
    per_query = evaluate_rankings(rankings, dataset.qrels)
    return Experiment(dataset, index, models, names, judgments, rankings, ltr,
                      per_query, aggregate(per_query))


# --------------------------------------------------------------------------
# Derived tables
# --------------------------------------------------------------------------
def gain_per_query(experiment: Experiment) -> pd.DataFrame:
    """nDCG@20 of queries I1-I10 (rows) for every model (columns)."""
    wanted = experiment.per_query[
        experiment.per_query["query_id"].isin(config.GAIN_QUERY_IDS)]
    table = wanted.pivot(index="query_id", columns="model", values="ndcg")
    return table[list(experiment.rankings)]


def gain_table(experiment: Experiment,
               baseline: str = config.GAIN_BASELINE) -> pd.DataFrame:
    """Gain (%) = (nDCG - nDCG_baseline) / nDCG_baseline * 100, where each nDCG
    is the mean nDCG@20 over queries I1-I10."""
    means = gain_per_query(experiment).mean()
    return pd.DataFrame({
        "mean_ndcg": means,
        "gain_percent": [evaluation.gain_percent(v, means[baseline]) for v in means],
    })


def gain_matrix(experiment: Experiment) -> pd.DataFrame:
    """Gain of the row model over the column model (queries I1-I10)."""
    means = gain_per_query(experiment).mean()
    return pd.DataFrame(
        [[evaluation.gain_percent(a, b) for b in means] for a in means],
        index=means.index, columns=means.index)


def interpolated_curves(experiment: Experiment) -> pd.DataFrame:
    """11-point interpolated precision, averaged over the queries."""
    rows = []
    for key, by_query in experiment.rankings.items():
        curves = np.array([
            evaluation.interpolated_precision(
                [d for d, _ in ranking], experiment.dataset.qrels[q])
            for q, ranking in by_query.items()])
        for level, value in zip(config.RECALL_LEVELS, np.nanmean(curves, axis=0)):
            rows.append({"model": key, "recall": level, "precision": value})
    return pd.DataFrame(rows)


def rank_averaged_curves(experiment: Experiment) -> pd.DataFrame:
    """Non-interpolated curve: after each rank k, mean Recall@k and Precision@k
    over the queries.  Past the end of a short ranking nothing more is found."""
    n_docs = experiment.index.n_docs
    ranks = np.arange(1, n_docs + 1)
    frames = []
    for key, by_query in experiment.rankings.items():
        recalls, precisions = [], []
        for query_id, ranking in by_query.items():
            relevant = experiment.dataset.qrels[query_id]
            if not relevant:
                continue
            found = np.zeros(n_docs)
            found[:len(ranking)] = evaluation.hits([d for d, _ in ranking], relevant)
            cumulative = np.cumsum(found)
            recalls.append(cumulative / len(relevant))
            precisions.append(cumulative / ranks)
        frames.append(pd.DataFrame({
            "model": key, "rank": ranks,
            "recall": np.mean(recalls, axis=0),
            "precision": np.mean(precisions, axis=0)}))
    return pd.concat(frames, ignore_index=True)


def reference_model(experiment: Experiment) -> str:
    """Best model by MAP among those that use no relevance judgment at all."""
    eligible = [k for k, v in experiment.judgments.items() if v == NO_JUDGMENTS]
    return experiment.summary.loc[eligible, "average_precision"].idxmax()


def paired_test(experiment: Experiment, model: str, reference: str) -> dict:
    """Compare two models query by query on average precision."""
    ap = experiment.per_query.pivot(
        index="query_id", columns="model", values="average_precision").dropna()
    difference = ap[model] - ap[reference]
    identical = bool(np.allclose(difference, 0))
    return {
        "model": model, "reference": reference,
        "map_difference": float(difference.mean()),
        "queries_better": int((difference > 1e-12).sum()),
        "queries_worse": int((difference < -1e-12).sum()),
        "t_test_p": 1.0 if identical else float(
            stats.ttest_rel(ap[model], ap[reference]).pvalue),
        "wilcoxon_p": 1.0 if identical else float(
            stats.wilcoxon(ap[model], ap[reference]).pvalue),
    }


def significance(experiment: Experiment) -> pd.DataFrame:
    """Paired tests on per-query AP: every model against the reference model."""
    reference = reference_model(experiment)
    return pd.DataFrame([paired_test(experiment, key, reference)
                         for key in experiment.rankings if key != reference]
                        ).set_index("model")


def dcg_variants(experiment: Experiment) -> pd.DataFrame:
    """Mean DCG@20 / nDCG@20 under both usual discount formulas."""
    rows = []
    for key, by_query in experiment.rankings.items():
        row = {"model": key}
        for label, discount in (("log2(i+1)", "log2(i+1)"), ("classic", "classic")):
            ids = {q: [d for d, _ in r] for q, r in by_query.items()}
            qrels = experiment.dataset.qrels
            row[f"DCG@20 {label}"] = evaluation.mean_ignoring_nan(
                evaluation.dcg_at_k(ids[q], qrels[q], 20, discount) for q in ids)
            row[f"nDCG@20 {label}"] = evaluation.mean_ignoring_nan(
                evaluation.ndcg_at_k(ids[q], qrels[q], 20, discount) for q in ids)
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def tokenizer_sensitivity(experiment: Experiment) -> pd.DataFrame:
    """MAP and nDCG@20 of the 11 models with the two tokenizer regexes."""
    other = run_experiment(include_ltr=False,
                           token_pattern=config.TOKEN_REGEX_LAB_CODE)
    keys = list(experiment.models)
    columns = ["average_precision", "ndcg"]
    sheet, code = experiment.summary.loc[keys, columns], other.summary.loc[keys, columns]
    return pd.DataFrame({
        "MAP (lab sheet regex)": sheet["average_precision"],
        "MAP (lab1.py regex)": code["average_precision"],
        "nDCG@20 (lab sheet regex)": sheet["ndcg"],
        "nDCG@20 (lab1.py regex)": code["ndcg"],
    })


def dataset_statistics(experiment: Experiment) -> dict:
    per_query = [len(v) for v in experiment.dataset.qrels.values()]
    return {
        **experiment.index.stats(),
        "queries": len(experiment.dataset.queries),
        "judgments": experiment.dataset.judgment_count,
        "relevant_per_query_min": min(per_query),
        "relevant_per_query_mean": float(np.mean(per_query)),
        "relevant_per_query_max": max(per_query),
    }


def run_configuration(experiment: Experiment) -> dict:
    packages = {}
    for name in ("numpy", "scipy", "pandas", "scikit-learn", "nltk"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    parameters = {
        name: getattr(config, name) for name in (
            "TOKEN_REGEX", "LSI_K", "BM25_K1", "BM25_B", "JM_LAMBDA",
            "DIRICHLET_MU_FACTOR", "RETRIEVED_CUTOFF", "NDCG_CUTOFF",
            "DCG_DISCOUNT", "GAIN_BASELINE", "GAIN_QUERY_IDS", "TIE_BREAK_SEED",
            "LTR_FOLDS", "LTR_SEED", "LTR_FOREST_PARAMS")}
    parameters["DIRICHLET_MU"] = experiment.models["lm_dirichlet"].mu
    return {"python": platform.python_version(), "packages": packages,
            "parameters": parameters,
            "data_sha256": experiment.dataset.checksums}


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------
def _markdown_table(frame: pd.DataFrame, digits: int = 4) -> str:
    def cell(value):
        if not isinstance(value, float):
            return str(value)
        if 0 < abs(value) < 10 ** -digits:          # small p-values
            return f"{value:.1e}"
        return f"{value:.{digits}f}"

    header = [frame.index.name or "Model", *map(str, frame.columns)]
    lines = ["| " + " | ".join(header) + " |",
             "|" + "---|" * len(header)]
    for label, row in frame.iterrows():
        lines.append("| " + " | ".join([str(label), *map(cell, row)]) + " |")
    return "\n".join(lines)


def export(experiment: Experiment, out_dir: Path = config.RESULTS_DIR) -> None:
    out = Path(out_dir)
    (out / "rankings").mkdir(parents=True, exist_ok=True)
    names, labels = experiment.names, evaluation.METRIC_LABELS

    def save(frame, filename, float_format="%.6f", **options):
        frame.to_csv(out / filename, float_format=float_format,
                     lineterminator="\n", **options)

    summary = experiment.table()
    summary.insert(0, "Judgments used",
                   [experiment.judgments[k] for k in experiment.summary.index])
    summary.index.name = "Model"
    save(summary, "metrics.csv")

    per_query = experiment.per_query.rename(columns=evaluation.QUERY_METRIC_LABELS)
    per_query.insert(1, "model_name", per_query["model"].map(names))
    save(per_query, "per_query_metrics.csv", index=False)

    for key, by_query in experiment.rankings.items():
        rows = [(q, position, doc, score,
                 int(doc in experiment.dataset.qrels[q]))
                for q, ranking in sorted(by_query.items())
                for position, (doc, score) in enumerate(ranking, 1)]
        pd.DataFrame(rows, columns=["query_id", "rank", "doc_id", "score", "relevant"]
                     ).to_csv(out / "rankings" / f"{key}.csv", index=False,
                              float_format="%.10g", lineterminator="\n")

    gains = gain_table(experiment).rename(index=names, columns={
        "mean_ndcg": "Mean nDCG@20 (I1-I10)",
        "gain_percent": f"Gain over {names[config.GAIN_BASELINE]} (%)"})
    gains.index.name = "Model"
    save(gains, "gain.csv")
    matrix = gain_matrix(experiment).rename(index=names, columns=names)
    matrix.index.name = "Gain of row over column (%)"
    save(matrix, "gain_matrix.csv")
    save(gain_per_query(experiment).rename(columns=names), "gain_per_query.csv")

    interpolated = interpolated_curves(experiment)
    save(interpolated.assign(model=interpolated["model"].map(names)),
         "pr_interpolated.csv", index=False)
    by_rank = rank_averaged_curves(experiment)
    save(by_rank.assign(model=by_rank["model"].map(names)),
         "pr_by_rank.csv", index=False)

    tests = significance(experiment)
    tests["reference"] = tests["reference"].map(names)
    tests = tests.rename(index=names)
    tests.index.name = "Model"
    save(tests, "significance.csv", float_format="%.6g")
    variants = dcg_variants(experiment).rename(index=names)
    variants.index.name = "Model"
    save(variants, "dcg_variants.csv")

    if experiment.ltr is not None:
        importances = pd.DataFrame({
            "feature": experiment.ltr.feature_names,
            "importance_mean": experiment.ltr.importances.mean(axis=0),
            "importance_std": experiment.ltr.importances.std(axis=0),
        }).sort_values("importance_mean", ascending=False)
        save(importances, "ltr_feature_importance.csv", index=False)
        save(pd.DataFrame(
            [(i, q) for i, fold in enumerate(experiment.ltr.folds, 1) for q in fold],
            columns=["fold", "held_out_query_id"]), "ltr_folds.csv", index=False)

    experiment.index.write_descriptor_files(out / "index")
    (out / "dataset_stats.json").write_text(
        json.dumps(dataset_statistics(experiment), indent=2), encoding="utf-8")
    (out / "run_config.json").write_text(
        json.dumps(run_configuration(experiment), indent=2), encoding="utf-8")

    report_tables = [
        "# Result tables (generated by run_experiments.py - do not edit)",
        "## Effectiveness, averaged over the 30 queries",
        _markdown_table(summary),
        "## Gain (%) on queries I1-I10, nDCG@20",
        _markdown_table(gains),
        "## Paired tests on per-query AP",
        _markdown_table(tests),
    ]
    (out / "tables.md").write_text("\n\n".join(report_tables) + "\n",
                                   encoding="utf-8")
