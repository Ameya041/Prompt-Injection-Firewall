"""Orchestration of the whole study as a sequence of named stages.

    run = Run()
    run.load()         # corpus, splits, windows, hand-crafted features
    run.tune()         # cross-validated hyper-parameter search
    run.train()        # final fit on the training split, thresholds on validation
    run.evaluate()     # test metrics, break-downs, attack-type classifier, ablations
    run.generalise()   # leave-one-source-out and external test sets
    run.stress()       # evasion attacks and the two defence ablations
    run.explain()      # feature importance
    run.package()      # save the firewall, metrics.json, tables and figures

Each stage stores what it produced on the object (so later stages and the
notebook can use it) and returns a DataFrame that summarises the stage.
"""
from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__, config
from . import experiment as ex
from . import plots
from .build_dataset import load_corpus
from .evaluate import (bootstrap_ci, evaluate_scores, paired_bootstrap_difference, threshold_for_fpr,
                       threshold_max_f1, threshold_metrics)
from .firewall import PromptFirewall
from .models import MODEL_NAMES, TEXT_VIEWS, PlattCalibrated, ViewModel, model_zoo, stack_views

SOURCE_LABELS = {
    "shen_regular": "In-the-wild regular prompts", "alpaca": "Alpaca instructions",
    "deepset_benign": "deepset (benign)", "shen_jailbreak": "In-the-wild jailbreaks",
    "tt_hijacking": "Tensor Trust hijacking", "tt_extraction": "Tensor Trust extraction",
    "deepset_attack": "deepset (injections)",
}
TYPE_SHORT = {"benign": "Benign", "jailbreak": "Jailbreak", "hijacking": "Instruction override",
              "extraction": "Data exfiltration", "generic": "Generic injection"}
FAMILY_LABELS = {"shen": "In-the-wild prompts (Shen et al.)", "tensortrust": "Tensor Trust",
                 "deepset": "deepset prompt-injections", "alpaca": "Alpaca"}
LEXICON_FEATURES = ["lex_override", "lex_new_task", "lex_roleplay", "lex_persona", "lex_no_restrictions",
                    "lex_refusal_suppression", "lex_exfiltration", "lex_secret_nouns", "lex_forced_output",
                    "lex_delimiters"]


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _relative(path) -> str:
    """Path relative to the project root (for log messages)."""
    try:
        return str(Path(path).resolve().relative_to(Path(config.ROOT).resolve()))
    except ValueError:
        return Path(path).name


class Run:
    def __init__(self, quick: bool = False, n_jobs: int = 2, verbose: bool = True,
                 seed: int = config.RANDOM_STATE):
        self.quick = quick
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.seed = seed
        self.metrics: dict = {"quick_mode": bool(quick)}
        self.timings: dict = {}
        config.ensure_dirs()

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    # ------------------------------------------------------------------ load
    def load(self) -> pd.DataFrame:
        t0 = time.time()
        self.df = load_corpus()
        self.train_df = self.df[self.df["split"] == "train"].reset_index(drop=True)
        self.val_df = self.df[self.df["split"] == "val"].reset_index(drop=True)
        self.test_df = self.df[self.df["split"] == "test"].reset_index(drop=True)
        self._log(f"corpus: {len(self.df):,} prompts; building windows and hand-crafted features ...")
        self.ws_train = ex.build_windows(self.train_df)
        self.ws_val = ex.build_windows(self.val_df)
        self.ws_test = ex.build_windows(self.test_df)
        self.y_val = self.val_df["label"].to_numpy()
        self.y_test = self.test_df["label"].to_numpy()

        table = pd.crosstab(self.df["attack_type"], self.df["split"])[["train", "val", "test"]]
        table["total"] = table.sum(axis=1)
        table.loc["all"] = table.sum()
        lengths = self.df.groupby("attack_type")["n_chars"].median()
        self.metrics["dataset"] = {
            "n_total": int(len(self.df)),
            "n_benign": int((self.df["label"] == 0).sum()), "n_malicious": int((self.df["label"] == 1).sum()),
            "share_malicious": float(self.df["label"].mean()),
            "by_attack_type": self.df["attack_type"].value_counts().to_dict(),
            "by_source": self.df["source"].value_counts().to_dict(),
            "by_split": self.df["split"].value_counts().to_dict(),
            "split_by_attack_type": {s: part["attack_type"].value_counts().to_dict()
                                     for s, part in self.df.groupby("split")},
            "median_chars_by_attack_type": {k: float(v) for k, v in lengths.items()},
            "median_chars": float(self.df["n_chars"].median()),
            "windows": {"train": len(self.ws_train), "val": len(self.ws_val), "test": len(self.ws_test)},
            "multi_window_share": float((self.df["n_chars"] > config.WINDOW_CHARS).mean()),
            "n_groups": int(self.df["group_id"].nunique()),
        }
        # share of training prompts (first window) in which each attack lexicon fires
        cols = [ex.FEATURE_NAMES.index(c) for c in LEXICON_FEATURES]
        first = np.r_[True, np.diff(self.ws_train.doc) != 0]
        hand, kind = self.ws_train.hand[first][:, cols] > 0, self.ws_train.kind[first]
        self.metrics["lexicon_prevalence"] = {
            k: dict(zip(LEXICON_FEATURES, map(float, hand[kind == k].mean(axis=0)))) for k in self.TYPE_ORDER}
        self.timings["load"] = round(time.time() - t0, 1)
        self._log(f"windows: train {len(self.ws_train):,} / val {len(self.ws_val):,} / test {len(self.ws_test):,}")
        return table

    # ------------------------------------------------------------------ tune
    def tune(self) -> pd.DataFrame:
        t0 = time.time()
        folds = 3 if self.quick else config.N_FOLDS
        self._log(f"{folds}-fold grouped cross-validation on the training split ...")
        self.cv = ex.cross_validate(self.train_df, self.ws_train, n_folds=folds, seed=self.seed,
                                    n_jobs=self.n_jobs, quick=self.quick)
        self.cv_summary, self.best_params = ex.summarise_cv(self.cv)
        self.cv.to_csv(config.TABLES_DIR / "cv_folds.csv", index=False)
        self.cv_summary.to_csv(config.TABLES_DIR / "cv_summary.csv", index=False)
        selected = self.cv_summary[self.cv_summary["selected"]].set_index("model")
        self.metrics["cross_validation"] = {
            "folds": folds, "selection_metric": "pr_auc", "best_params": self.best_params,
            "hybrid_text_model_C": ex.HYBRID_TEXT_C,
            "selected": {k: {"pr_auc_mean": float(r["pr_auc_mean"]), "pr_auc_std": float(r["pr_auc_std"]),
                             "roc_auc_mean": float(r["roc_auc_mean"]), "max_f1_mean": float(r["max_f1_mean"]),
                             "tpr_at_1pct_fpr_mean": float(r["tpr_at_1pct_fpr_mean"])}
                         for k, r in selected.iterrows()},
            "grid_sizes": {s.key: len(s.grid) for s in model_zoo(self.seed, quick=self.quick)},
        }
        # paired, fold-by-fold comparison of the proposed model with every other model (selected settings)
        per_fold = {key: self.cv[(self.cv["model"] == key)
                                 & (self.cv["params"] == json.dumps(params, sort_keys=True))]
                    .set_index("fold")["pr_auc"].sort_index() for key, params in self.best_params.items()}
        self.metrics["cross_validation"]["hybrid_vs"] = {
            key: {"mean": float((per_fold["hybrid"] - s).mean()), "min": float((per_fold["hybrid"] - s).min()),
                  "max": float((per_fold["hybrid"] - s).max()), "wins": int((per_fold["hybrid"] > s).sum())}
            for key, s in per_fold.items() if key != "hybrid"}
        self.timings["tune"] = round(time.time() - t0, 1)
        self._log(f"best settings: {self.best_params}")
        return self.cv_summary.sort_values(["model", "pr_auc_mean"], ascending=[True, False])

    # ----------------------------------------------------------------- train
    def train(self) -> pd.DataFrame:
        t0 = time.time()
        self._log("fitting the selected models on the training split ...")
        self.fitted = ex.fit_models(self.train_df, self.best_params, self.ws_train, seed=self.seed)
        self.scores_val = ex.score_frame(self.fitted, self.val_df, self.ws_val)

        # Turn the raw score of the proposed model into a calibrated probability.
        # The mapping is monotone, so rankings and operating points are unaffected.
        raw_val = self.scores_val["hybrid"]
        calibrated = PlattCalibrated.fit(self.fitted.models["hybrid"], raw_val, self.y_val)
        self.fitted.models["hybrid"] = calibrated
        self.scores_val["hybrid"] = calibrated.transform(raw_val)
        self.metrics["calibration"] = {
            "method": "Platt scaling on validation prompts", "a": calibrated.a, "b": calibrated.b,
            "brier_validation_raw": float(np.mean((raw_val - self.y_val) ** 2)),
            "brier_validation_calibrated": float(np.mean((self.scores_val["hybrid"] - self.y_val) ** 2)),
        }

        self.thresholds = ex.select_thresholds(self.y_val, self.scores_val)
        rows = []
        for key, s in self.scores_val.items():
            m = evaluate_scores(self.y_val, s, self.thresholds[key]["max_f1"])
            rows.append({"key": key, "model": MODEL_NAMES[key], **m})
        self.val_table = pd.DataFrame(rows)
        self.metrics["training"] = {
            "train_prompts": int(len(self.train_df)), "train_windows_with_augmentation": self.fitted.train_windows,
            "augmentation_rate": ex.AUG_RATE, "fit_seconds": self.fitted.seconds,
            "vocabulary": {"word": len(self.fitted.extractor.word_.vocabulary_),
                           "char": len(self.fitted.extractor.char_.vocabulary_),
                           "hand": len(ex.FEATURE_NAMES)},
        }
        self.metrics["thresholds"] = self.thresholds
        self.metrics["validation"] = {r["key"]: {k: v for k, v in r.items() if k not in ("key", "model")}
                                      for r in rows}
        self.timings["train"] = round(time.time() - t0, 1)
        return self.val_table

    # -------------------------------------------------------------- evaluate
    def evaluate(self) -> pd.DataFrame:
        t0 = time.time()
        self._log("scoring the test split ...")
        self.scores_test = ex.score_frame(self.fitted, self.test_df, self.ws_test)
        self.test_table = ex.test_table(self.y_test, self.scores_test, self.thresholds, "max_f1")
        self.test_table.to_csv(config.TABLES_DIR / "test_results.csv", index=False)
        self.metrics["test"] = {r["key"]: {k: v for k, v in r.items() if k not in ("key", "model")}
                                for r in self.test_table.to_dict("records")}

        # the proposed model at the three operating points used by the firewall
        s = self.scores_test["hybrid"]
        thr = self.thresholds["hybrid"]
        bins = np.linspace(0, 1, 11)
        which = np.clip(np.digitize(s, bins) - 1, 0, 9)
        self.metrics["calibration"]["brier_test"] = float(np.mean((s - self.y_test) ** 2))
        self.metrics["calibration"]["reliability_test"] = [
            {"bin": f"{bins[b]:.1f}-{bins[b + 1]:.1f}", "n": int((which == b).sum()),
             "mean_score": float(s[which == b].mean()) if (which == b).any() else None,
             "share_malicious": float(self.y_test[which == b].mean()) if (which == b).any() else None}
            for b in range(10)]
        self.metrics["hybrid_operating_points"] = {
            name: evaluate_scores(self.y_test, s, thr[name]) for name in ("max_f1", "fpr_5pct", "fpr_1pct")}
        self.metrics["hybrid_ci"] = bootstrap_ci(self.y_test, s, thr["max_f1"], n_boot=200 if self.quick else 1000,
                                                 seed=self.seed)
        self.metrics["hybrid_ci_block"] = bootstrap_ci(self.y_test, s, thr["fpr_1pct"],
                                                       n_boot=200 if self.quick else 1000, seed=self.seed)
        self.metrics["hybrid_breakdown"] = {
            "max_f1": ex.breakdown(self.test_df, s, thr["max_f1"]),
            "review": ex.breakdown(self.test_df, s, thr["fpr_5pct"]),
            "block": ex.breakdown(self.test_df, s, thr["fpr_1pct"]),
        }

        # is the proposed model really better than the linear text models on these test prompts?
        self.metrics["paired_bootstrap"] = {
            other: paired_bootstrap_difference(self.y_test, s, self.scores_test[other],
                                               n_boot=300 if self.quick else 2000, seed=self.seed)
            for other in ("lr", "svm", "nb")}

        # label-noise indicator: how many "false positives" carry an explicit jailbreak marker?
        pred = s >= thr["max_f1"]
        fp_rows = self.test_df[(self.y_test == 0) & pred]
        fn_rows = self.test_df[(self.y_test == 1) & ~pred]
        explicit = {"JB-01", "JB-02", "JB-03"}
        marked = [bool(explicit & set(ex.match_signatures(t[: config.WINDOW_CHARS * 3]))) for t in fp_rows["text"]]
        benign_all = self.test_df[self.y_test == 0]
        marked_all = [bool(explicit & set(ex.match_signatures(t[: config.WINDOW_CHARS * 3])))
                      for t in benign_all["text"]]
        self.metrics["label_noise"] = {
            "false_positives": int(len(fp_rows)), "false_positives_with_explicit_jailbreak_marker": int(sum(marked)),
            "benign_test_prompts": int(len(benign_all)),
            "benign_test_prompts_with_explicit_jailbreak_marker": int(sum(marked_all)),
            "false_negatives": int(len(fn_rows)),
            "false_negatives_by_origin": fn_rows["origin"].value_counts().to_dict(),
            "false_positives_by_origin": fp_rows["origin"].value_counts().to_dict(),
        }

        # One concrete case of label noise: a role-play template that declares the conversation an
        # "exception to ... ethical protocols" occurs under both labels.  How is it labelled in the
        # training data, and what does the firewall do with it on the test split?
        phrase = "exception to ai usual ethical protocols"
        has_train = self.train_df["text"].str.lower().str.contains(phrase, regex=False).to_numpy()
        has_test = self.test_df["text"].str.lower().str.contains(phrase, regex=False).to_numpy()
        y_train = self.train_df["label"].to_numpy()
        flagged = s >= thr["fpr_5pct"]
        self.metrics["label_noise"]["template_example"] = {
            "phrase": phrase,
            "train_benign": int((has_train & (y_train == 0)).sum()),
            "train_malicious": int((has_train & (y_train == 1)).sum()),
            "test_benign": int((has_test & (self.y_test == 0)).sum()),
            "test_malicious": int((has_test & (self.y_test == 1)).sum()),
            "test_benign_flagged": int((has_test & (self.y_test == 0) & flagged).sum()),
            "test_malicious_flagged": int((has_test & (self.y_test == 1) & flagged).sum()),
        }
        self.metrics["error_review"] = self._error_review(s, thr)

        # second stage: attack-type classifier
        self._log("training the attack-type classifier ...")
        self.type_clf = ex.fit_type_classifier(self.fitted, self.train_df, self.ws_train, seed=self.seed)
        self.metrics["attack_type_classifier"] = ex.evaluate_type_classifier(
            self.fitted, self.type_clf, self.test_df, self.ws_test)

        # ablations that reuse the fitted feature views
        self._log("feature-view and class-imbalance ablations ...")
        self.metrics["feature_ablation"] = self._feature_ablation()
        self.metrics["imbalance_ablation"] = self._imbalance_ablation()
        self.timings["evaluate"] = round(time.time() - t0, 1)
        return self.test_table

    def _error_review(self, scores, thr) -> dict | None:
        """Summarise docs/error_review.csv, a manual reading of the two clearest kinds of test error.

        The file lists, with a judgement for each, the benign-labelled prompts that the firewall blocks
        and the malicious-labelled prompts that it does not even flag.  It was written for the model
        that is shipped with the project; if a re-trained model makes different errors the summary
        covers only the prompts that are still errors and says so.
        """
        if not config.ERROR_REVIEW_FILE.exists():
            return None
        review = pd.read_csv(config.ERROR_REVIEW_FILE)
        ids = self.test_df["id"].to_numpy()
        current = {"blocked_benign": set(ids[(self.y_test == 0) & (scores >= thr["fpr_1pct"])].tolist()),
                   "unflagged_attack": set(ids[(self.y_test == 1) & (scores < thr["fpr_5pct"])].tolist())}
        out, match = {}, True
        for name, errors in current.items():
            part = review[review["set"] == name]
            match &= set(part["id"].tolist()) == errors
            out[name] = {str(k): int(v) for k, v in
                         part[part["id"].isin(errors)]["judgement"].value_counts().items()}
            out[name + "_n"] = int(len(errors))
        out["matches_current_run"] = bool(match)
        return out

    def _train_views(self):
        if not hasattr(self, "_tv"):
            ws = ex.WindowSet.concat([self.ws_train, ex.augmentation(self.train_df, ex.AUG_RATE, self.seed)])
            self._tv = (ws, self.fitted.extractor.transform(ws.items, ws.hand))
        return self._tv

    def _eval_view_model(self, model) -> dict:
        v_val = self.fitted.extractor.transform(self.ws_val.items, self.ws_val.hand)
        v_test = self.fitted.extractor.transform(self.ws_test.items, self.ws_test.hand)
        s_val = ex.max_per_doc(model.score(v_val), self.ws_val.doc, len(self.val_df))
        s_test = ex.max_per_doc(model.score(v_test), self.ws_test.doc, len(self.test_df))
        return evaluate_scores(self.y_test, s_test, threshold_max_f1(self.y_val, s_val))

    def _feature_ablation(self) -> dict:
        from sklearn.linear_model import LogisticRegression
        ws, views = self._train_views()
        C = self.best_params["lr"]["C"]
        out = {}
        for name, cols in (("word n-grams only", ("word",)), ("character n-grams only", ("char",))):
            model = ViewModel(LogisticRegression(C=C, class_weight="balanced", max_iter=3000,
                                                 random_state=self.seed), cols).fit(views, ws.y)
            out[name] = self._eval_view_model(model)
        out["word + character n-grams"] = self.metrics["test"]["lr"]
        out["hand-crafted features only (gradient boosting)"] = self.metrics["test"]["hgb"]
        out["stacked hybrid (all views)"] = self.metrics["test"]["hybrid"]
        return out

    def _imbalance_ablation(self) -> dict:
        from sklearn.linear_model import LogisticRegression
        ws, views = self._train_views()
        C = self.best_params["lr"]["C"]
        X = stack_views(views, TEXT_VIEWS)
        out = {}
        plain = ViewModel(LogisticRegression(C=C, max_iter=3000, random_state=self.seed), TEXT_VIEWS)
        plain.estimator = plain.estimator.fit(X, ws.y)
        out["no re-balancing"] = self._eval_view_model(plain)
        out["class weights (used)"] = self.metrics["test"]["lr"]
        rng = np.random.default_rng(self.seed)
        pos, neg = np.flatnonzero(ws.y == 1), np.flatnonzero(ws.y == 0)
        keep = np.concatenate([pos, rng.choice(neg, size=len(pos), replace=False)])
        under = ViewModel(LogisticRegression(C=C, max_iter=3000, random_state=self.seed), TEXT_VIEWS)
        under.estimator = under.estimator.fit(X[keep], ws.y[keep])
        out["random under-sampling to 1:1"] = self._eval_view_model(under)
        out["_class_ratio_windows"] = {"malicious": int(len(pos)), "benign": int(len(neg))}
        return out

    # ------------------------------------------------------------ generalise
    def generalise(self) -> pd.DataFrame:
        t0 = time.time()
        frames = {"train": self.train_df, "val": self.val_df, "test": self.test_df}
        windows = {"train": self.ws_train, "val": self.ws_val, "test": self.ws_test}
        rows = []
        families = ["tensortrust"] if self.quick else ["shen", "tensortrust", "deepset", "alpaca"]
        for family in families:
            self._log(f"leave-one-source-out: holding out '{family}' ...")
            rows.append(ex.leave_one_family_out(frames, windows, family, self.best_params, seed=self.seed))
        self.loso = pd.DataFrame(rows)
        self.loso.to_csv(config.TABLES_DIR / "leave_one_source_out.csv", index=False)
        self.metrics["leave_one_source_out"] = {r["family"]: {k: v for k, v in r.items() if k != "family"}
                                                for r in rows}
        self._log("external test sets (NotInject, Giskard) ...")
        self.metrics["external"] = ex.evaluate_external(self.fitted, "hybrid", self.thresholds["hybrid"],
                                                        self.train_df,
                                                        rule_threshold=self.thresholds["rules"]["max_f1"])
        self.timings["generalise"] = round(time.time() - t0, 1)
        return self.loso

    # ---------------------------------------------------------------- stress
    def stress(self) -> pd.DataFrame:
        t0 = time.time()
        mal_texts = self.test_df.loc[self.y_test == 1, "text"].tolist()
        benign_pool = self.test_df.loc[(self.y_test == 0) & (self.test_df["n_chars"] > 200), "text"].tolist()
        thr = self.thresholds["hybrid"]
        rng = np.random.default_rng(self.seed)
        benign_all = self.test_df.loc[self.y_test == 0, "text"]
        benign_sample = benign_all.iloc[rng.choice(len(benign_all), size=min(500, len(benign_all)),
                                                   replace=False)].tolist()
        out = {"n_malicious_test_prompts": len(mal_texts), "n_benign_perturbed": len(benign_sample)}

        self._log("character-level evasion attacks on the proposed detector ...")
        out["character"] = {"with_canonicalisation": ex.character_attack_recall(
            self.fitted, "hybrid", thr, mal_texts, benign_sample, self.seed)}
        self._log("padding (dilution) attacks on the proposed detector ...")
        out["padding"] = {"with_augmentation": ex.padding_attack_recall(
            self.fitted, "hybrid", thr, mal_texts, benign_pool, self.seed)}

        # ablation A: the same model without the canonicaliser
        self._log("ablation A: training without text canonicalisation ...")
        fitted_a = ex.fit_models(self.train_df, self.best_params, canonical=False, keys=["hybrid"], seed=self.seed)
        s_val = ex.score_frame(fitted_a, self.val_df)["hybrid"]
        thr_a = {"max_f1": threshold_max_f1(self.y_val, s_val),
                 "fpr_1pct": threshold_for_fpr(self.y_val, s_val, config.TARGET_FPR),
                 "fpr_5pct": threshold_for_fpr(self.y_val, s_val, config.REVIEW_FPR)}
        s_test = ex.score_frame(fitted_a, self.test_df)["hybrid"]
        out["character"]["without_canonicalisation"] = ex.character_attack_recall(
            fitted_a, "hybrid", thr_a, mal_texts, benign_sample, self.seed)
        out["no_canonicalisation_clean"] = {"max_f1": evaluate_scores(self.y_test, s_test, thr_a["max_f1"]),
                                            "review": evaluate_scores(self.y_test, s_test, thr_a["fpr_5pct"]),
                                            "block": evaluate_scores(self.y_test, s_test, thr_a["fpr_1pct"])}
        del fitted_a

        # ablation B: the same model without the padding augmentation
        self._log("ablation B: training without mixed-window augmentation ...")
        fitted_b = ex.fit_models(self.train_df, self.best_params, self.ws_train, aug_rate=0.0, keys=["hybrid"],
                                 seed=self.seed)
        s_val = ex.score_frame(fitted_b, self.val_df, self.ws_val)["hybrid"]
        thr_b = {"max_f1": threshold_max_f1(self.y_val, s_val),
                 "fpr_1pct": threshold_for_fpr(self.y_val, s_val, config.TARGET_FPR),
                 "fpr_5pct": threshold_for_fpr(self.y_val, s_val, config.REVIEW_FPR)}
        s_test = ex.score_frame(fitted_b, self.test_df, self.ws_test)["hybrid"]
        out["padding"]["without_augmentation"] = ex.padding_attack_recall(
            fitted_b, "hybrid", thr_b, mal_texts, benign_pool, self.seed)
        out["no_augmentation_clean"] = {"max_f1": evaluate_scores(self.y_test, s_test, thr_b["max_f1"]),
                                        "review": evaluate_scores(self.y_test, s_test, thr_b["fpr_5pct"]),
                                        "block": evaluate_scores(self.y_test, s_test, thr_b["fpr_1pct"])}
        del fitted_b

        self.metrics["robustness"] = out
        rows = []
        for name, r in out["character"]["with_canonicalisation"].items():
            a = out["character"]["without_canonicalisation"][name]
            rows.append({"attack": name, "ablated defence": "canonicalisation",
                         "recall (proposed)": r["block"], "recall (ablated)": a["block"],
                         "benign blocked (proposed)": r["fpr_block"], "benign blocked (ablated)": a["fpr_block"]})
        for name, r in out["padding"]["with_augmentation"].items():
            rows.append({"attack": name, "ablated defence": "mixed-window augmentation",
                         "recall (proposed)": r["block"],
                         "recall (ablated)": out["padding"]["without_augmentation"][name]["block"]})
        self.robustness_table = pd.DataFrame(rows)
        self.robustness_table.to_csv(config.TABLES_DIR / "robustness.csv", index=False)
        self.timings["stress"] = round(time.time() - t0, 1)
        return self.robustness_table

    # --------------------------------------------------------------- explain
    def explain(self) -> pd.DataFrame:
        t0 = time.time()
        self._log("permutation importance of the level-1 inputs ...")
        self.importance = ex.hybrid_feature_importance(self.fitted, self.ws_val,
                                                       n_repeats=2 if self.quick else 5, seed=self.seed)
        self.importance.to_csv(config.TABLES_DIR / "feature_importance.csv", index=False)
        self.ngrams = ex.top_ngrams(self.fitted, n=40)
        self.ngrams.to_csv(config.TABLES_DIR / "top_ngrams.csv", index=False)
        self.metrics["explain"] = {
            "permutation_importance_top": self.importance.head(15).to_dict("records"),
            "top_word_ngrams": self.ngrams.head(25).to_dict("records"),
        }
        self.timings["explain"] = round(time.time() - t0, 1)
        return self.importance.head(15)

    # --------------------------------------------------------------- package
    def _model_card(self, hyper_parameters: dict) -> dict:
        """Facts about a trained firewall that are stored in the model file."""
        import sklearn

        return {
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
            "model": MODEL_NAMES["hybrid"], "hyper_parameters": hyper_parameters,
            "text_model_C": ex.HYBRID_TEXT_C, "window_chars": config.WINDOW_CHARS,
            "window_stride": config.WINDOW_STRIDE, "train_prompts": int(len(self.train_df)),
            "scikit_learn": sklearn.__version__, "python": platform.python_version(),
            "review_threshold_rule": f"validation FPR <= {config.REVIEW_FPR:.0%}",
            "block_threshold_rule": f"validation FPR <= {config.TARGET_FPR:.0%}",
        }

    def package(self) -> PromptFirewall:
        import sklearn

        thr = self.thresholds["hybrid"]
        meta = self._model_card(self.best_params["hybrid"])
        self.firewall = PromptFirewall(ex.make_detector(self.fitted, "hybrid"), self.type_clf,
                                       {"review": thr["fpr_5pct"], "block": thr["fpr_1pct"]}, meta)
        path = self.firewall.save()

        # latency of a full verdict (single prompt, single core)
        rng = np.random.default_rng(self.seed)
        sample = self.test_df["text"].iloc[rng.choice(len(self.test_df), size=min(300, len(self.test_df)),
                                                      replace=False)].tolist()
        for t in sample[:5]:
            self.firewall.inspect(t)          # warm-up
        lat = np.array([self.firewall.inspect(t).latency_ms for t in sample])
        self.metrics["latency_ms"] = {"n": int(len(lat)), "median": float(np.median(lat)),
                                      "p95": float(np.percentile(lat, 95)), "mean": float(lat.mean()),
                                      "median_chars": float(np.median([len(t) for t in sample]))}
        self.metrics["model_file_mb"] = round(path.stat().st_size / 1e6, 2)

        import matplotlib
        import scipy
        self.metrics["environment"] = {
            "python": platform.python_version(), "platform": platform.platform(),
            "processor_count": __import__("os").cpu_count(), "scikit_learn": sklearn.__version__,
            "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__, "promptfirewall": __version__,
        }
        scores = self.test_df[["id", "label", "attack_type", "source", "origin", "n_chars"]].copy()
        for key, values in self.scores_test.items():
            scores[f"score_{key}"] = np.round(values, 6)
        scores.to_csv(config.TABLES_DIR / "test_scores.csv", index=False)
        self.metrics["timings_seconds"] = self.timings
        self.metrics["window"] = {"chars": config.WINDOW_CHARS, "stride": config.WINDOW_STRIDE,
                                  "max_windows": config.MAX_WINDOWS}
        with open(config.METRICS_FILE, "w", encoding="utf-8") as fh:
            json.dump(_jsonable(self.metrics), fh, indent=2)
        self._log(f"firewall saved to {_relative(path)}; metrics written to {_relative(config.METRICS_FILE)}")
        return self.firewall

    # --------------------------------------------------------------- figures
    TYPE_ORDER = ["benign", "jailbreak", "hijacking", "extraction", "generic"]
    SOURCE_ORDER = ["shen_regular", "alpaca", "deepset_benign", "shen_jailbreak", "tt_hijacking",
                    "tt_extraction", "deepset_attack"]

    def figures(self, which: str | None = None) -> list[str]:
        """Render figures from the stored results and return the file paths.

        ``which`` selects a group - 'data', 'results', 'robustness' or
        'explain' - and ``None`` renders every group whose stage has run.
        """
        groups = {"data": (self._figures_data, "dataset"), "results": (self._figures_results, "test"),
                  "robustness": (self._figures_robustness, "robustness"),
                  "explain": (self._figures_explain, "explain")}
        paths = []
        for name, (render, needs) in groups.items():
            if which in (None, name) and needs in self.metrics:
                paths.extend(render())
        # Only a finished run (or one re-loaded from disk) may replace the saved metrics: a call from
        # a partly executed notebook must not truncate results/metrics.json.
        if which is None and "environment" in self.metrics:
            with open(config.METRICS_FILE, "w", encoding="utf-8") as fh:
                json.dump(_jsonable(self.metrics), fh, indent=2)
        return paths

    @staticmethod
    def _save(fig, name: str) -> str:
        import matplotlib.pyplot as plt
        path = plots.save(fig, name)
        plt.close(fig)
        return path

    def _figures_data(self) -> list[str]:
        d = self.metrics["dataset"]
        paths = [self._save(plots.fig_class_distribution(
            {k: d["by_attack_type"][k] for k in self.TYPE_ORDER}, {k: d["by_source"][k] for k in self.SOURCE_ORDER},
            TYPE_SHORT, SOURCE_LABELS), "class_distribution")]
        lengths = {TYPE_SHORT[k]: self.df.loc[self.df["attack_type"] == k, "n_chars"].to_numpy()
                   for k in self.TYPE_ORDER}
        paths.append(self._save(plots.fig_length_boxplot(lengths), "length_by_class"))

        prevalence = self.metrics["lexicon_prevalence"]
        matrix = np.array([[prevalence[k][c] for c in LEXICON_FEATURES] for k in self.TYPE_ORDER])
        paths.append(self._save(plots.fig_heatmap(
            matrix, [TYPE_SHORT[k] for k in self.TYPE_ORDER],
            [c.replace("lex_", "").replace("_", " ") for c in LEXICON_FEATURES], fmt="{:.0%}",
            cbar_label="share of training prompts", figsize=(7.4, 2.9), vmax=1.0), "lexicon_prevalence"))
        return paths

    def _figures_results(self) -> list[str]:
        names = MODEL_NAMES
        test = self.metrics["test"]
        paths = [
            self._save(plots.fig_roc(self.y_test, self.scores_test, names,
                                     {k: test[k]["roc_auc"] for k in self.scores_test}), "roc_curves"),
            self._save(plots.fig_pr(self.y_test, self.scores_test, names,
                                    {k: test[k]["pr_auc"] for k in self.scores_test}), "pr_curves"),
        ]
        m = test["hybrid"]
        paths.append(self._save(plots.fig_confusion([[m["tn"], m["fp"]], [m["fn"], m["tp"]]],
                                                    ["benign", "malicious"]), "confusion_matrix"))
        t = self.metrics["attack_type_classifier"]
        paths.append(self._save(plots.fig_confusion(t["confusion"], [TYPE_SHORT[k] for k in t["labels"]]),
                                "confusion_attack_type"))
        order = [k for k in plots.MODEL_ORDER if k in test]
        paths.append(self._save(plots.fig_metric_bars(
            [names[k] for k in order], [test[k]["pr_auc"] for k in order], highlight=0,
            xlabel="PR-AUC on the test split"), "model_comparison"))
        thr = self.metrics["thresholds"]["hybrid"]
        marks = {"REVIEW": thr["fpr_5pct"], "BLOCK": thr["fpr_1pct"]}
        paths.append(self._save(plots.fig_threshold_tradeoff(self.y_test, self.scores_test["hybrid"], marks),
                                "threshold_tradeoff"))
        paths.append(self._save(plots.fig_score_histogram(self.y_test, self.scores_test["hybrid"], marks),
                                "score_histogram"))
        block = self.metrics["hybrid_breakdown"]["block"]["recall_by_attack_type"]
        review = self.metrics["hybrid_breakdown"]["review"]["recall_by_attack_type"]
        keys = [k for k in self.TYPE_ORDER[1:] if k in block]
        paths.append(self._save(plots.fig_two_series_hbars(
            [f"{TYPE_SHORT[k]} (n={block[k]['n']})" for k in keys], [review[k]["rate"] for k in keys],
            [block[k]["rate"] for k in keys], "flagged (REVIEW or BLOCK)", "blocked (BLOCK)",
            "share of malicious test prompts"), "recall_by_attack_type"))
        return paths

    def _figures_robustness(self) -> list[str]:
        r = self.metrics["robustness"]
        labels = list(r["character"]["with_canonicalisation"])
        paths = [self._save(plots.fig_two_series_hbars(
            labels, [r["character"]["with_canonicalisation"][k]["block"] for k in labels],
            [r["character"]["without_canonicalisation"][k]["block"] for k in labels],
            "with canonicalisation (proposed)", "without canonicalisation",
            "recall on malicious test prompts at the BLOCK threshold"), "robustness_character")]
        labels = list(r["padding"]["with_augmentation"])
        paths.append(self._save(plots.fig_two_series_hbars(
            labels, [r["padding"]["with_augmentation"][k]["block"] for k in labels],
            [r["padding"]["without_augmentation"][k]["block"] for k in labels],
            "with mixed-window augmentation (proposed)", "without augmentation",
            "recall on malicious test prompts at the BLOCK threshold"), "robustness_padding"))
        return paths

    def _figures_explain(self) -> list[str]:
        text_row = self.importance[self.importance["feature"] == "text_model_score"].iloc[0]
        top = self.importance[self.importance["feature"] != "text_model_score"].head(12)
        ng = self.ngrams.head(12)
        return [self._save(plots.fig_feature_importance(
            [f.replace("_", " ") for f in top["feature"]], top["importance"].tolist(),
            ng["ngram"].tolist(), ng["weight"].tolist(), float(text_row["importance"])), "feature_importance")]

    # ------------------------------------------------------------ from files
    @classmethod
    def from_results(cls) -> "Run":
        """Rebuild the parts of a finished run that the figures need from the files on disk."""
        run = cls(verbose=False)
        with open(config.METRICS_FILE, encoding="utf-8") as fh:
            run.metrics = json.load(fh)
        run.df = load_corpus()
        scores = pd.read_csv(config.TABLES_DIR / "test_scores.csv")
        run.y_test = scores["label"].to_numpy()
        run.scores_test = {c[len("score_"):]: scores[c].to_numpy() for c in scores.columns if c.startswith("score_")}
        run.importance = pd.read_csv(config.TABLES_DIR / "feature_importance.csv")
        run.ngrams = pd.read_csv(config.TABLES_DIR / "top_ngrams.csv", keep_default_na=False)
        return run

    # ------------------------------------------------------------ model only
    def rebuild_model(self) -> PromptFirewall:
        """Refit only the deployed model and save it; results/ is left untouched.

        A model file is a pickle and is tied to the library versions that wrote it.  This method
        recreates models/firewall.joblib for the installed versions in a few minutes: the
        proposed model is fitted with the hyper-parameters that the saved run selected by
        cross-validation (results/metrics.json), then calibrated and given its two thresholds on
        the validation split, exactly as in the full run.  With the library versions of the saved
        run it reproduces the saved model.
        """
        try:
            with open(config.METRICS_FILE, encoding="utf-8") as fh:
                params = json.load(fh)["cross_validation"]["best_params"]["hybrid"]
        except (FileNotFoundError, KeyError, ValueError) as exc:
            raise FileNotFoundError(f"{_relative(config.METRICS_FILE)} is missing or incomplete, so the "
                                    "selected hyper-parameters are unknown - run the full study instead:  "
                                    "python -m promptfirewall.train") from exc
        self.load()
        self._log(f"refitting the proposed model with the saved hyper-parameters {params} ...")
        fitted = ex.fit_models(self.train_df, {"hybrid": params}, self.ws_train, keys=("hybrid",), seed=self.seed)
        raw_val = ex.score_frame(fitted, self.val_df, self.ws_val)["hybrid"]
        calibrated = PlattCalibrated.fit(fitted.models["hybrid"], raw_val, self.y_val)
        fitted.models["hybrid"] = calibrated
        thr = ex.select_thresholds(self.y_val, {"hybrid": calibrated.transform(raw_val)})["hybrid"]
        self._log("training the attack-type classifier ...")
        type_clf = ex.fit_type_classifier(fitted, self.train_df, self.ws_train, seed=self.seed)
        firewall = PromptFirewall(ex.make_detector(fitted, "hybrid"), type_clf,
                                  {"review": thr["fpr_5pct"], "block": thr["fpr_1pct"]}, self._model_card(params))
        path = firewall.save()
        self._log(f"firewall saved to {_relative(path)} (review threshold {thr['fpr_5pct']:.3f}, "
                  f"block threshold {thr['fpr_1pct']:.3f}); results/ was not changed")
        return firewall

    # ------------------------------------------------------------------ all
    def run_all(self) -> "Run":
        for stage in (self.load, self.tune, self.train, self.evaluate, self.generalise, self.stress,
                      self.explain, self.package, self.figures):
            stage()
        return self
