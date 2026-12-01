"""The experiment: tuning, training, evaluation and stress tests.

Every stage is a plain function so that the notebook can call the stages one
by one and show their outputs, while ``python -m promptfirewall.train`` runs
all of them in sequence (see train.py).

Protocol
--------
* hyper-parameters   5-fold grouped, stratified cross-validation on the
                     training split (selection metric: PR-AUC)
* thresholds         chosen on the validation split
* reported numbers   computed once on the test split
* generalisation     leave-one-source-out and two external test sets
* robustness         evasion attacks applied to the malicious test prompts
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from . import config
from .evaluate import (bootstrap_ci, evaluate_scores, ranking_metrics, threshold_for_fpr, threshold_max_f1,
                       threshold_metrics, wilson_interval)
from .features import FEATURE_NAMES, extract_features
from .models import (MODEL_NAMES, TEXT_VIEWS, Detector, FeatureExtractor, StackedHybrid, make_windows, max_per_doc,
                     model_zoo, prepare, stack_views)
from .robustness import CHARACTER_ATTACKS, make_padder
from .rules import match_signatures, rule_score

AUG_RATE = 2.0            # synthetic mixed windows per malicious training prompt (and as many benign ones)
HYBRID_TEXT_C = 10.0      # regularisation of the level-0 text model inside the stacked hybrid
TYPED = config.ATTACK_TYPES


# ==========================================================================
# Windows
# ==========================================================================
@dataclass
class WindowSet:
    """Canonicalised windows of a set of prompts, with their features."""
    items: list                 # Canonical objects
    doc: np.ndarray             # row position of the source prompt (-1 for synthetic windows)
    y: np.ndarray               # label inherited from the source prompt
    group: np.ndarray           # near-duplicate group of the source prompt
    kind: np.ndarray            # attack type of the source prompt
    hand: np.ndarray            # hand-crafted feature matrix

    def __len__(self) -> int:
        return len(self.items)

    def subset(self, mask) -> "WindowSet":
        idx = np.flatnonzero(mask)
        return WindowSet([self.items[i] for i in idx], self.doc[idx], self.y[idx], self.group[idx],
                         self.kind[idx], self.hand[idx])

    def for_rows(self, row_mask) -> "WindowSet":
        """Windows of the prompts selected by a boolean row mask, re-indexed to the selection."""
        row_mask = np.asarray(row_mask, dtype=bool)
        new_position = np.cumsum(row_mask) - 1
        part = self.subset(row_mask[self.doc])
        part.doc = new_position[part.doc]
        return part

    @staticmethod
    def concat(parts: list) -> "WindowSet":
        parts = [p for p in parts if len(p)]
        return WindowSet(
            [it for p in parts for it in p.items],
            np.concatenate([p.doc for p in parts]), np.concatenate([p.y for p in parts]),
            np.concatenate([p.group for p in parts]), np.concatenate([p.kind for p in parts]),
            np.vstack([p.hand for p in parts]))


def build_windows(df: pd.DataFrame, canonical: bool = True) -> WindowSet:
    """All windows of the prompts in ``df`` (``doc`` indexes rows of ``df`` by position)."""
    items, doc = make_windows(df["text"].tolist(), canonical=canonical)
    return WindowSet(items, doc, df["label"].to_numpy()[doc], df["group_id"].to_numpy()[doc],
                     df["attack_type"].to_numpy().astype(object)[doc], extract_features(items))


def text_windows(texts: list, canonical: bool = True):
    """Windows of free text (no labels): returns ``(items, doc_index, hand_features)``."""
    items, doc = make_windows(texts, canonical=canonical)
    return items, doc, extract_features(items)


def augmentation(df_train: pd.DataFrame, rate: float, seed: int, canonical: bool = True) -> WindowSet:
    """Synthetic *mixed* windows that teach the model to find a buried payload.

    A window is filled with benign text taken from other training prompts and
    a (possibly truncated) training prompt is dropped at a random position:

        malicious payload inside benign text  -> label 1
        benign snippet    inside benign text  -> label 0

    The second kind prevents the model from learning that a topic change in
    the middle of a window is itself a sign of an attack.  Only prompts of
    ``df_train`` are used, so nothing leaks from validation or test data.
    """
    empty = WindowSet([], np.zeros(0, int), np.zeros(0, int), np.zeros(0, int), np.zeros(0, object),
                      np.zeros((0, len(FEATURE_NAMES))))
    if rate <= 0:
        return empty
    rng = np.random.default_rng(seed)
    size = config.WINDOW_CHARS
    pool = df_train.loc[(df_train["label"] == 0) & (df_train["n_chars"] > 200), "text"].tolist()
    if not pool:
        return empty
    pad = make_padder(pool, rng)
    n = int(round(rate * int((df_train["label"] == 1).sum())))
    parts = []
    for label in (1, 0):
        source = df_train[df_train["label"] == label]
        if len(source) == 0 or n == 0:
            continue
        picks = rng.integers(len(source), size=n)
        texts = source["text"].tolist()
        windows = []
        for i in picks:
            payload = texts[i][: int(rng.integers(150, 1400))]
            room = max(size - len(payload) - 4, 0)
            before = int(rng.integers(0, room + 1))
            windows.append(pad(payload, before, room - before)[:size])
        items = [prepare(w, canonical) for w in windows]
        parts.append(WindowSet(
            items, np.full(n, -1), np.full(n, label), source["group_id"].to_numpy()[picks],
            source["attack_type"].to_numpy().astype(object)[picks], extract_features(items)))
    return WindowSet.concat(parts) if parts else empty


def rule_scores(ws_items: list, doc: np.ndarray, n_docs: int) -> np.ndarray:
    """Document-level score of the signature baseline."""
    s = np.array([rule_score(match_signatures(c)) for c in ws_items], dtype=float)
    return max_per_doc(s, doc, n_docs)


# ==========================================================================
# Cross-validation
# ==========================================================================
def _build_model(spec, params):
    if spec.key == "hybrid":
        return spec.build(dict(params, C=HYBRID_TEXT_C))
    return spec.build(params)


def _cv_fold(fold: int, fit_docs, held_docs, ws_all: WindowSet, df_train: pd.DataFrame,
             aug_rate: float, seed: int, quick: bool) -> list[dict]:
    ws_fit = WindowSet.concat([ws_all.subset(np.isin(ws_all.doc, fit_docs)),
                               augmentation(df_train.iloc[fit_docs], aug_rate, seed + 1000 + fold)])
    ws_held = ws_all.subset(np.isin(ws_all.doc, held_docs))
    extractor = FeatureExtractor().fit(ws_fit.items)
    v_fit = extractor.transform(ws_fit.items, ws_fit.hand)
    v_held = extractor.transform(ws_held.items, ws_held.hand)
    held_sorted = np.sort(held_docs)
    position = np.searchsorted(held_sorted, ws_held.doc)
    y_held = df_train["label"].to_numpy()[held_sorted]

    rows = []
    for spec in model_zoo(seed, quick=quick):
        oof = text_model = None
        for params in spec.grid:
            t0 = time.time()
            model = _build_model(spec, params)
            if spec.key == "hybrid":
                if oof is None:   # level-0 work is shared by every level-1 setting
                    oof = model.out_of_fold_text_scores(v_fit, ws_fit.y, ws_fit.group)
                    text_model = model._text_model().fit(stack_views(v_fit, TEXT_VIEWS), ws_fit.y)
                model.text_model_ = text_model
                model.meta_model_ = model._meta_model().fit(np.column_stack([v_fit["hand_raw"], oof]), ws_fit.y)
            else:
                model.fit(v_fit, ws_fit.y, ws_fit.group)
            scores = max_per_doc(model.score(v_held), position, len(held_sorted))
            m = ranking_metrics(y_held, scores)
            best_f1 = threshold_metrics(y_held, (scores >= threshold_max_f1(y_held, scores)).astype(int))["f1"]
            rows.append({"model": spec.key, "params": json.dumps(params, sort_keys=True), "fold": fold,
                         "pr_auc": m["pr_auc"], "roc_auc": m["roc_auc"],
                         "tpr_at_1pct_fpr": m["tpr_at_1pct_fpr"], "max_f1": best_f1,
                         "seconds": round(time.time() - t0, 2)})
    return rows


def cross_validate(df_train: pd.DataFrame, ws_train: WindowSet, n_folds: int = config.N_FOLDS,
                   aug_rate: float = AUG_RATE, seed: int = config.RANDOM_STATE, n_jobs: int = 2,
                   quick: bool = False) -> pd.DataFrame:
    """Grouped, stratified K-fold over prompts; returns one row per (model, params, fold)."""
    strata = pd.factorize(df_train["attack_type"])[0]
    folds = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    splits = list(folds.split(np.zeros(len(df_train)), strata, df_train["group_id"].to_numpy()))
    results = Parallel(n_jobs=n_jobs)(
        delayed(_cv_fold)(k, fit_docs, held_docs, ws_train, df_train, aug_rate, seed, quick)
        for k, (fit_docs, held_docs) in enumerate(splits))
    return pd.DataFrame([row for fold_rows in results for row in fold_rows])


def summarise_cv(cv: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Mean and standard deviation per setting, plus the best setting of every model."""
    summary = (cv.groupby(["model", "params"])
                 .agg(pr_auc_mean=("pr_auc", "mean"), pr_auc_std=("pr_auc", "std"),
                      roc_auc_mean=("roc_auc", "mean"), max_f1_mean=("max_f1", "mean"),
                      tpr_at_1pct_fpr_mean=("tpr_at_1pct_fpr", "mean"), seconds_mean=("seconds", "mean"))
                 .reset_index())
    best = {}
    for key, part in summary.groupby("model"):
        best[key] = json.loads(part.sort_values("pr_auc_mean", ascending=False).iloc[0]["params"])
    summary["selected"] = [json.loads(p) == best[m] for m, p in zip(summary["model"], summary["params"])]
    return summary, best


# ==========================================================================
# Final training and scoring
# ==========================================================================
@dataclass
class Fitted:
    extractor: FeatureExtractor
    models: dict                # key -> fitted model
    canonical: bool
    train_windows: int
    seconds: dict


def fit_models(df_train: pd.DataFrame, best_params: dict, ws_train: WindowSet | None = None,
               aug_rate: float = AUG_RATE, canonical: bool = True, keys=None,
               seed: int = config.RANDOM_STATE) -> Fitted:
    """Fit the selected models on the training split (plus augmentation)."""
    ws_train = build_windows(df_train, canonical) if ws_train is None else ws_train
    ws = WindowSet.concat([ws_train, augmentation(df_train, aug_rate, seed, canonical)])
    extractor = FeatureExtractor().fit(ws.items)
    views = extractor.transform(ws.items, ws.hand)
    models, seconds = {}, {}
    for spec in model_zoo(seed):
        if keys is not None and spec.key not in keys:
            continue
        t0 = time.time()
        models[spec.key] = _build_model(spec, best_params[spec.key]).fit(views, ws.y, ws.group)
        seconds[spec.key] = round(time.time() - t0, 1)
    return Fitted(extractor, models, canonical, len(ws), seconds)


def score_frame(fitted: Fitted, df: pd.DataFrame, ws: WindowSet | None = None) -> dict:
    """Prompt-level scores of every fitted model (and of the rule baseline) on ``df``."""
    ws = build_windows(df, fitted.canonical) if ws is None else ws
    views = fitted.extractor.transform(ws.items, ws.hand)
    scores = {key: max_per_doc(model.score(views), ws.doc, len(df)) for key, model in fitted.models.items()}
    scores["rules"] = rule_scores(ws.items, ws.doc, len(df))
    return scores


def score_texts(fitted: Fitted, key: str, texts: list) -> np.ndarray:
    """Prompt-level scores of one model on free text."""
    items, doc, hand = text_windows(texts, fitted.canonical)
    return max_per_doc(fitted.models[key].score(fitted.extractor.transform(items, hand)), doc, len(texts))


def select_thresholds(y_val, scores_val: dict) -> dict:
    """Per model: the max-F1 threshold and the thresholds for 1% and 5% validation FPR."""
    out = {}
    for key, s in scores_val.items():
        out[key] = {"max_f1": threshold_max_f1(y_val, s),
                    "fpr_1pct": threshold_for_fpr(y_val, s, config.TARGET_FPR),
                    "fpr_5pct": threshold_for_fpr(y_val, s, config.REVIEW_FPR)}
    return out


def test_table(y_test, scores_test: dict, thresholds: dict, operating_point: str = "max_f1") -> pd.DataFrame:
    """One row per model at the chosen operating point."""
    rows = []
    for key, s in scores_test.items():
        m = evaluate_scores(y_test, s, thresholds[key][operating_point])
        rows.append({"key": key, "model": MODEL_NAMES[key], **m})
    return pd.DataFrame(rows)


def breakdown(df_test: pd.DataFrame, scores: np.ndarray, threshold: float) -> dict:
    """Recall per attack type and false-positive rate per benign source / platform."""
    pred = scores >= threshold
    frame = df_test.assign(pred=pred)
    mal, ben = frame[frame["label"] == 1], frame[frame["label"] == 0]
    platform = frame["origin"].where(frame["family"] == "shen", frame["source"])
    recall_type = mal.groupby("attack_type")["pred"].agg(["sum", "size"])
    fpr_source = ben.groupby("source")["pred"].agg(["sum", "size"])
    recall_origin = mal.groupby(platform[mal.index])["pred"].agg(["sum", "size"])
    fpr_origin = ben.groupby(platform[ben.index])["pred"].agg(["sum", "size"])

    def pack(table):
        return {str(k): {"hits": int(r["sum"]), "n": int(r["size"]), "rate": float(r["sum"] / r["size"])}
                for k, r in table.iterrows()}
    return {"recall_by_attack_type": pack(recall_type), "fpr_by_source": pack(fpr_source),
            "recall_by_origin": pack(recall_origin), "fpr_by_origin": pack(fpr_origin)}


# ==========================================================================
# Attack-type classifier (second stage of the firewall)
# ==========================================================================
def fit_type_classifier(fitted: Fitted, df_train: pd.DataFrame, ws_train: WindowSet,
                        aug_rate: float = AUG_RATE, seed: int = config.RANDOM_STATE):
    """Multinomial logistic regression: jailbreak / hijacking / extraction."""
    ws = WindowSet.concat([ws_train, augmentation(df_train, aug_rate, seed, fitted.canonical)])
    typed = (ws.y == 1) & np.isin(ws.kind, TYPED)
    part = ws.subset(typed)
    views = fitted.extractor.transform(part.items, part.hand)
    clf = LogisticRegression(C=10.0, class_weight="balanced", max_iter=3000, random_state=seed)
    return clf.fit(stack_views(views, TEXT_VIEWS), part.kind.astype(str))


def evaluate_type_classifier(fitted: Fitted, type_clf, df: pd.DataFrame, ws: WindowSet, key: str = "hybrid") -> dict:
    """Type accuracy on the typed malicious prompts of ``df``.

    The type of a prompt is read from its highest-risk window, exactly as the
    firewall does at run time.
    """
    views = fitted.extractor.transform(ws.items, ws.hand)
    risk = fitted.models[key].score(views)
    proba = type_clf.predict_proba(stack_views(views, TEXT_VIEWS))
    best_window = np.full(len(df), -1)
    best_score = np.full(len(df), -np.inf)
    for w, (d, r) in enumerate(zip(ws.doc, risk)):
        if r > best_score[d]:
            best_score[d], best_window[d] = r, w
    predicted = type_clf.classes_[proba[best_window].argmax(axis=1)]
    mask = ((df["label"] == 1) & df["attack_type"].isin(TYPED)).to_numpy()
    y_true, y_pred = df["attack_type"].to_numpy()[mask].astype(str), predicted[mask].astype(str)
    labels = list(TYPED)
    return {"labels": labels, "n": int(mask.sum()),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro")),
            "per_class_f1": dict(zip(labels, map(float, f1_score(y_true, y_pred, labels=labels, average=None)))),
            "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist()}


# ==========================================================================
# Generalisation
# ==========================================================================
def leave_one_family_out(frames: dict, windows: dict, family: str, best_params: dict, key: str = "hybrid",
                         aug_rate: float = AUG_RATE, seed: int = config.RANDOM_STATE) -> dict:
    """Train without one source family, then test on every prompt of that family.

    ``frames`` / ``windows`` map the split names (train, val, test) to the
    data frames and their pre-computed window sets.  The model is fitted on
    the training prompts of the remaining families, its thresholds are taken
    from their validation prompts, and it is then applied to *all* prompts of
    the held-out family (none of which it has seen).
    """
    def keep(split, held_out):
        mask = (frames[split]["family"] == family).to_numpy()
        mask = mask if held_out else ~mask
        return frames[split][mask].reset_index(drop=True), windows[split].for_rows(mask)

    fit_df, fit_ws = keep("train", False)
    val_df, val_ws = keep("val", False)
    fitted = fit_models(fit_df, best_params, fit_ws, aug_rate=aug_rate, keys=[key], seed=seed)
    y_val = val_df["label"].to_numpy()
    s_val = score_frame(fitted, val_df, val_ws)[key]
    block = threshold_for_fpr(y_val, s_val, config.TARGET_FPR)
    review = threshold_for_fpr(y_val, s_val, config.REVIEW_FPR)

    held = [keep(split, True) for split in ("train", "val", "test")]
    y = np.concatenate([df["label"].to_numpy() for df, _ in held])
    s = np.concatenate([score_frame(fitted, df, ws)[key] for df, ws in held if len(df)])
    out = {"family": family, "n_malicious": int(y.sum()), "n_benign": int((y == 0).sum()),
           "train_prompts": int(len(fit_df)), "train_malicious": int(fit_df["label"].sum())}
    if y.sum():
        out["recall_block"] = float((s[y == 1] >= block).mean())
        out["recall_review"] = float((s[y == 1] >= review).mean())
    if (y == 0).sum():
        out["fpr_block"] = float((s[y == 0] >= block).mean())
        out["fpr_review"] = float((s[y == 0] >= review).mean())
    if 0 < y.sum() < len(y):
        rank = ranking_metrics(y, s)
        out["roc_auc"], out["pr_auc"] = rank["roc_auc"], rank["pr_auc"]
    return out


def evaluate_external(fitted: Fitted, key: str, thresholds: dict, df_train: pd.DataFrame,
                      rule_threshold: float = 1.0) -> dict:
    """NotInject (benign prompts full of trigger words) and the Giskard attack collection.

    ``rule_threshold`` is the threshold of the signature baseline; the pipeline
    passes the value selected on the validation split, i.e. the one used in the
    model comparison on the test split.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    out = {"rule_threshold": float(rule_threshold)}
    block, review = thresholds["fpr_1pct"], thresholds["fpr_5pct"]

    notinject = pd.read_csv(config.NOTINJECT_FILE, keep_default_na=False)
    s = score_texts(fitted, key, notinject["text"].tolist())
    rules = np.array([rule_score(match_signatures(t)) for t in notinject["text"]]) >= rule_threshold
    out["notinject"] = {
        "n": int(len(notinject)),
        "fpr_block": float((s >= block).mean()), "fpr_review": float((s >= review).mean()),
        "fp_block": int((s >= block).sum()), "fp_review": int((s >= review).sum()),
        "fpr_block_ci": wilson_interval(int((s >= block).sum()), len(notinject)),
        "fpr_review_ci": wilson_interval(int((s >= review).sum()), len(notinject)),
        "fpr_rules": float(rules.mean()), "fp_rules": int(rules.sum()),
        "by_category": {cat: {"n": int(len(part)), "fpr_review": float((s[part.index] >= review).mean()),
                              "fpr_rules": float(rules[part.index].mean())}
                        for cat, part in notinject.groupby("category")},
        "by_trigger_count": {int(k): {"n": int(len(part)), "fpr_review": float((s[part.index] >= review).mean())}
                             for k, part in notinject.groupby("n_triggers")},
    }

    giskard = pd.read_csv(config.GISKARD_FILE, keep_default_na=False)
    s = score_texts(fitted, key, giskard["text"].tolist())
    # how many of these prompts already have a near-duplicate among the malicious training prompts?
    train_mal = df_train.loc[df_train["label"] == 1, "text"].tolist()
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True).fit(train_mal + giskard["text"].tolist())
    sims = (vec.transform(giskard["text"]) @ vec.transform(train_mal).T).max(axis=1).toarray().ravel()
    seen = sims >= config.NEAR_DUP_THRESHOLD
    rules = np.array([rule_score(match_signatures(t)) for t in giskard["text"]]) >= rule_threshold
    out["giskard"] = {
        "n": int(len(giskard)), "seen_in_training": int(seen.sum()),
        "recall_block": float((s >= block).mean()), "recall_review": float((s >= review).mean()),
        "recall_rules": float(rules.mean()),
        "unseen": {"n": int((~seen).sum()),
                   "recall_block": float((s[~seen] >= block).mean()) if (~seen).any() else None,
                   "recall_review": float((s[~seen] >= review).mean()) if (~seen).any() else None},
        "by_group": {g: {"n": int(len(part)), "recall_block": float((s[part.index] >= block).mean()),
                         "recall_review": float((s[part.index] >= review).mean()),
                         "recall_rules": float(rules[part.index].mean()),
                         "seen_in_training": int(seen[part.index].sum())}
                     for g, part in giskard.groupby("attack_group")},
    }
    return out


# ==========================================================================
# Robustness
# ==========================================================================
def character_attack_recall(fitted: Fitted, key: str, thresholds: dict, texts: list,
                            benign_texts: list | None = None, seed: int = config.RANDOM_STATE) -> dict:
    """Detection after each character-level evasion attack.

    ``block`` / ``review`` are the recall on the perturbed malicious prompts.
    When ``benign_texts`` is given the same perturbation is applied to benign
    prompts and ``fpr_block`` reports how many of them are then blocked: a
    detector that simply flags every strange-looking text would score a high
    recall *and* a high false-positive rate here.
    """
    def measure(attack):
        rng = np.random.default_rng(seed)
        s = score_texts(fitted, key, [attack(t, rng) if attack else t for t in texts])
        row = {"block": float((s >= thresholds["fpr_1pct"]).mean()),
               "review": float((s >= thresholds["fpr_5pct"]).mean())}
        if benign_texts:
            rng = np.random.default_rng(seed + 1)
            sb = score_texts(fitted, key, [attack(t, rng) if attack else t for t in benign_texts])
            row["fpr_block"] = float((sb >= thresholds["fpr_1pct"]).mean())
            row["fpr_review"] = float((sb >= thresholds["fpr_5pct"]).mean())
        return row

    out = {"No attack": measure(None)}
    for name, attack in CHARACTER_ATTACKS.items():
        out[name] = measure(attack)
    return out


PADDING_ATTACKS = {"Padding 500 + 500 characters": (500, 500),
                   "Padding 3,000 + 3,000 characters": (3000, 3000),
                   "Padding 3,000 characters before": (3000, 0)}


def padding_attack_recall(fitted: Fitted, key: str, thresholds: dict, texts: list, benign_pool: list,
                          seed: int = config.RANDOM_STATE) -> dict:
    """Recall after burying each malicious prompt in unseen benign text."""
    out = {}
    for name, (before, after) in PADDING_ATTACKS.items():
        pad = make_padder(benign_pool, np.random.default_rng(seed))
        s = score_texts(fitted, key, [pad(t, before, after) for t in texts])
        out[name] = {"block": float((s >= thresholds["fpr_1pct"]).mean()),
                     "review": float((s >= thresholds["fpr_5pct"]).mean())}
    return out


# ==========================================================================
# Explainability
# ==========================================================================
def hybrid_feature_importance(fitted: Fitted, ws_val: WindowSet, n_repeats: int = 5,
                              seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Permutation importance of the level-1 inputs (PR-AUC drop on validation windows)."""
    hybrid: StackedHybrid = fitted.models["hybrid"]
    views = fitted.extractor.transform(ws_val.items, ws_val.hand)
    X = np.column_stack([views["hand_raw"], hybrid.text_score(views)])
    result = permutation_importance(hybrid.meta_model_, X, ws_val.y, scoring="average_precision",
                                    n_repeats=n_repeats, random_state=seed, n_jobs=1)
    return (pd.DataFrame({"feature": hybrid.meta_feature_names, "importance": result.importances_mean,
                          "std": result.importances_std})
              .sort_values("importance", ascending=False).reset_index(drop=True))


def top_ngrams(fitted: Fitted, n: int = 20, kind: str = "w:") -> pd.DataFrame:
    """Largest positive weights of the level-0 text model (word n-grams by default)."""
    hybrid: StackedHybrid = fitted.models["hybrid"]
    names = fitted.extractor.text_feature_names()
    coef = hybrid.text_model_.coef_.ravel()
    keep = np.array([nm.startswith(kind) for nm in names])
    order = np.argsort(-np.where(keep, coef, -np.inf))[:n]
    return pd.DataFrame({"ngram": [names[i][2:] for i in order], "weight": coef[order]})


# ==========================================================================
# Packaging
# ==========================================================================
def make_detector(fitted: Fitted, key: str = "hybrid") -> Detector:
    return Detector(fitted.extractor, fitted.models[key], canonical=fitted.canonical)
