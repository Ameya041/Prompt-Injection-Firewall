"""Feature views, model zoo and the deployable detector.

A prompt is processed in four steps:

    raw text --> windows --> canonical text --> feature views --> model

``FeatureExtractor`` produces three *views* of each window:

    word      TF-IDF over word uni- and bi-grams          (sparse)
    char      TF-IDF over character 3-5-grams             (sparse)
    hand_raw  40 hand-crafted security features           (dense)

and every model in the comparison consumes a subset of them.  The proposed
model, ``StackedHybrid``, is a two-level stack: a logistic regression reads
the text (word + char views) and a gradient-boosting model combines its
score with the hand-crafted features.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import hstack
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from . import config
from .features import FEATURE_NAMES, extract_features
from .normalize import Canonical, canonicalize, plain_lowercase, split_windows

WORD_PARAMS = dict(analyzer="word", ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True,
                   max_features=100_000, lowercase=False, token_pattern=r"(?u)\b\w+\b", dtype=np.float32)
CHAR_PARAMS = dict(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_df=0.95, sublinear_tf=True,
                   max_features=200_000, lowercase=False, dtype=np.float32)
TEXT_VIEWS = ("word", "char")


# --------------------------------------------------------------------------
# Windows and canonical text
# --------------------------------------------------------------------------
def prepare(text: str, canonical: bool = True) -> Canonical:
    """Canonicalise one window (or only lower-case it, for the ablation)."""
    if canonical:
        return canonicalize(text)
    return Canonical(raw=text, clean=(text or "").strip(), skeleton=plain_lowercase(text), stats={})


def make_windows(texts, canonical: bool = True, size: int | None = None, stride: int | None = None):
    """Cut every text into overlapping windows and canonicalise them.

    Returns ``(items, doc_index)`` where ``doc_index[i]`` is the position in
    ``texts`` of the prompt that window ``i`` came from.  A prompt's score is
    the maximum of its window scores (see ``max_per_doc``).
    """
    size = size or config.WINDOW_CHARS
    stride = stride or config.WINDOW_STRIDE
    items, doc_index = [], []
    for i, text in enumerate(texts):
        text = text if isinstance(text, str) else ""
        for w in split_windows(text, size, stride, config.MAX_WINDOWS):
            items.append(prepare(w, canonical))
            doc_index.append(i)
    return items, np.asarray(doc_index, dtype=np.int64)


def max_per_doc(window_scores: np.ndarray, doc_index: np.ndarray, n_docs: int) -> np.ndarray:
    """Aggregate window scores into one score per prompt (maximum)."""
    out = np.full(n_docs, -np.inf)
    np.maximum.at(out, doc_index, window_scores)
    return out


# --------------------------------------------------------------------------
# Feature views
# --------------------------------------------------------------------------
class FeatureExtractor:
    """Fits the two TF-IDF vocabularies; the dense features need no fitting."""

    def __init__(self, word_params: dict | None = None, char_params: dict | None = None):
        self.word_params = dict(WORD_PARAMS if word_params is None else word_params)
        self.char_params = dict(CHAR_PARAMS if char_params is None else char_params)

    def fit(self, items: list[Canonical]):
        skeletons = [c.skeleton for c in items]
        self.word_ = TfidfVectorizer(**self.word_params).fit(skeletons)
        self.char_ = TfidfVectorizer(**self.char_params).fit(skeletons)
        return self

    def transform(self, items: list[Canonical], hand: np.ndarray | None = None) -> dict:
        skeletons = [c.skeleton for c in items]
        return {
            "word": self.word_.transform(skeletons),
            "char": self.char_.transform(skeletons),
            "hand_raw": extract_features(items) if hand is None else hand,
        }

    def text_feature_names(self) -> np.ndarray:
        """Names of the columns of the concatenated (word, char) text matrix."""
        names = ["w:" + t for t in self.word_.get_feature_names_out()]
        names += ["c:" + t for t in self.char_.get_feature_names_out()]
        return np.asarray(names, dtype=object)


def stack_views(views: dict, names: tuple):
    """Concatenate the requested views into one design matrix."""
    if tuple(names) == ("hand_raw",):
        return views["hand_raw"]
    mats = [views[n] for n in names]
    return mats[0] if len(mats) == 1 else hstack(mats, format="csr")


def slice_views(views: dict, rows) -> dict:
    """Row-subset every view."""
    return {k: v[rows] for k, v in views.items()}


def _proba(estimator, X) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X)[:, 1]
    return estimator.decision_function(X)


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
class ViewModel:
    """A scikit-learn estimator bound to the feature views it consumes."""

    def __init__(self, estimator, views: tuple):
        self.estimator = estimator
        self.views = tuple(views)

    def fit(self, views: dict, y, groups=None):
        self.estimator = clone(self.estimator).fit(stack_views(views, self.views), y)
        return self

    def score(self, views: dict) -> np.ndarray:
        return _proba(self.estimator, stack_views(views, self.views))


class StackedHybrid:
    """Proposed detector: text model (level 0) + expert features (level 1).

    Level 0  logistic regression on the word and character TF-IDF views.
    Level 1  gradient boosting on the 40 hand-crafted features *plus* the
             level-0 score.

    The level-1 model must be trained on level-0 scores that were produced
    for unseen rows, otherwise it would learn to trust an over-confident
    input.  ``fit`` therefore generates out-of-fold level-0 scores with a
    grouped K-fold before refitting level 0 on all rows.
    """

    def __init__(self, C: float = 10.0, learning_rate: float = 0.05, max_leaf_nodes: int = 15,
                 max_iter: int = 300, n_inner: int = 4, seed: int = config.RANDOM_STATE):
        self.C = C
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.max_iter = max_iter
        self.n_inner = n_inner
        self.seed = seed

    def _text_model(self):
        return LogisticRegression(C=self.C, class_weight="balanced", max_iter=3000, random_state=self.seed)

    def _meta_model(self):
        return HistGradientBoostingClassifier(
            learning_rate=self.learning_rate, max_leaf_nodes=self.max_leaf_nodes, max_iter=self.max_iter,
            class_weight="balanced", random_state=self.seed)

    def out_of_fold_text_scores(self, views: dict, y, groups) -> np.ndarray:
        X = stack_views(views, TEXT_VIEWS)
        oof = np.zeros(X.shape[0])
        folds = StratifiedGroupKFold(n_splits=self.n_inner, shuffle=True, random_state=self.seed)
        for fit_rows, held_rows in folds.split(X, y, groups):
            oof[held_rows] = self._text_model().fit(X[fit_rows], y[fit_rows]).predict_proba(X[held_rows])[:, 1]
        return oof

    def fit(self, views: dict, y, groups=None, oof: np.ndarray | None = None):
        y = np.asarray(y)
        groups = np.arange(len(y)) if groups is None else groups
        if oof is None:
            oof = self.out_of_fold_text_scores(views, y, groups)
        self.text_model_ = self._text_model().fit(stack_views(views, TEXT_VIEWS), y)
        self.meta_model_ = self._meta_model().fit(np.column_stack([views["hand_raw"], oof]), y)
        return self

    def text_score(self, views: dict) -> np.ndarray:
        return self.text_model_.predict_proba(stack_views(views, TEXT_VIEWS))[:, 1]

    def score(self, views: dict) -> np.ndarray:
        return self.meta_model_.predict_proba(np.column_stack([views["hand_raw"], self.text_score(views)]))[:, 1]

    meta_feature_names = FEATURE_NAMES + ["text_model_score"]


class PlattCalibrated:
    """Monotone re-scaling of a model's score into a probability (Platt scaling).

        p = sigmoid(a * logit(score) + b)

    ``a`` and ``b`` are fitted on validation prompts with their true class
    proportions, so ``p`` can be read as "the share of validation prompts with
    this score that were malicious".  The mapping is strictly increasing: the
    ranking of prompts - and therefore ROC and PR curves - is unchanged.
    """

    def __init__(self, model, a: float = 1.0, b: float = 0.0):
        self.model = model
        self.a = float(a)
        self.b = float(b)

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    @classmethod
    def fit(cls, model, raw_scores, y) -> "PlattCalibrated":
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(cls._logit(raw_scores).reshape(-1, 1), np.asarray(y))
        return cls(model, lr.coef_[0, 0], lr.intercept_[0])

    def transform(self, raw_scores) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-(self.a * self._logit(raw_scores) + self.b)))

    def score(self, views: dict) -> np.ndarray:
        return self.transform(self.model.score(views))

    def __getattr__(self, name):
        # expose text_model_, meta_model_, text_score ... of the wrapped model
        if name in ("model", "a", "b") or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.model, name)


@dataclass
class ModelSpec:
    key: str
    name: str                 # display name used in tables and plots
    family: str
    inputs: str               # human-readable description of the features used
    grid: list = field(default_factory=list)   # parameter dicts tried in cross-validation
    build: object = None      # callable(params) -> unfitted model with fit(views, y, groups) / score(views)


def _grid(**options) -> list[dict]:
    """Cartesian product of the given parameter options."""
    combos = [{}]
    for key, values in options.items():
        combos = [dict(c, **{key: v}) for c in combos for v in values]
    return combos


def model_zoo(seed: int = config.RANDOM_STATE, quick: bool = False) -> list[ModelSpec]:
    """The supervised models compared in the report (``quick`` shrinks the grids)."""
    specs = [
        ModelSpec(
            key="nb", name="Multinomial Naive Bayes", family="probabilistic", inputs="word TF-IDF",
            grid=_grid(alpha=[0.01, 0.03, 0.1, 0.3, 1.0]),
            build=lambda p: ViewModel(MultinomialNB(**p), ("word",)),
        ),
        ModelSpec(
            key="lr", name="Logistic Regression", family="linear", inputs="word + char TF-IDF",
            grid=_grid(C=[1.0, 3.0, 10.0, 30.0]),
            build=lambda p: ViewModel(
                LogisticRegression(class_weight="balanced", max_iter=3000, random_state=seed, **p), TEXT_VIEWS),
        ),
        ModelSpec(
            key="svm", name="Linear SVM", family="linear", inputs="word + char TF-IDF",
            grid=_grid(C=[0.03, 0.1, 0.3, 1.0]),
            # dual=True is what every scikit-learn version selects here (more features than samples);
            # it is spelled out so that old and new versions behave identically
            build=lambda p: ViewModel(LinearSVC(class_weight="balanced", dual=True, random_state=seed, **p),
                                      TEXT_VIEWS),
        ),
        ModelSpec(
            key="rf", name="Random Forest", family="tree ensemble", inputs="40 hand-crafted features",
            grid=_grid(min_samples_leaf=[1, 3], max_features=["sqrt", 0.5]),
            build=lambda p: ViewModel(
                RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample", n_jobs=1,
                                       random_state=seed, **p), ("hand_raw",)),
        ),
        ModelSpec(
            key="hgb", name="Gradient Boosting", family="tree ensemble", inputs="40 hand-crafted features",
            grid=_grid(learning_rate=[0.05, 0.1], max_leaf_nodes=[15, 31]),
            build=lambda p: ViewModel(
                HistGradientBoostingClassifier(max_iter=300, class_weight="balanced", random_state=seed, **p),
                ("hand_raw",)),
        ),
        ModelSpec(
            key="hybrid", name="Stacked hybrid (proposed)", family="stacked ensemble",
            inputs="word + char TF-IDF, hand-crafted features",
            grid=_grid(learning_rate=[0.05, 0.1], max_leaf_nodes=[7, 15]),
            build=lambda p: StackedHybrid(seed=seed, **p),
        ),
    ]
    if quick:
        for s in specs:
            s.grid = s.grid[len(s.grid) // 2: len(s.grid) // 2 + 1]
    return specs


MODEL_NAMES = {"rules": "Rule-based signatures", **{s.key: s.name for s in model_zoo()}}


# --------------------------------------------------------------------------
# Deployable detector
# --------------------------------------------------------------------------
class Detector:
    """Raw text -> risk score, using windowed max-pooling inference."""

    def __init__(self, extractor: FeatureExtractor, model, canonical: bool = True,
                 window: int | None = None, stride: int | None = None):
        self.extractor = extractor
        self.model = model
        self.canonical = canonical
        self.window = window or config.WINDOW_CHARS
        self.stride = stride or config.WINDOW_STRIDE

    def windows(self, texts):
        items, doc_index = make_windows(texts, canonical=self.canonical, size=self.window, stride=self.stride)
        return items, doc_index, self.extractor.transform(items)

    def score(self, texts) -> np.ndarray:
        """Risk score in [0, 1] for each prompt (maximum over its windows)."""
        texts = list(texts)
        if not texts:
            return np.zeros(0)
        _, doc_index, views = self.windows(texts)
        return max_per_doc(self.model.score(views), doc_index, len(texts))
