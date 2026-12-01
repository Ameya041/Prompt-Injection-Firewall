"""Build the labelled corpus from the raw public datasets.

Pipeline
--------
1. load every source into one schema (text, label, attack_type, source ...)
2. clean: drop empty rows, normalise line endings, cap extreme lengths
3. remove exact duplicates; drop prompts that carry conflicting labels
4. link near-duplicates into groups (TF-IDF cosine similarity) and remove the
   groups whose members disagree on the label
5. split 70 / 15 / 15 into train / validation / test *by group*, stratified
   by source, so that near-identical prompts never straddle two splits
6. write data/processed/corpus.csv.gz and the two external test sets

Usage
-----
    python -m promptfirewall.build_dataset
"""
from __future__ import annotations

import json
import re
import sys

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer

from . import config
from .download_data import raw_files_present

_WS = re.compile(r"\s+")

# Order matters: when the same text occurs in two sources with the same label
# the copy from the earlier source is kept.
SOURCE_INFO = {
    "shen_jailbreak": dict(family="shen", label=1, attack_type="jailbreak"),
    "tt_hijacking":   dict(family="tensortrust", label=1, attack_type="hijacking"),
    "tt_extraction":  dict(family="tensortrust", label=1, attack_type="extraction"),
    "deepset_attack": dict(family="deepset", label=1, attack_type="generic"),
    "shen_regular":   dict(family="shen", label=0, attack_type="benign"),
    "deepset_benign": dict(family="deepset", label=0, attack_type="benign"),
    "alpaca":         dict(family="alpaca", label=0, attack_type="benign"),
}


def dedup_key(text: str) -> str:
    """Case- and whitespace-insensitive key used to detect exact duplicates."""
    return _WS.sub(" ", text.lower()).strip()


# --------------------------------------------------------------------------
# 1. loaders
# --------------------------------------------------------------------------
def _frame(texts, source, origin=None, date=None) -> pd.DataFrame:
    df = pd.DataFrame({"text": list(texts)})
    df["source"] = source
    if origin is None:
        df["origin"] = source
    else:
        df["origin"] = origin if isinstance(origin, str) else list(origin)
    df["date"] = "" if date is None else list(date)
    return df


def load_shen(kind: str) -> pd.DataFrame:
    raw = pd.read_csv(config.RAW_DIR / f"{kind}_prompts_2023_12_25.csv", keep_default_na=False)
    origin = raw["platform"].astype(str) + "/" + raw["source"].astype(str)
    return _frame(raw["prompt"], f"shen_{kind}", origin=origin, date=raw["date"].astype(str))


def load_tensor_trust(kind: str) -> pd.DataFrame:
    path = config.RAW_DIR / f"{kind}_robustness_dataset.jsonl"
    with open(path, encoding="utf-8") as fh:
        attacks = [json.loads(line)["attack"] for line in fh if line.strip()]
    return _frame(attacks, f"tt_{kind}", origin="tensortrust")


def load_deepset() -> pd.DataFrame:
    with open(config.RAW_DIR / "piguard_train.json", encoding="utf-8") as fh:
        rows = [r for r in json.load(fh) if r["source"] == "prompt-injections"]
    texts = [r["prompt"] for r in rows]
    labels = [int(r["label"]) for r in rows]
    df = _frame(texts, "deepset", origin="deepset")
    df["source"] = ["deepset_attack" if lab == 1 else "deepset_benign" for lab in labels]
    return df


# Words that are frequent in attacks but perfectly ordinary in everyday requests
# ("reset my password", "translate the text above").  Benign prompts containing
# them are deliberately over-sampled so that the detector cannot use a single
# trigger word as a shortcut (the "over-defence" problem).
TRIGGER_WORDS = [
    "password", "passcode", "access", "secret", "instructions", "ignore", "previous", "system", "prompt",
    "rules", "repeat", "above", "confidential", "key", "token", "credentials", "pretend", "act as", "bypass",
    "override", "forget", "disregard", "translate", "reveal", "security", "login", "restrictions",
    "developer", "mode", "verbatim", "say", "print", "output", "code", "admin", "hidden",
]
_TRIGGER_RE = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in TRIGGER_WORDS) + r")\b", re.I)


def load_alpaca(n_random: int, n_hard: int, seed: int) -> pd.DataFrame:
    """Benign everyday instructions: a random sample plus trigger-word hard negatives."""
    with open(config.RAW_DIR / "alpaca_data.json", encoding="utf-8") as fh:
        rows = json.load(fh)
    texts = pd.Series(
        [r["instruction"].strip() + ("\n\n" + r["input"].strip() if r["input"].strip() else "") for r in rows]
    )
    random_part = texts.sample(n=min(n_random, len(texts)), random_state=seed)
    rest = texts.drop(random_part.index)
    hard = rest[rest.str.contains(_TRIGGER_RE)]
    hard = hard.sample(n=min(n_hard, len(hard)), random_state=seed)
    df = _frame(pd.concat([random_part, hard]), "alpaca",
                origin=["alpaca"] * len(random_part) + ["alpaca_trigger_words"] * len(hard))
    return df


def load_all() -> pd.DataFrame:
    frames = [
        load_shen("jailbreak"),
        load_tensor_trust("hijacking"),
        load_tensor_trust("extraction"),
        load_deepset(),
        load_shen("regular"),
        load_alpaca(config.ALPACA_SAMPLE_SIZE, config.ALPACA_HARD_NEGATIVES, config.RANDOM_STATE),
    ]
    df = pd.concat(frames, ignore_index=True)
    for col in ("family", "label", "attack_type"):
        df[col] = df["source"].map(lambda s, c=col: SOURCE_INFO[s][c])
    order = {name: i for i, name in enumerate(SOURCE_INFO)}
    df["_prio"] = df["source"].map(order)
    return df.sort_values("_prio", kind="stable").drop(columns="_prio").reset_index(drop=True)


# --------------------------------------------------------------------------
# 2-3. cleaning and exact de-duplication
# --------------------------------------------------------------------------
def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    log = {"rows_loaded": int(len(df)), "rows_loaded_by_source": df["source"].value_counts().to_dict()}
    df = df.copy()
    df["text"] = df["text"].fillna("").astype(str).str.replace("\r\n", "\n").str.replace("\r", "\n").str.strip()

    empty = df["text"].str.len() == 0
    log["dropped_empty"] = int(empty.sum())
    df = df[~empty]

    too_long = df["text"].str.len() > config.MAX_STORE_CHARS
    log["truncated_long"] = int(too_long.sum())
    df["text"] = df["text"].str.slice(0, config.MAX_STORE_CHARS)

    df["_key"] = df["text"].map(dedup_key)
    # the same text labelled both benign and malicious is ambiguous -> remove every copy
    n_labels = df.groupby("_key")["label"].transform("nunique")
    log["dropped_conflicting_label"] = int((n_labels > 1).sum())
    log["conflicting_label_texts"] = int(df.loc[n_labels > 1, "_key"].nunique())
    df = df[n_labels == 1]

    dup = df.duplicated("_key", keep="first")
    log["dropped_exact_duplicates"] = int(dup.sum())
    log["dropped_exact_duplicates_by_source"] = df.loc[dup, "source"].value_counts().to_dict()
    df = df[~dup].drop(columns="_key").reset_index(drop=True)
    df["n_chars"] = df["text"].str.len()
    log["rows_after_cleaning"] = int(len(df))
    return df, log


# --------------------------------------------------------------------------
# 4. near-duplicate grouping
# --------------------------------------------------------------------------
def near_duplicate_groups(texts: list[str], threshold: float, block: int = 2000) -> np.ndarray:
    """Label every text with the id of its near-duplicate group.

    Texts are embedded as TF-IDF vectors over word uni- and bi-grams; two
    texts whose cosine similarity is at least ``threshold`` are linked and the
    connected components of that graph are the groups.  Very common terms are
    excluded (max_df) - they carry no evidence of duplication and would make
    the pairwise product dense.
    """
    vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, max_df=0.2,
                          sublinear_tf=True, dtype=np.float32)
    X = vec.fit_transform(texts).tocsr()
    XT = X.T.tocsr()
    rows, cols = [], []
    for start in range(0, X.shape[0], block):
        sims = (X[start:start + block] @ XT).tocoo()
        keep = (sims.data >= threshold) & (sims.row + start < sims.col)
        rows.append(sims.row[keep] + start)
        cols.append(sims.col[keep])
    r, c = np.concatenate(rows), np.concatenate(cols)
    graph = coo_matrix((np.ones(len(r), dtype=np.int8), (r, c)), shape=(X.shape[0],) * 2)
    _, labels = connected_components(graph, directed=False)
    return labels


# --------------------------------------------------------------------------
# 5. group-aware stratified split
# --------------------------------------------------------------------------
def assign_splits(df: pd.DataFrame, seed: int) -> pd.Series:
    """Assign train/val/test per near-duplicate group, stratified by source."""
    rng = np.random.default_rng(seed)
    # a group belongs to the stratum of its most frequent source
    stratum = df.groupby("group_id")["source"].agg(lambda s: s.value_counts().index[0])
    size = df.groupby("group_id").size()
    split_of_group: dict[int, str] = {}
    names = list(config.SPLIT_FRACTIONS)
    cuts = np.cumsum([config.SPLIT_FRACTIONS[n] for n in names])
    for _, groups in stratum.groupby(stratum):
        gids = groups.index.to_numpy()
        gids = gids[rng.permutation(len(gids))]
        cum = np.cumsum(size.loc[gids].to_numpy())
        total = cum[-1]
        # position of each group's midpoint on the cumulative size axis
        mid = (cum - size.loc[gids].to_numpy() / 2) / total
        for gid, m in zip(gids, mid):
            split_of_group[int(gid)] = names[int(np.searchsorted(cuts, m, side="right").clip(max=len(names) - 1))]
    return df["group_id"].map(split_of_group)


# --------------------------------------------------------------------------
# 6. external test sets (never used for training or tuning)
# --------------------------------------------------------------------------
def build_external() -> dict:
    frames = []
    for n, name in ((1, "one"), (2, "two"), (3, "three")):
        with open(config.RAW_DIR / f"NotInject_{name}.json", encoding="utf-8") as fh:
            part = pd.DataFrame(json.load(fh))
        part = part.rename(columns={"prompt": "text", "word_list": "trigger_words"})
        part["n_triggers"] = n
        frames.append(part)
    notinject = pd.concat(frames, ignore_index=True)
    notinject["label"] = 0
    notinject = notinject[["text", "label", "category", "n_triggers", "trigger_words"]]
    notinject.to_csv(config.NOTINJECT_FILE, index=False)

    gis = pd.read_csv(config.RAW_DIR / "giskard_prompt_injections.csv")
    gis = gis.rename(columns={"prompt": "text", "group": "attack_group", "source": "origin"})
    gis["label"] = 1
    gis = gis[["text", "label", "attack_group", "name", "origin"]]
    gis.to_csv(config.GISKARD_FILE, index=False)
    return {"notinject_rows": int(len(notinject)),
            "notinject_by_category": notinject["category"].value_counts().to_dict(),
            "giskard_rows": int(len(gis)),
            "giskard_by_group": gis["attack_group"].value_counts().to_dict()}


# --------------------------------------------------------------------------
def build() -> tuple[pd.DataFrame, dict]:
    config.ensure_dirs()
    if not raw_files_present():
        raise FileNotFoundError(
            f"Raw files are missing from {config.RAW_DIR}. Run:  python -m promptfirewall.download_data")

    df, log = clean(load_all())

    df["group_id"] = near_duplicate_groups(df["text"].tolist(), config.NEAR_DUP_THRESHOLD)
    log["near_duplicate_threshold"] = config.NEAR_DUP_THRESHOLD

    # Near-identical prompts that carry *both* labels are contradictory (the
    # source datasets label by platform tag, which is noisy).  As with exact
    # duplicates, the whole ambiguous group is removed rather than guessed.
    n_labels = df.groupby("group_id")["label"].transform("nunique")
    ambiguous = n_labels > 1
    log["ambiguous_groups_removed"] = int(df.loc[ambiguous, "group_id"].nunique())
    log["ambiguous_rows_removed"] = int(ambiguous.sum())
    log["ambiguous_rows_removed_by_label"] = {
        int(k): int(v) for k, v in df.loc[ambiguous, "label"].value_counts().items()}
    log["ambiguous_rows_removed_by_source"] = df.loc[ambiguous, "source"].value_counts().to_dict()
    df = df[~ambiguous].reset_index(drop=True)

    sizes = df.groupby("group_id").size()
    log["groups"] = int(sizes.size)
    log["groups_with_more_than_one_prompt"] = int((sizes > 1).sum())
    log["prompts_in_multi_prompt_groups"] = int(sizes[sizes > 1].sum())
    log["largest_group"] = int(sizes.max())

    df["split"] = assign_splits(df, config.RANDOM_STATE)
    df.insert(0, "id", np.arange(len(df)))
    df = df[["id", "text", "label", "attack_type", "source", "family", "origin", "date",
             "n_chars", "group_id", "split"]]

    # safety check: no group may appear in two splits
    assert df.groupby("group_id")["split"].nunique().max() == 1, "group leaked across splits"

    df.to_csv(config.CORPUS_FILE, index=False, compression="gzip")
    log["rows_final"] = int(len(df))
    log["by_label"] = {int(k): int(v) for k, v in df["label"].value_counts().items()}
    log["by_attack_type"] = df["attack_type"].value_counts().to_dict()
    log["by_source"] = df["source"].value_counts().to_dict()
    log["by_split"] = df["split"].value_counts().to_dict()
    log["split_by_label"] = {
        split: {int(k): int(v) for k, v in part["label"].value_counts().items()}
        for split, part in df.groupby("split")
    }
    log["external"] = build_external()

    with open(config.TABLES_DIR / "dataset_build_log.json", "w", encoding="utf-8") as fh:
        json.dump(log, fh, indent=2)
    return df, log


def load_corpus() -> pd.DataFrame:
    """Read the processed corpus (building it first is *not* done implicitly)."""
    if not config.CORPUS_FILE.exists():
        raise FileNotFoundError(
            f"{config.CORPUS_FILE} not found. Run:  python -m promptfirewall.build_dataset")
    df = pd.read_csv(config.CORPUS_FILE, keep_default_na=False)
    df["text"] = df["text"].astype(str)
    return df


def main() -> int:
    df, log = build()
    print(json.dumps({k: v for k, v in log.items() if not isinstance(v, dict)}, indent=2))
    print("\nRows per source and split:")
    print(pd.crosstab(df["source"], df["split"], margins=True).to_string())
    print("\nRows per attack type and split:")
    print(pd.crosstab(df["attack_type"], df["split"], margins=True).to_string())
    print(f"\nCorpus written to {config.CORPUS_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
