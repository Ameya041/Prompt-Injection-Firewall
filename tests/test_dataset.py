"""Integrity of the processed corpus (skipped until it has been built)."""
import pytest

from promptfirewall import config

pytestmark = pytest.mark.skipif(not config.CORPUS_FILE.exists(),
                                reason="no corpus - run `python -m promptfirewall.build_dataset` first")


@pytest.fixture(scope="module")
def corpus():
    from promptfirewall.build_dataset import load_corpus
    return load_corpus()


def test_schema_and_labels(corpus):
    assert {"id", "text", "label", "attack_type", "source", "family", "group_id", "split"} <= set(corpus.columns)
    assert set(corpus["label"].unique()) == {0, 1}
    assert (corpus.loc[corpus["label"] == 0, "attack_type"] == "benign").all()
    assert set(corpus.loc[corpus["label"] == 1, "attack_type"]) == {"jailbreak", "hijacking", "extraction", "generic"}
    assert corpus["text"].str.len().between(1, config.MAX_STORE_CHARS).all()


def test_no_exact_duplicates(corpus):
    from promptfirewall.build_dataset import dedup_key
    assert not corpus["text"].map(dedup_key).duplicated().any()


def test_groups_never_straddle_splits(corpus):
    assert corpus.groupby("group_id")["split"].nunique().max() == 1
    assert corpus.groupby("group_id")["label"].nunique().max() == 1


def test_split_proportions(corpus):
    share = corpus["split"].value_counts(normalize=True)
    for name, target in config.SPLIT_FRACTIONS.items():
        assert abs(share[name] - target) < 0.02
    per_split = corpus.groupby("split")["label"].mean()
    assert per_split.max() - per_split.min() < 0.02      # class balance is preserved


def test_external_sets_exist():
    import pandas as pd
    notinject = pd.read_csv(config.NOTINJECT_FILE)
    giskard = pd.read_csv(config.GISKARD_FILE)
    assert len(notinject) == 339 and (notinject["label"] == 0).all()
    assert len(giskard) == 35 and (giskard["label"] == 1).all()
