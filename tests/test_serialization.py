"""
Serialization tests for the standardized Random Forest artifact (audit Phase 2).

Contract: artifacts are dicts {"schema_version", "rf", "vectorizer", "meta"};
loading rejects anything incomplete, with a clear error.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from train_rf import load_rf_artifact, save_rf_artifact

SEQS = ["ACGT" * 3 + s for s in ["A", "C", "G", "T"]] * 5  # 20 short sequences


def tiny_fit():
    vec = CountVectorizer(analyzer="char", ngram_range=(3, 3), lowercase=True,
                          dtype=np.float32)
    x = vec.fit_transform(SEQS).toarray()
    y = np.array([0, 1] * 10)
    rf = RandomForestClassifier(n_estimators=5, random_state=42).fit(x, y)
    return rf, vec, x, y


def test_artifact_roundtrip_predictions_identical(tmp_path):
    rf, vec, x, _ = tiny_fit()
    path = tmp_path / "rf.joblib"
    save_rf_artifact(path, rf, vec, {"n_train": len(SEQS), "seed": 42})

    blob = load_rf_artifact(path)
    assert blob["schema_version"] == 1
    assert blob["meta"]["n_train"] == len(SEQS)
    p_before = rf.predict_proba(x)
    p_after = blob["rf"].predict_proba(blob["vectorizer"].transform(SEQS).toarray())
    assert np.allclose(p_before, p_after)


def test_loader_rejects_incomplete_artifact(tmp_path):
    import joblib

    rf, vec, _, _ = tiny_fit()
    bare = tmp_path / "bare.joblib"
    joblib.dump(rf, bare)  # legacy bare-model format
    with pytest.raises(ValueError, match="standardized RF artifact"):
        load_rf_artifact(bare)

    empty = tmp_path / "empty.joblib"
    joblib.dump({"unrelated": 1}, empty)
    with pytest.raises(ValueError, match="standardized RF artifact"):
        load_rf_artifact(empty)


def test_missing_artifact_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_rf_artifact(tmp_path / "does_not_exist.joblib")
