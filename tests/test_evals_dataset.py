"""Offline checks that the eval datasets are well formed."""
import json
from pathlib import Path

import pytest

EVALS_DIR = Path(__file__).resolve().parent.parent / "evals"


def _load(name: str):
    return json.loads((EVALS_DIR / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def golden():
    return _load("golden_dataset.json")


@pytest.fixture(scope="module")
def kb():
    return _load("fixtures/kb.json")


def test_golden_dataset_is_not_empty(golden):
    assert len(golden) >= 3


def test_golden_ids_are_unique(golden):
    ids = [item["id"] for item in golden]
    assert len(ids) == len(set(ids))


def test_every_question_has_text_and_ground_truth(golden):
    for item in golden:
        assert item["question"].strip()
        assert item.get("ground_truth", "").strip()


def test_expected_sources_exist_in_fixture_kb(golden, kb):
    sources = {document["source"] for document in kb}
    for item in golden:
        for source in item.get("expected_sources", []):
            assert source in sources, f"{source} missing from fixtures/kb.json"


def test_fixture_chunks_are_non_empty(kb):
    for document in kb:
        assert document["chunks"], f"{document['source']} has no chunks"
        assert all(chunk.strip() for chunk in document["chunks"])


def test_config_has_thresholds_and_weights():
    config = _load("config.json")
    assert config["thresholds"]
    assert config["weights"]
    assert config["settings"]["top_k"] > 0
