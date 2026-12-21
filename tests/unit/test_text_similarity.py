"""Unit tests for the from-scratch TF-IDF / cosine similarity module (SENG 481 Week 6)."""

from __future__ import annotations

import math

import pytest

from models.source import AcademicPublicationRecord, SourceRecord
from tools.source_validator import SourceValidator
from tools.text_similarity import (
    TfidfVectorizer,
    best_match_scores,
    cosine_similarity,
    euclidean_distance,
    pairwise_near_duplicates,
    stem,
    tokenize,
)

pytestmark = pytest.mark.unit

# Worked example from the Week 6 slides ("Bag of Words" / "TF-IDF")
D1 = "the cat sat on the mat"
D2 = "the dog sat on the log"
D3 = "the cat chased the dog"


def test_tfidf_matches_lecture_worked_example() -> None:
    # Lecture setup: no stop-word removal or stemming, log10, unsmoothed idf, N = 3
    vectorizer = TfidfVectorizer(smooth_idf=False, remove_stop_words=False, use_stemming=False)
    vectorizer.fit([D1, D2, D3])
    v1 = vectorizer.transform(D1)

    assert vectorizer.idf["the"] == 0.0  # appears in every document
    assert vectorizer.idf["cat"] == pytest.approx(math.log10(3 / 2))  # 0.176
    assert vectorizer.idf["mat"] == pytest.approx(math.log10(3 / 1))  # 0.477
    assert "the" not in v1  # weight 0 is dropped from the sparse vector
    assert v1["cat"] == pytest.approx(1 / 6 * 0.176, abs=1e-3)  # 0.029
    assert v1["mat"] == pytest.approx(1 / 6 * 0.477, abs=1e-3)  # 0.080
    assert v1["mat"] > v1["cat"]  # rare word scores highest


def test_preprocessing_pipeline_tokenize_stopwords_stem() -> None:
    assert tokenize("The Batteries are CHARGING, quickly!") == ["battery", "charg", "quickly"]
    assert tokenize("İstanbul'da bataryalar ve hücreler") == ["istanbul", "bataryalar", "hücreler"]
    assert stem("process") == "process"
    assert stem("processes") == "process"
    assert stem("cats") == "cats"  # too short to stem safely
    # plural and verb forms of the same word reach the same base form
    assert stem("findings") == stem("finding") == "find"
    assert stem("cases") == "case"
    assert stem("analysis") == "analysis"


def test_cosine_vs_euclidean_for_documents_of_different_length() -> None:
    vectorizer = TfidfVectorizer(remove_stop_words=False, use_stemming=False)
    short = "solar panel efficiency"
    long = " ".join([short] * 10)
    other = "wind turbine blade fatigue"
    vectorizer.fit([short, long, other])
    v_short, v_long, v_other = (vectorizer.transform(t) for t in (short, long, other))

    # Same word proportions -> identical direction, cosine = 1 regardless of length
    assert cosine_similarity(v_short, v_long) == pytest.approx(1.0)
    assert cosine_similarity(v_short, v_other) == 0.0
    assert euclidean_distance(v_short, v_short) == 0.0
    assert cosine_similarity({}, v_short) == 0.0


def test_pairwise_near_duplicates_and_best_match() -> None:
    docs = {
        "WEB-001": "Solid-state battery pilot lines target 2027 for limited automotive production.",
        "WEB-002": "Solid-state battery pilot lines target 2027 for limited automotive production!",
        "WEB-003": "Hydrogen fuel cell trucks face refuelling infrastructure gaps.",
    }
    pairs = pairwise_near_duplicates(docs, threshold=0.9)
    assert [(a, b) for a, b, _ in pairs] == [("WEB-001", "WEB-002")]

    scores = best_match_scores(["battery production timeline", "quantum cryptography"], list(docs.values()))
    assert scores[0] > 0.1
    assert scores[1] == 0.0


def test_source_validator_reports_lexical_signals() -> None:
    web = [
        SourceRecord(source_id="WEB-001", title="Battery pilot lines", url="https://a.example.org/1",
                     retrieved_content="Solid-state battery pilot lines target 2027 production."),
        SourceRecord(source_id="WEB-002", title="Battery pilot lines", url="https://b.example.org/2",
                     retrieved_content="Solid-state battery pilot lines target 2027 production."),
    ]
    papers = [
        AcademicPublicationRecord(source_id="ACAD-001", paper_title="Electrolyte dendrites",
                                  paper_url="https://arxiv.org/abs/1", abstract="Dendrite growth in sulfide electrolytes.",
                                  authors=["A. Author"]),
    ]
    report = SourceValidator().validate(
        web, papers, subtopics=["Battery production timeline", "Recycling economics"]
    )

    assert [(a, b) for a, b, _ in report.near_duplicate_sources] == [("WEB-001", "WEB-002")]
    assert report.subtopic_coverage["Battery production timeline"] > 0.1
    assert report.lexically_uncovered_subtopics == ["Recycling economics"]
    assert report.is_valid is True  # lexical signals are warnings, not structural errors
