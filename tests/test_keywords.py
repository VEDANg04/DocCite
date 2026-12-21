from src.keywords import BM25, tokenize


def test_tokenize_drops_stopwords_and_matches_plural_and_past_forms():
    assert set(tokenize("Where are the vectors stored?")) == {"vector", "stor"} <= set(tokenize("FAISS stores vectors"))
    assert tokenize("How much overlap is used between chunks?") == ["overlap", "chunk"]


def test_bm25_scores_only_documents_that_share_a_keyword():
    bm25 = BM25(["FAISS stores vectors.", "Ollama is the default provider.", "Vectors and more vectors."])

    scores = bm25.scores("Where are the vectors stored?")

    assert scores[1] == 0.0
    assert scores[0] > 0 and scores[2] > 0


def test_bm25_rare_terms_weigh_more_than_common_ones():
    bm25 = BM25(["the project meeting", "the project owner", "the project budget review"])

    scores = bm25.scores("project budget")

    assert scores.index(max(scores)) == 2


def test_bm25_handles_an_empty_corpus():
    assert BM25([]).scores("anything") == []
