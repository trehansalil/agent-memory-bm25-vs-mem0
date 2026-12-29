import numpy as np

from common import bootstrap_ci, hit_at_k, rrf, session_ranking, tokenize


def test_hit_at_k():
    assert hit_at_k(["a", "b", "c"], {"c"}, 2) == 0.0
    assert hit_at_k(["a", "b", "c"], {"c"}, 3) == 1.0
    assert hit_at_k([], {"c"}, 5) == 0.0


def test_session_ranking_dedupes_in_order():
    turns = [{"sid": "s1"}, {"sid": "s2"}, {"sid": "s1"}, {"sid": "s3"}]
    assert session_ranking([2, 1, 0, 3], turns) == ["s1", "s2", "s3"]


def test_rrf_prefers_items_ranked_high_in_both():
    out = rrf([[1, 2, 3], [2, 1, 4]])
    assert out[:2] in ([1, 2], [2, 1])
    assert set(out) == {1, 2, 3, 4}


def test_bootstrap_ci_brackets_mean_and_is_seeded():
    vals = [1.0] * 7 + [0.0] * 3
    m, lo, hi = bootstrap_ci(vals)
    assert abs(m - 0.7) < 1e-9 and lo < m < hi
    assert bootstrap_ci(vals) == (m, lo, hi)


def test_bootstrap_all_ones_has_zero_width():
    m, lo, hi = bootstrap_ci([1.0] * 5)
    assert (m, lo, hi) == (1.0, 1.0, 1.0)


def test_tokenize_drops_stopwords():
    assert tokenize("What is the name of my dog?") == ["name", "dog"]
