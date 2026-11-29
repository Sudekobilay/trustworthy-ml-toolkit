import pytest

from core_engine.ml_engine.abstention import (
    AbstentionPolicy,
    TrustStatus,
    selective_curve,
)

POLICY = AbstentionPolicy(abstain_margin=0.1, reliable_margin=0.3)


@pytest.mark.parametrize(
    ("probability", "expected"),
    [
        (0.95, TrustStatus.RELIABLE),
        (0.05, TrustStatus.RELIABLE),
        (0.8, TrustStatus.RELIABLE),
        (0.7, TrustStatus.UNCERTAIN),
        (0.35, TrustStatus.UNCERTAIN),
        (0.55, TrustStatus.ABSTAIN),
        (0.5, TrustStatus.ABSTAIN),
    ],
)
def test_decide(probability, expected):
    assert POLICY.decide(probability) is expected


def test_ood_overrides_confidence():
    assert POLICY.decide(0.99, ood_flagged=True) is TrustStatus.HUMAN_REVIEW


def test_invalid_policy_and_probability():
    with pytest.raises(ValueError):
        AbstentionPolicy(abstain_margin=0.3, reliable_margin=0.1)
    with pytest.raises(ValueError):
        AbstentionPolicy(abstain_margin=0.1, reliable_margin=0.6)
    with pytest.raises(ValueError):
        POLICY.decide(1.2)


def test_status_values_are_stable_strings():
    assert [s.value for s in TrustStatus] == [
        "reliable",
        "uncertain",
        "abstain",
        "human_review",
    ]


def test_selective_curve():
    probabilities = [0.9, 0.1, 0.6, 0.45]
    targets = [1, 0, 0, 1]
    zero, mid, high = selective_curve(probabilities, targets, [0.0, 0.2, 0.5])
    assert (zero.coverage, zero.accuracy) == (1.0, 0.5)
    assert (mid.coverage, mid.accuracy) == (0.5, 1.0)
    assert (high.coverage, high.accuracy) == (0.0, None)
