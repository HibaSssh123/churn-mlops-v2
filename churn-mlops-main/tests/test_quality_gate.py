from src.train import passes_quality_gate


def test_quality_gate_accepts_good_model():
    assert passes_quality_gate(0.75)


def test_quality_gate_rejects_weak_model():
    assert not passes_quality_gate(0.74)
