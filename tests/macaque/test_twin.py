import pytest
import torch

pytest.importorskip("dualneuron", reason="macaque environment (.venv-macaque) only")

from fu2026_letter_reply.macaque.twin import INPUT_SIZE, N_NEURONS, load_v1, well_predicted


def test_well_predicted_matches_fu_et_al():
    assert len(well_predicted()) == 252


def test_v1_forward():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_v1(device=device)
    with torch.no_grad():
        out = model(torch.zeros(2, 1, INPUT_SIZE, INPUT_SIZE, device=device))
    assert out.shape == (2, N_NEURONS)
    assert torch.isfinite(out).all()
