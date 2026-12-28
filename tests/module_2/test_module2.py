"""Automated tests for Module 2 dataset integrity, tokenizer, and all 3 trained transformers."""

import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from module_2_transformers.main import app as m2_app
from module_2_transformers.tokenizer.anatomy_tokenizer import AnatomyTokenizer
from shared.authentication import create_access_token
from shared.schemas import UserRole


@pytest.fixture()
def auth_headers():
    token, _, _ = create_access_token("usr_m2", "s@med.edu", "Student M2", UserRole.STUDENT)
    return {"Authorization": f"Bearer {token}"}


def test_dataset_splits_have_no_leakage():
    proc = Path("datasets/processed")
    assert (proc / "dataset_stats.json").exists()
    enc_tr = {r["question"] for r in json.loads((proc / "encoder_train.json").read_text())}
    enc_te = {r["question"] for r in json.loads((proc / "encoder_test.json").read_text())}
    assert not (enc_tr & enc_te)

    dec_tr = {r["context"] for r in json.loads((proc / "decoder_train.json").read_text())}
    dec_te = {r["context"] for r in json.loads((proc / "decoder_test.json").read_text())}
    assert not (dec_tr & dec_te)

    s2s_tr = {r["passage"] for r in json.loads((proc / "seq2seq_train.json").read_text())}
    s2s_te = {r["passage"] for r in json.loads((proc / "seq2seq_test.json").read_text())}
    assert not (s2s_tr & s2s_te)


def test_tokenizer_normalization_and_roundtrip():
    tok = AnatomyTokenizer().fit(["Explain the AV node and SA node in the heart."])
    ids = tok.encode("What is the SA node?", max_len=12, add_bos=True, add_eos=True, pad_to_max=True)
    assert len(ids) == 12
    decoded = tok.decode(ids)
    assert "sinoatrial" in decoded
    assert "node" in decoded


def test_module2_requires_jwt():
    client = TestClient(m2_app)
    resp = client.post("/module2/encoder/predict", json={"question": "Explain the mitral valve."})
    assert resp.status_code == 401


def test_module2_all_three_models_and_reports(auth_headers):
    client = TestClient(m2_app)

    models_resp = client.get("/module2/models", headers=auth_headers)
    assert models_resp.status_code == 200
    models = models_resp.json()["models"]
    assert len(models) == 3
    assert all(m["trained"] for m in models)

    enc_resp = client.post(
        "/module2/encoder/predict",
        json={"question": "Explain the function of the mitral valve in the heart."},
        headers=auth_headers,
    )
    assert enc_resp.status_code == 200, enc_resp.text
    assert enc_resp.json()["body_system"] == "Cardiovascular System"
    assert enc_resp.json()["difficulty"] in {"Basic", "Intermediate", "Advanced"}

    dec_resp = client.post(
        "/module2/decoder/generate",
        json={
            "prompt": "The student explained the function of the heart valves.",
            "temperature": 0.7,
            "top_k": 10,
            "top_p": 0.9,
            "max_new_tokens": 20,
            "seed": 42,
        },
        headers=auth_headers,
    )
    assert dec_resp.status_code == 200, dec_resp.text
    assert len(dec_resp.json()["generated_question"]) > 0

    s2s_resp = client.post(
        "/module2/encoder-decoder/summarize",
        json={
            "passage": (
                "The alveoli belong to the Respiratory System. They are surrounded by dense pulmonary capillary "
                "networks and provide a thin-walled surface area for passive diffusion of oxygen and carbon dioxide. "
                "Clinically, deficiency of surfactant causes alveolar collapse."
            )
        },
        headers=auth_headers,
    )
    assert s2s_resp.status_code == 200, s2s_resp.text
    assert "revision note" in s2s_resp.json()["revision_note"].lower()

    hist_resp = client.get("/module2/training/history", headers=auth_headers)
    assert hist_resp.status_code == 200
    assert set(hist_resp.json().keys()) == {"encoder", "decoder", "encoder_decoder"}

    eval_resp = client.get("/module2/evaluation", headers=auth_headers)
    assert eval_resp.status_code == 200
    assert "models" in eval_resp.json()
