"""Automated tests for Module 1 (Text, Audio, Video, Image) using mocked Gemini responses."""

import json
import pytest
from fastapi.testclient import TestClient

from module_1_multimodal.main import app as m1_app
from module_1_multimodal.utils.gemini_client import get_gemini_client
from shared.authentication import create_access_token
from shared.schemas import UserRole


class FakeGeminiClient:
    def __init__(self, text_response="", multimodal_response=""):
        self._text_response = text_response
        self._multimodal_response = multimodal_response

    def generate_text(self, prompt: str, system_instruction: str = "") -> str:
        return self._text_response

    def generate_multimodal(self, prompt: str, file_bytes: bytes, mime_type: str) -> str:
        return self._multimodal_response


@pytest.fixture()
def student_headers():
    token, _, _ = create_access_token("usr_m1", "s@med.edu", "Test Student", UserRole.STUDENT)
    return {"Authorization": f"Bearer {token}"}


def test_module1_requires_jwt(mock_db):
    client = TestClient(m1_app)
    resp = client.post("/module1/text", json={"question": "Describe the human heart."})
    assert resp.status_code == 401


def test_module1_text_valid_json_and_fence_handling(mock_db, student_headers):
    payload = {
        "explanation": "The human heart is a four-chambered muscular organ located in the middle mediastinum.",
        "functions": ["Pumps oxygenated blood into systemic circulation", "Pumps deoxygenated blood to the lungs"],
        "relations": ["Flanked laterally by the lungs", "Rests on the central tendon of the diaphragm"],
        "clinical_note": "Coronary artery occlusion causes myocardial infarction.",
    }
    m1_app.dependency_overrides[get_gemini_client] = lambda: FakeGeminiClient(
        text_response=f"```json\n{json.dumps(payload)}\n```"
    )
    try:
        client = TestClient(m1_app)
        resp = client.post(
            "/module1/text",
            json={"question": "Explain the structure and function of the human heart."},
            headers=student_headers,
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["explanation"] == payload["explanation"]
        assert len(data["functions"]) == 2
        assert mock_db["viva_sessions"].count_documents({"modality": "text"}) == 1
    finally:
        m1_app.dependency_overrides.clear()


def test_module1_audio_evaluation_and_validation(mock_db, student_headers):
    payload = {
        "transcript": "The heart has four chambers and pumps blood to the body.",
        "accuracy_score": 82,
        "missing_points": ["Did not explain the mitral valve preventing backflow."],
        "terminology_errors": ["Said 'heart flap' instead of 'atrioventricular valve'."],
    }
    m1_app.dependency_overrides[get_gemini_client] = lambda: FakeGeminiClient(
        multimodal_response=json.dumps(payload)
    )
    try:
        client = TestClient(m1_app)
        resp = client.post(
            "/module1/audio",
            data={"question": "Explain the heart chambers and valves."},
            files={"file": ("answer.wav", b"RIFF1234WAVEfmt ", "audio/wav")},
            headers=student_headers,
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["accuracy_score"] == 82
        assert mock_db["viva_answers"].count_documents({}) == 1

        bad_ext = client.post(
            "/module1/audio",
            data={"question": "Explain the heart chambers."},
            files={"file": ("notes.txt", b"hello", "text/plain")},
            headers=student_headers,
        )
        assert bad_ext.status_code == 400
    finally:
        m1_app.dependency_overrides.clear()


def test_module1_video_and_timestamp_validation(mock_db, student_headers):
    valid_payload = {
        "summary": "Lecture covering the chambers, septa, and great vessels of the human heart.",
        "mcqs": [
            {
                "question": "Which structure separates the right and left atria?",
                "options": ["Interatrial septum", "Interventricular septum", "Aorta", "Pulmonary trunk"],
                "answer": "Interatrial septum",
                "timestamp": "00:02:15",
            }
        ],
    }
    m1_app.dependency_overrides[get_gemini_client] = lambda: FakeGeminiClient(
        multimodal_response=json.dumps(valid_payload)
    )
    try:
        client = TestClient(m1_app)
        resp = client.post(
            "/module1/video",
            data={"topic": "Cardiac Anatomy"},
            files={"file": ("heart.mp4", b"\x00\x00\x00\x18ftypmp42", "video/mp4")},
            headers=student_headers,
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["mcqs"][0]["timestamp"] == "00:02:15"
        assert mock_db["video_analyses"].count_documents({}) == 1
    finally:
        m1_app.dependency_overrides.clear()

    # Invalid timestamp must fail Pydantic validation with 502
    bad_payload = {
        "summary": "Lecture covering the heart chambers and valves.",
        "mcqs": [
            {
                "question": "Which valve guards the left AV orifice?",
                "options": ["Mitral", "Tricuspid"],
                "answer": "Mitral",
                "timestamp": "99:99",
            }
        ],
    }
    m1_app.dependency_overrides[get_gemini_client] = lambda: FakeGeminiClient(
        multimodal_response=json.dumps(bad_payload)
    )
    try:
        client = TestClient(m1_app)
        resp = client.post(
            "/module1/video",
            data={"topic": "Cardiac Anatomy"},
            files={"file": ("heart.mp4", b"\x00\x00\x00\x18ftypmp42", "video/mp4")},
            headers=student_headers,
        )
        assert resp.status_code == 502
    finally:
        m1_app.dependency_overrides.clear()


def test_module1_image_diagram_evaluation(mock_db, student_headers):
    payload = {
        "labels": [
            {"text": "Aorta", "correct": True, "expected": "Aorta"},
            {"text": "Pulmonary vein", "correct": False, "expected": "Pulmonary artery"},
        ],
        "overall_score": 80,
        "missing_labels": ["Superior vena cava"],
        "unreadable_labels": ["Faint label near apex"],
    }
    m1_app.dependency_overrides[get_gemini_client] = lambda: FakeGeminiClient(
        multimodal_response=json.dumps(payload)
    )
    try:
        client = TestClient(m1_app)
        resp = client.post(
            "/module1/image",
            data={"topic": "Heart Diagram", "expected_labels": "Aorta, Pulmonary artery, Superior vena cava"},
            files={"file": ("heart.png", b"\x89PNG\r\n\x1a\nfakeimg", "image/png")},
            headers=student_headers,
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["overall_score"] == 80
        assert len(data["labels"]) == 2
        assert mock_db["diagram_submissions"].count_documents({}) == 1
    finally:
        m1_app.dependency_overrides.clear()


def test_module1_malformed_gemini_json_returns_502(mock_db, student_headers):
    m1_app.dependency_overrides[get_gemini_client] = lambda: FakeGeminiClient(
        text_response="Not valid JSON at all."
    )
    try:
        client = TestClient(m1_app)
        resp = client.post(
            "/module1/text",
            json={"question": "Explain the brachial plexus."},
            headers=student_headers,
        )
        assert resp.status_code == 502
    finally:
        m1_app.dependency_overrides.clear()
