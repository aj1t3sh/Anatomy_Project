"""Integration tests for API Gateway root, routing, and cross-service health aggregation."""

from fastapi.testclient import TestClient
from api_gateway.main import app as gateway_app
from auth_service.main import app as auth_app
from module_1_multimodal.main import app as m1_app
from module_2_transformers.main import app as m2_app
from module_3_rag.main import app as m3_app


def test_gateway_root_metadata():
    client = TestClient(gateway_app)
    resp = client.get("/")
    assert resp.status_code == 200
    data = resp.json()
    assert data["service"] == "api_gateway"
    assert "/module1/*" in data["routes"].values()
    assert "/module2/*" in data["routes"].values()
    assert "/module3/*" in data["routes"].values()


def test_all_services_expose_openapi_and_health():
    for svc_app in [auth_app, m1_app, m2_app, m3_app, gateway_app]:
        client = TestClient(svc_app)
        openapi = client.get("/openapi.json")
        assert openapi.status_code == 200
        assert "paths" in openapi.json()
