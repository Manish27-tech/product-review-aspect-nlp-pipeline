"""FastAPI aspect endpoints."""

from __future__ import annotations

from src.config import ASPECT_CODES

REVIEW_TEXT = (
    "The package arrived two days late, but the fabric feels sturdy and the stitching "
    "is solid. I requested a return because the support agent could not fix the delivery "
    "issue."
)


def test_health_reports_model(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model"] == "logistic_regression"


def test_aspects_endpoint_lists_five_aspects(client):
    payload = client.get("/api/aspects").json()
    assert len(payload["aspects"]) == 5
    assert payload["aspects"]["shipping"] == "Shipping"
    assert payload["aspects"]["service"] == "Customer Service"


def test_model_endpoint_returns_metadata(client):
    payload = client.get("/api/model").json()
    for key in (
        "best_model",
        "metrics",
        "group_importance",
        "feature_importance",
        "examples",
        "aspects",
    ):
        assert key in payload
    assert payload["metrics"]["accuracy"] > 0


def test_examples_endpoint_returns_reference_reviews(client):
    payload = client.get("/api/examples").json()
    assert len(payload["examples"]) >= 5
    assert all("profile" in example for example in payload["examples"])


def test_predict_endpoint_returns_aspect(client):
    response = client.post("/api/predict", json={"text": REVIEW_TEXT})
    assert response.status_code == 200
    payload = response.json()
    assert payload["code"] in ASPECT_CODES
    assert payload["aspect"]
    assert 0.0 <= payload["confidence"] <= 1.0
    assert isinstance(payload["probabilities"], dict)
    assert isinstance(payload["profile_flags"], list)
    assert isinstance(payload["top_tokens"], list)
    assert payload["review_stats"]["word_count"] > 0


def test_batch_endpoint_scores_multiple_reviews(client):
    response = client.post(
        "/api/predict/batch",
        json={
            "texts": [
                {
                    "text": "The package arrived late and the courier left the box at the depot. "
                    "Tracking the shipment was frustrating."
                },
                {
                    "text": "The listed price was higher than expected, and an extra fee appeared "
                    "at checkout. I waited for a discount before buying."
                },
            ]
        },
    )
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 2


def test_predict_rejects_blank_text(client):
    assert client.post("/api/predict", json={"text": ""}).status_code == 422


def test_predict_rejects_missing_text(client):
    assert client.post("/api/predict", json={}).status_code == 422


def test_batch_rejects_empty_list(client):
    assert client.post("/api/predict/batch", json={"texts": []}).status_code == 422


def test_index_serves_interface(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Review / Lens" in response.text
