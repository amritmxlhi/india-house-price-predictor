from app import create_app


def test_index_renders(client):
    response = client.get("/")
    assert response.status_code == 200 and b"India house price predictor" in response.data
    assert b"Ludhiana" in response.data


def test_health(client):
    assert client.get("/health").get_json()["model_loaded"] is True


def test_metadata(client):
    data = client.get("/api/metadata").get_json()
    assert "Mumbai" in data["choices"]["city"] and data["model"]["name"]


def test_predict_ok(client, valid_payload):
    response = client.post("/api/predict", json=valid_payload)
    body = response.get_json()
    assert response.status_code == 200
    assert body["low"] <= body["price"] <= body["high"]


def test_predict_validation_error(client, valid_payload):
    response = client.post("/api/predict", json={**valid_payload, "area_sqft": -5})
    assert response.status_code == 422
    assert "area_sqft" in response.get_json()["fields"]


def test_predict_not_json(client):
    response = client.post("/api/predict", data="nope", content_type="text/plain")
    assert response.status_code == 422


def test_model_missing_returns_503(tmp_path, valid_payload):
    client = create_app(tmp_path / "none.joblib", tmp_path / "none.json").test_client()
    assert client.get("/health").status_code == 503
    assert client.post("/api/predict", json=valid_payload).status_code == 503
    assert client.get("/").status_code == 200
