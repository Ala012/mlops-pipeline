import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_train_then_serve(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file:{tmp_path / 'mlruns'}")
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "model.joblib"))

    from src import train as t
    t.ARTIFACTS = tmp_path
    df = t.prepare_data(tmp_path / "data.csv")
    _, metrics = t.train(df, n_estimators=30, max_depth=4)
    assert metrics["accuracy"] > 0.9

    from fastapi.testclient import TestClient

    from src import serve
    serve.MODEL_PATH = tmp_path / "model.joblib"
    with TestClient(serve.app) as client:
        sample = df.drop(columns="target").iloc[0].to_dict()
        r = client.post("/predict", json={"features": sample})
        assert r.status_code == 200
        assert r.json()["label"] in (0, 1)
        assert client.post("/predict", json={"features": {"x": 1.0}}).status_code == 422
        assert "model_predictions_total" in client.get("/metrics").text
    assert os.path.exists(tmp_path / "metrics.json")
