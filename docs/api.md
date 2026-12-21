# Prediction API

A small [FastAPI](https://fastapi.tiangolo.com/) service that loads the registry's `champion` model for protective stops and scores a window of robot readings. The code is in [`src/cobot/api/`](../src/cobot/api/).

## Run it

```bash
docker compose up -d --build     # MLflow on :5000, the API on :8000
```

The API needs a champion in the registry, so train once first (`uv run cobot-train --tracking-uri http://localhost:5000`, see [`mlflow.md`](mlflow.md)). Without one the service still starts, but `/health` and `/predict` answer `503` until a model exists and the container is restarted. Interactive docs are at http://localhost:8000/docs.

To run it without Docker, point it at the same server: `MLFLOW_TRACKING_URI=http://localhost:5000 uv run uvicorn cobot.api.main:app`.

## Endpoints

| Method | Path | Returns |
|---|---|---|
| `GET` | `/health` | `200` with the model name and version, or `503` if no model is loaded |
| `POST` | `/predict` | The stop probability for the **last** reading in the request |

### `POST /predict`

The request holds `readings`: consecutive samples at about 1 Hz, oldest first. Each reading has the 19 sensor fields named as in the cleaned dataset: `current_j0` to `current_j5` (A), `temperature_j0` to `temperature_j5` (°C), `speed_j0` to `speed_j5` (rad/s) and `tool_current` (A).

The rolling features need history (up to 15 s of windows, and 30 s for the heating rate), so **send at least 30 readings**. With fewer, the missing history is treated as zero and the score is less reliable.

```json
{
  "readings": [
    {"current_j0": -0.4, "current_j1": -2.1, "...": "...", "tool_current": 0.12}
  ]
}
```

Response:

```json
{
  "probability": 0.42,
  "alert": true,
  "threshold": 0.31,
  "model_version": "2"
}
```

- `probability` is the chance of a protective stop within the next 5 s (the horizon the model was trained for).
- `alert` is `probability >= threshold`.
- `threshold` is the F1-optimal cut-off found on the out-of-fold predictions during training. It is stored as an `alert_threshold` tag on the model version in the registry and read back with the model, so it always matches the version that is served.
- A malformed body (a missing sensor, an empty list) returns `422`.

Try it with the last 30 rows of the cleaned dataset:

```bash
uv run python - <<'EOF'
import json, urllib.request
import pandas as pd
from cobot.data import SENSORS

rows = pd.read_csv("data/processed/ur3_cobotops_clean.csv")[SENSORS].tail(30)
request = urllib.request.Request(
    "http://localhost:8000/predict",
    data=json.dumps({"readings": rows.to_dict("records")}).encode(),
    headers={"Content-Type": "application/json"},
)
print(urllib.request.urlopen(request).read().decode())
EOF
```

## Design notes

- **One object in, one object out.** The registered model is the whole pipeline (feature transformers and classifier), so the API does no feature engineering of its own and cannot drift from training.
- **Injectable model loader.** `create_app(loader)` takes the function that loads the model. Production uses `load_champion`; the tests pass a small model trained on random data, so they run without an MLflow server ([`tests/test_api.py`](../tests/test_api.py)).
- **Each request is one session.** The pipeline computes rolling features per recording session, and a request is treated as a single uninterrupted one.
- **Only protective stops are served.** Grip losses are too noisy to serve (see [`results.md`](results.md)).
- **Continuous integration.** [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs ruff and pytest and builds the API image on every push and pull request to `main` and `dev`.
