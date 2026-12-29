import json
from reproducibility import save_run_configuration


def test_save_run_configuration(tmp_path):
    path = save_run_configuration(
        {"correlation_threshold": 0.80},
        tmp_path,
        run_id="test_run",
        extra_metadata={"seed": 123},
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["configuration"]["correlation_threshold"] == 0.80
    assert payload["extra_metadata"]["seed"] == 123
    assert "python" in payload["environment"]
