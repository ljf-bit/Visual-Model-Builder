import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from app.services import training as training_service
from app.services.training import compute_classification_metrics
from app.services.training_runs import get_training_run_summary

client = TestClient(app)


def build_phase2_payload(
    include_trainer: bool = True,
    flatten_start_dim: int = 0,
    linear_in_features: int = 3136,
    linear_out_features: int = 10,
    use_two_convs: bool = False,
) -> dict:
    nodes = [
        {
            "id": "Dataset_1",
            "type": "Dataset",
            "position": {"x": 0, "y": 0},
            "data": {
                "label": "Dataset",
                "params": {
                    "datasetName": "FakeData",
                    "trainSplit": True,
                    "imageSize": 28,
                    "numClasses": 10,
                },
            },
        },
        {
            "id": "DataLoader_1",
            "type": "DataLoader",
            "position": {"x": 150, "y": 0},
            "data": {
                "label": "DataLoader",
                "params": {
                    "batchSize": 32,
                    "shuffle": True,
                    "numWorkers": 0,
                },
            },
        },
        {
            "id": "Input_1",
            "type": "Input",
            "position": {"x": 300, "y": 0},
            "data": {"label": "Input", "params": {"inputShape": [1, 28, 28]}},
        },
        {
            "id": "Conv2d_1",
            "type": "Conv2d",
            "position": {"x": 450, "y": 0},
            "data": {
                "label": "Conv2d",
                "params": {
                    "in_channels": 1,
                    "out_channels": 16,
                    "kernel_size": 3,
                    "stride": 1,
                    "padding": 1,
                },
            },
        },
        {
            "id": "ReLU_1",
            "type": "ReLU",
            "position": {"x": 600, "y": 0},
            "data": {"label": "ReLU", "params": {"inplace": False}},
        },
        {
            "id": "MaxPool2d_1",
            "type": "MaxPool2d",
            "position": {"x": 750, "y": 0},
            "data": {
                "label": "MaxPool2d",
                "params": {"kernel_size": 2, "stride": 2, "padding": 0},
            },
        },
        {
            "id": "Flatten_1",
            "type": "Flatten",
            "position": {"x": 900, "y": 0},
            "data": {"label": "Flatten", "params": {"start_dim": flatten_start_dim, "end_dim": -1}},
        },
        {
            "id": "Linear_1",
            "type": "Linear",
            "position": {"x": 1050, "y": 0},
            "data": {
                "label": "Linear",
                "params": {"in_features": linear_in_features, "out_features": linear_out_features, "bias": True},
            },
        },
        {
            "id": "Output_1",
            "type": "Output",
            "position": {"x": 1200, "y": 0},
            "data": {"label": "Output", "params": {}},
        },
        {
            "id": "Loss_1",
            "type": "Loss",
            "position": {"x": 1350, "y": 0},
            "data": {"label": "Loss", "params": {"lossType": "CrossEntropyLoss"}},
        },
        {
            "id": "Optimizer_1",
            "type": "Optimizer",
            "position": {"x": 1350, "y": 150},
            "data": {
                "label": "Optimizer",
                "params": {
                    "optimizerType": "Adam",
                    "lr": 0.001,
                    "weightDecay": 0.0,
                    "momentum": 0.9,
                },
            },
        },
        {
            "id": "Metric_1",
            "type": "Metric",
            "position": {"x": 1350, "y": 300},
            "data": {"label": "Metric", "params": {"metricType": "Accuracy"}},
        },
    ]

    if use_two_convs:
        nodes[3]["data"]["params"]["padding"] = 0
        nodes.insert(
            4,
            {
                "id": "Conv2d_2",
                "type": "Conv2d",
                "position": {"x": 525, "y": 0},
                "data": {
                    "label": "Conv2d",
                    "params": {
                        "in_channels": 16,
                        "out_channels": 10,
                        "kernel_size": 3,
                        "stride": 1,
                        "padding": 0,
                    },
                },
            },
        )
        nodes = [node for node in nodes if node["id"] != "MaxPool2d_1"]

    if include_trainer:
        nodes.append(
            {
                "id": "Trainer_1",
                "type": "Trainer",
                "position": {"x": 1500, "y": 150},
                "data": {
                    "label": "Trainer",
                    "params": {
                        "epochs": 1,
                        "device": "cpu",
                        "logInterval": 1,
                        "validateEveryEpoch": False,
                    },
                },
            }
        )

    if use_two_convs:
        edges = [
            {"id": "e1", "source": "Dataset_1", "target": "DataLoader_1"},
            {"id": "e2", "source": "DataLoader_1", "target": "Input_1"},
            {"id": "e3", "source": "Input_1", "target": "Conv2d_1"},
            {"id": "e4", "source": "Conv2d_1", "target": "Conv2d_2"},
            {"id": "e5", "source": "Conv2d_2", "target": "ReLU_1"},
            {"id": "e6", "source": "ReLU_1", "target": "Flatten_1"},
            {"id": "e7", "source": "Flatten_1", "target": "Linear_1"},
            {"id": "e8", "source": "Linear_1", "target": "Output_1"},
            {"id": "e9", "source": "Output_1", "target": "Loss_1"},
        ]
    else:
        edges = [
            {"id": "e1", "source": "Dataset_1", "target": "DataLoader_1"},
            {"id": "e2", "source": "DataLoader_1", "target": "Input_1"},
            {"id": "e3", "source": "Input_1", "target": "Conv2d_1"},
            {"id": "e4", "source": "Conv2d_1", "target": "ReLU_1"},
            {"id": "e5", "source": "ReLU_1", "target": "MaxPool2d_1"},
            {"id": "e6", "source": "MaxPool2d_1", "target": "Flatten_1"},
            {"id": "e7", "source": "Flatten_1", "target": "Linear_1"},
            {"id": "e8", "source": "Linear_1", "target": "Output_1"},
            {"id": "e9", "source": "Output_1", "target": "Loss_1"},
        ]

    if include_trainer:
        edges.extend(
            [
                {"id": "e10", "source": "Loss_1", "target": "Trainer_1"},
                {"id": "e11", "source": "Optimizer_1", "target": "Trainer_1"},
                {"id": "e12", "source": "Metric_1", "target": "Trainer_1"},
            ]
        )

    return {
        "project": {
            "version": "2.0.0",
            "metadata": {
                "name": "Phase 2 Training Example",
                "createdAt": "2026-04-03T00:00:00Z",
                "updatedAt": "2026-04-03T00:00:00Z",
            },
            "nodes": nodes,
            "edges": edges,
        }
    }


def test_validate_training_graph_accepts_minimal_phase2_pipeline():
    response = client.post("/validate-training-graph", json=build_phase2_payload())

    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is True
    assert data["globalErrors"] == []


def test_generate_training_code_contains_training_sections():
    response = client.post("/generate-training-code", json=build_phase2_payload())

    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is True
    assert "DataLoader" in data["code"]
    assert "def train()" in data["code"]
    assert "CrossEntropyLoss" in data["code"]


def test_generate_model_code_still_works_when_training_nodes_exist():
    response = client.post("/generate-code", json=build_phase2_payload())

    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is True
    assert "class Model(nn.Module):" in data["code"]
    assert "def train()" not in data["code"]


def test_generate_model_code_shifts_flatten_start_dim_for_batched_runtime():
    response = client.post(
        "/generate-code",
        json=build_phase2_payload(
            flatten_start_dim=1,
            linear_in_features=576,
            linear_out_features=1,
            use_two_convs=True,
        ),
    )

    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is True
    assert "nn.Flatten(start_dim=2, end_dim=-1)" in data["code"]


def test_inspect_builtin_mnist_reports_runtime_validation_split():
    response = client.post(
        "/inspect-dataset",
        json={
            "config": {
                "datasetMode": "builtin",
                "datasetName": "MNIST",
                "imageSize": 28,
                "colorMode": "grayscale",
                "numClasses": 10,
                "taskType": "classification",
            }
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["sampleCount"] == 256
    assert data["splits"] == {"train": 205, "val": 51, "test": 0}
    assert data["numClasses"] == 10


def test_run_training_returns_epoch_metrics(monkeypatch):
    runs_dir = Path(__file__).resolve().parents[2] / ".test_training_runs" / "epoch_metrics"
    runs_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("VMB_TRAINING_RUNS_DIR", str(runs_dir))
    response = client.post("/run-training", json=build_phase2_payload())

    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is True
    assert data["status"] == "completed"
    assert len(data["logs"]) == 1
    assert data["logs"][0]["loss"] >= 0
    assert data["logs"][0]["accuracy"] is not None
    assert data["diagnostics"]["ok"] is True
    assert "summary" in data["diagnostics"]
    assert "trendSummary" in data["insights"]
    assert data["evaluation"]["seed"] == 42
    assert data["evaluation"]["configHash"]
    assert data["evaluation"]["confusionMatrix"]
    assert data["evaluation"]["classMetrics"]
    assert data["evaluation"]["finalValidation"]["loss"] is not None
    assert data["trainingMetadata"]["projectName"] == "Phase 2 Training Example"
    assert data["trainingMetadata"]["runId"]
    assert data["trainingMetadata"]["datasetUsed"] == "FakeData"
    assert Path(data["trainingMetadata"]["weightsPath"]).exists()
    assert Path(data["trainingMetadata"]["logsPath"]).exists()
    assert Path(data["trainingMetadata"]["summaryPath"]).exists()
    summary_payload = json.loads(Path(data["trainingMetadata"]["summaryPath"]).read_text(encoding="utf-8"))
    assert summary_payload["diagnostics"]["summary"]
    assert summary_payload["insights"]["qualitySummary"]
    assert summary_payload["evaluation"]["macroF1"] is not None
    assert summary_payload["normalizedConfig"]["trainer"]["seed"] == 42
    assert summary_payload["projectSnapshot"]["metadata"]["name"] == "Phase 2 Training Example"
    assert summary_payload["runtimeEnvironment"]["pythonVersion"]


def test_run_training_stops_when_mnist_is_unavailable_instead_of_using_fakedata(monkeypatch):
    original_loader = training_service._load_torch_runtime
    download_flags: list[bool | None] = []

    def fake_loader():
        torch, nn, DataLoader, Subset, datasets, transforms = original_loader()

        class DatasetProxy:
            FakeData = datasets.FakeData
            ImageFolder = datasets.ImageFolder

            def MNIST(self, *args, **kwargs):
                download_flags.append(kwargs.get("download"))
                raise RuntimeError("simulated missing MNIST")

        return torch, nn, DataLoader, Subset, DatasetProxy(), transforms

    monkeypatch.setattr(training_service, "_load_torch_runtime", fake_loader)
    payload = build_phase2_payload()
    payload["project"]["nodes"][0]["data"]["params"]["datasetName"] = "MNIST"

    response = client.post("/run-training", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is False
    assert data["status"] == "runtime_unavailable"
    assert data["logs"] == []
    assert data["trainingMetadata"] is None
    assert download_flags == [True]
    assert any("MNIST could not be loaded" in message for message in data["errors"])
    assert any("FakeData" in message for message in data["errors"])


def test_run_training_accepts_sample_relative_flatten_dimensions(monkeypatch):
    runs_dir = Path(__file__).resolve().parents[2] / ".test_training_runs" / "sample_relative_flatten"
    runs_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("VMB_TRAINING_RUNS_DIR", str(runs_dir))
    response = client.post(
        "/run-training",
        json=build_phase2_payload(
            flatten_start_dim=1,
            linear_in_features=576,
            linear_out_features=1,
            use_two_convs=True,
        ),
    )

    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is True
    assert data["status"] == "completed"
    assert len(data["logs"]) == 1
    assert data["logs"][0]["loss"] >= 0
    assert Path(data["trainingMetadata"]["weightsPath"]).exists()


def test_validate_training_graph_reports_missing_trainer():
    response = client.post("/validate-training-graph", json=build_phase2_payload(include_trainer=False))

    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is False
    assert any("Trainer" in message for message in data["globalErrors"])


def test_diagnose_training_graph_returns_teaching_oriented_summary():
    response = client.post("/diagnose-training-graph", json=build_phase2_payload())

    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is True
    assert "summary" in data
    assert "warnings" in data
    assert "suggestions" in data
    assert data["graphStats"]["hasTrainer"] is True
    assert data["modelStats"]["parameterCount"] > 0
    assert data["trainingStats"]["datasetName"] == "FakeData"
    assert any("epoch" in message.lower() for message in data["warnings"])


def test_diagnose_training_graph_flags_output_class_mismatch():
    response = client.post(
        "/diagnose-training-graph",
        json=build_phase2_payload(linear_out_features=1),
    )

    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is False
    assert any("classes" in message.lower() for message in data["errors"])
    assert any("Linear" in message or "out_features" in message for message in data["suggestions"])


def test_diagnose_training_graph_respects_flatten_runtime_class_normalization():
    response = client.post(
        "/diagnose-training-graph",
        json=build_phase2_payload(
            flatten_start_dim=1,
            linear_in_features=576,
            linear_out_features=1,
            use_two_convs=True,
        ),
    )

    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is True
    assert data["modelStats"]["outputClasses"] == 10
    assert not any("predicts 1 classes" in message for message in data["errors"])


def test_run_training_blocks_when_diagnostics_fail():
    response = client.post(
        "/run-training",
        json=build_phase2_payload(linear_out_features=1),
    )

    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is False
    assert data["status"] == "diagnostics_failed"
    assert data["logs"] == []
    assert data["trainingMetadata"] is None
    assert data["diagnostics"]["ok"] is False
    assert data["insights"]["failureExplanation"]


def wait_for_training_job(job_id: str) -> dict:
    data = {}
    for _ in range(80):
        response = client.get(f"/training-jobs/{job_id}")
        assert response.status_code == 200
        data = response.json()
        if data["status"] in {"completed", "failed", "cancelled"}:
            return data
        time.sleep(0.1)
    return data


def test_training_job_lifecycle_completes(monkeypatch):
    runs_dir = Path(__file__).resolve().parents[2] / ".test_training_runs" / "job_lifecycle"
    runs_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("VMB_TRAINING_RUNS_DIR", str(runs_dir))

    create_response = client.post("/training-jobs", json=build_phase2_payload())

    assert create_response.status_code == 200
    created = create_response.json()
    assert created["jobId"]
    assert created["status"] in {"queued", "running"}
    assert created["diagnostics"]["ok"] is True

    data = wait_for_training_job(created["jobId"])
    assert data["status"] == "completed"
    assert data["ok"] is True
    assert data["progress"] == 1.0
    assert len(data["logs"]) == 1
    assert data["evaluation"]["macroF1"] is not None
    assert data["trainingMetadata"]["projectName"] == "Phase 2 Training Example"
    assert Path(data["trainingMetadata"]["weightsPath"]).exists()


def test_compute_classification_metrics_reports_macro_and_confusion_matrix():
    metrics = compute_classification_metrics(
        predictions=[0, 1, 1, 1],
        labels=[0, 0, 1, 1],
        num_classes=2,
        class_names=["negative", "positive"],
    )

    assert metrics["accuracy"] == 0.75
    assert metrics["confusionMatrix"] == [[1, 1], [0, 2]]
    assert metrics["classMetrics"][0]["className"] == "negative"
    assert metrics["macroF1"] > 0
    assert metrics["weightedF1"] > 0


def test_training_runs_api_lists_and_loads_persisted_runs(monkeypatch):
    runs_dir = Path(__file__).resolve().parents[2] / ".test_training_runs" / "run_history"
    runs_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("VMB_TRAINING_RUNS_DIR", str(runs_dir))

    run_response = client.post("/run-training", json=build_phase2_payload())
    assert run_response.status_code == 200
    run_data = run_response.json()
    run_id = run_data["trainingMetadata"]["runId"]

    list_response = client.get("/training-runs")
    assert list_response.status_code == 200
    list_data = list_response.json()
    assert list_data["ok"] is True
    assert any(record["runId"] == run_id for record in list_data["runs"])
    assert list_data["runs"][0]["macroF1"] is not None

    detail_response = client.get(f"/training-runs/{run_id}")
    assert detail_response.status_code == 200
    detail_data = detail_response.json()
    assert detail_data["runId"] == run_id
    assert detail_data["summary"]["evaluation"]["configHash"]


def test_training_run_detail_rejects_parent_directory_traversal(tmp_path, monkeypatch):
    runs_dir = tmp_path / "training_runs"
    runs_dir.mkdir()
    (tmp_path / "training_summary.json").write_text('{"secret": true}', encoding="utf-8")
    monkeypatch.setenv("VMB_TRAINING_RUNS_DIR", str(runs_dir))

    assert get_training_run_summary("..") is None


def test_training_job_fails_when_diagnostics_fail():
    response = client.post("/training-jobs", json=build_phase2_payload(linear_out_features=1))

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "failed"
    assert data["ok"] is False
    assert data["logs"] == []
    assert data["diagnostics"]["ok"] is False
    assert data["insights"]["failureExplanation"]


def test_training_job_cancel_request_is_recorded():
    payload = build_phase2_payload()
    payload["project"]["nodes"][-1]["data"]["params"]["epochs"] = 5
    create_response = client.post("/training-jobs", json=payload)

    assert create_response.status_code == 200
    job_id = create_response.json()["jobId"]

    cancel_response = client.post(f"/training-jobs/{job_id}/cancel")

    assert cancel_response.status_code == 200
    data = cancel_response.json()
    assert data["cancelRequested"] is True or data["status"] == "cancelled"
