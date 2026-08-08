from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app
from app.schemas.graph import GraphEdge, GraphNode, GraphNodeData, Position, ProjectGraph, ProjectMetadata
from app.services.codegen import generate_model_code
from app.services.graph_ir import project_to_ir
from app.services.shape_infer import infer_graph_shapes
from app.services.training import build_runtime_model
from app.services.validator import validate_graph
from app.tests.test_phase2_training import build_phase2_payload

client = TestClient(app)


def node(node_id: str, op: str, params: dict | None = None) -> GraphNode:
    return GraphNode(
        id=node_id,
        type=op,
        position=Position(x=0, y=0),
        data=GraphNodeData(label=op, params=params or {}),
    )


def build_residual_project(branch_channels: int = 4, duplicate_port: bool = False) -> ProjectGraph:
    nodes = [
        node("Input_1", "Input", {"inputShape": [1, 28, 28]}),
        node("Conv2d_1", "Conv2d", {"in_channels": 1, "out_channels": 4, "kernel_size": 3, "stride": 1, "padding": 1}),
        node("Conv2d_2", "Conv2d", {"in_channels": 4, "out_channels": branch_channels, "kernel_size": 3, "stride": 1, "padding": 1}),
        node("Add_1", "Add"),
        node("ReLU_1", "ReLU", {"inplace": False}),
        node("AdaptiveAvgPool2d_1", "AdaptiveAvgPool2d", {"output_size": 1}),
        node("Flatten_1", "Flatten", {"start_dim": 0, "end_dim": -1}),
        node("Linear_1", "Linear", {"in_features": 4, "out_features": 10, "bias": True}),
        node("Output_1", "Output"),
    ]
    second_port = "input-0" if duplicate_port else "input-1"
    edges = [
        GraphEdge(id="e1", source="Input_1", target="Conv2d_1", sourceHandle="output", targetHandle="input"),
        GraphEdge(id="e2", source="Conv2d_1", target="Conv2d_2", sourceHandle="output", targetHandle="input"),
        GraphEdge(id="e3", source="Conv2d_2", target="Add_1", sourceHandle="output", targetHandle="input-0"),
        GraphEdge(id="e4", source="Conv2d_1", target="Add_1", sourceHandle="output", targetHandle=second_port),
        GraphEdge(id="e5", source="Add_1", target="ReLU_1", sourceHandle="output", targetHandle="input"),
        GraphEdge(id="e6", source="ReLU_1", target="AdaptiveAvgPool2d_1", sourceHandle="output", targetHandle="input"),
        GraphEdge(id="e7", source="AdaptiveAvgPool2d_1", target="Flatten_1", sourceHandle="output", targetHandle="input"),
        GraphEdge(id="e8", source="Flatten_1", target="Linear_1", sourceHandle="output", targetHandle="input"),
        GraphEdge(id="e9", source="Linear_1", target="Output_1", sourceHandle="output", targetHandle="input"),
    ]
    return ProjectGraph(
        version="3.0.0",
        metadata=ProjectMetadata(name="Residual Test", createdAt="2026-01-01", updatedAt="2026-01-01"),
        nodes=nodes,
        edges=edges,
    )


def modularize_residual_project(project: ProjectGraph) -> ProjectGraph:
    concrete_by_id = {item.id: item for item in project.nodes}
    definition_nodes = []
    for local_id, concrete_id in (
        ("node_1", "Conv2d_2"),
        ("node_2", "Add_1"),
        ("node_3", "ReLU_1"),
    ):
        value = concrete_by_id[concrete_id].model_dump(by_alias=True)
        value["id"] = local_id
        definition_nodes.append(value)
    payload = project.model_dump(by_alias=True)
    payload["version"] = "3.1.0"
    payload["modules"] = {
        "version": "1.0.0",
        "definitions": [
            {
                "id": "BasicBlockDefinition",
                "name": "BasicBlock",
                "version": "1.0.0",
                "nodes": definition_nodes,
                "edges": [
                    {"id": "de1", "source": "node_1", "target": "node_2", "sourceHandle": "output", "targetHandle": "input-0"},
                    {"id": "de2", "source": "node_2", "target": "node_3", "sourceHandle": "output", "targetHandle": "input"},
                ],
                "inputBindings": [
                    {"nodeId": "node_1", "handle": "input"},
                    {"nodeId": "node_2", "handle": "input-1"},
                ],
                "outputBinding": {"nodeId": "node_3", "handle": "output"},
            }
        ],
        "instances": [
            {
                "id": "BasicBlockInstance_1",
                "definitionId": "BasicBlockDefinition",
                "seriesId": "BasicBlockSeries",
                "index": 0,
                "nodeIdsByLocalId": {
                    "node_1": "Conv2d_2",
                    "node_2": "Add_1",
                    "node_3": "ReLU_1",
                },
                "overrides": {"node_3": {"inplace": True}},
                "layout": {"x": 0, "y": 0, "width": 800, "height": 300},
            }
        ],
        "series": [
            {
                "id": "BasicBlockSeries",
                "label": "BasicBlock",
                "definitionId": "BasicBlockDefinition",
                "instanceIds": ["BasicBlockInstance_1"],
            }
        ],
        "groups": [],
    }
    return ProjectGraph.model_validate(payload)


def repeat_modular_residual_project(project: ProjectGraph) -> ProjectGraph:
    project = modularize_residual_project(project)
    source_nodes = {item.id: item for item in project.nodes}
    clones = []
    for source_id, target_id in (
        ("Conv2d_2", "Conv2d_3"),
        ("Add_1", "Add_2"),
        ("ReLU_1", "ReLU_2"),
    ):
        clone = source_nodes[source_id].model_copy(deep=True)
        clone.id = target_id
        clones.append(clone)
    project.nodes.extend(clones)
    project.edges = [edge for edge in project.edges if edge.id != "e6"]
    project.edges.extend(
        [
            GraphEdge(id="e10", source="ReLU_1", target="Conv2d_3", sourceHandle="output", targetHandle="input"),
            GraphEdge(id="e11", source="Conv2d_3", target="Add_2", sourceHandle="output", targetHandle="input-0"),
            GraphEdge(id="e12", source="ReLU_1", target="Add_2", sourceHandle="output", targetHandle="input-1"),
            GraphEdge(id="e13", source="Add_2", target="ReLU_2", sourceHandle="output", targetHandle="input"),
            GraphEdge(id="e14", source="ReLU_2", target="AdaptiveAvgPool2d_1", sourceHandle="output", targetHandle="input"),
        ]
    )
    instance = project.modules.instances[0].model_copy(deep=True)
    instance.id = "BasicBlockInstance_2"
    instance.index = 1
    instance.node_ids_by_local_id = {
        "node_1": "Conv2d_3",
        "node_2": "Add_2",
        "node_3": "ReLU_2",
    }
    instance.overrides = {}
    project.modules.instances.append(instance)
    project.modules.series[0].instance_ids.append(instance.id)
    return project


def test_residual_dag_infers_shapes_and_validates():
    ir_graph = project_to_ir(build_residual_project())

    global_errors, node_errors, _ = validate_graph(ir_graph)
    shapes = infer_graph_shapes(ir_graph)

    assert global_errors == []
    assert node_errors == {}
    assert shapes["Add_1"].input_shapes == [[4, 28, 28], [4, 28, 28]]
    assert shapes["Add_1"].output_shape == [4, 28, 28]
    assert shapes["Output_1"].output_shape == [10]


def test_residual_dag_codegen_and_runtime_forward():
    import torch

    ir_graph = project_to_ir(build_residual_project())
    code = generate_model_code(ir_graph)
    namespace: dict[str, object] = {}
    exec(compile(code, "generated_residual.py", "exec"), namespace)
    generated_model = namespace["Model"]()
    runtime_model = build_runtime_model(ir_graph)
    sample = torch.randn(2, 1, 28, 28)

    assert generated_model(sample).shape == (2, 10)
    assert runtime_model(sample).shape == (2, 10)
    assert " + " in code


def test_modular_basic_block_codegen_compiles_and_matches_expanded_runtime_shape():
    import torch

    project = modularize_residual_project(build_residual_project())
    ir_graph = project_to_ir(project)
    global_errors, node_errors, _ = validate_graph(ir_graph)
    code = generate_model_code(ir_graph)
    namespace: dict[str, object] = {}
    exec(compile(code, "generated_modular_residual.py", "exec"), namespace)
    sample = torch.randn(2, 1, 28, 28)

    assert global_errors == []
    assert node_errors == {}
    assert "class Module_BasicBlock" in code
    assert "nn.ModuleList" in code
    assert namespace["Model"]()(sample).shape == build_runtime_model(ir_graph)(sample).shape == (2, 10)


def test_module_validator_rejects_damaged_mapping():
    project = modularize_residual_project(build_residual_project())
    project.modules.instances[0].node_ids_by_local_id["node_1"] = "missing-node"

    global_errors, _, _ = validate_graph(project_to_ir(project))

    assert any("maps a missing node" in message for message in global_errors)


def test_module_view_state_round_trips_without_changing_runtime_semantics():
    project = modularize_residual_project(build_residual_project())
    baseline_ir = project_to_ir(project)
    baseline_code = generate_model_code(baseline_ir)
    payload = project.model_dump(by_alias=True)
    payload["version"] = "3.3.0"
    payload["modules"]["version"] = "1.2.0"
    payload["modules"]["view"] = {
        "version": "1.1.0",
        "level": "instance",
        "scopeId": "series:BasicBlockSeries",
        "focusedInstanceId": "BasicBlockInstance_1",
        "cursorByScope": {"series:BasicBlockSeries": 0},
        "expandedStageStackId": None,
        "expandedBlockStackId": "block-stack:BasicBlockInstance_1:BasicBlockInstance_2",
        "compactPositions": {
            "series:BasicBlockSeries": {"x": 480, "y": 120},
            "BasicBlockInstance_1": {"x": 520, "y": 180},
        },
    }

    restored = ProjectGraph.model_validate(payload)
    restored_ir = project_to_ir(restored)

    assert restored.modules.view.level == "instance"
    assert restored.model_dump(by_alias=True)["modules"]["view"]["scopeId"] == "series:BasicBlockSeries"
    assert restored.model_dump(by_alias=True)["modules"]["view"]["compactPositions"]["BasicBlockInstance_1"] == {
        "x": 520.0,
        "y": 180.0,
    }
    assert [node.model_dump() for node in restored_ir.nodes] == [node.model_dump() for node in baseline_ir.nodes]
    assert restored_ir.edges == baseline_ir.edges
    assert generate_model_code(restored_ir) == baseline_code


def test_module_validator_accepts_supported_container_versions_and_rejects_future_versions():
    base = modularize_residual_project(build_residual_project())
    for version in ("1.0.0", "1.1.0", "1.2.0"):
        payload = base.model_dump(by_alias=True)
        payload["modules"]["version"] = version
        errors, _, _ = validate_graph(project_to_ir(ProjectGraph.model_validate(payload)))
        assert not any("module metadata version" in message.lower() for message in errors)

    future_payload = base.model_dump(by_alias=True)
    future_payload["modules"]["version"] = "2.0.0"
    future_errors, _, _ = validate_graph(project_to_ir(ProjectGraph.model_validate(future_payload)))
    assert any("Unsupported module metadata version `2.0.0`" in message for message in future_errors)


def test_repeated_module_series_generates_module_list_and_checks_continuity():
    import torch

    project = repeat_modular_residual_project(build_residual_project())
    ir_graph = project_to_ir(project)
    global_errors, node_errors, _ = validate_graph(ir_graph)
    code = generate_model_code(ir_graph)
    namespace: dict[str, object] = {}
    exec(compile(code, "generated_repeated_residual.py", "exec"), namespace)

    assert global_errors == []
    assert node_errors == {}
    assert code.count("Module_BasicBlock_1(config=") == 2
    assert namespace["Model"]()(torch.randn(2, 1, 28, 28)).shape == (2, 10)

    project.edges = [edge for edge in project.edges if edge.id != "e10"]
    broken_errors, _, _ = validate_graph(project_to_ir(project))
    assert any("not continuously connected" in message for message in broken_errors)


def test_add_rejects_mismatched_shapes_and_duplicate_ports():
    mismatch_ir = project_to_ir(build_residual_project(branch_channels=5))
    duplicate_ir = project_to_ir(build_residual_project(duplicate_port=True))

    _, mismatch_errors, _ = validate_graph(mismatch_ir)
    _, duplicate_errors, _ = validate_graph(duplicate_ir)

    assert any("identical shapes" in message for message in mismatch_errors["Add_1"])
    assert any("input-0" in message and "input-1" in message for message in duplicate_errors["Add_1"])


def test_codegen_reports_each_shape_error_once():
    project = build_residual_project()
    first_conv = next(item for item in project.nodes if item.id == "Conv2d_1")
    first_conv.data.params["in_channels"] = 3

    response = client.post("/generate-code", json={"project": project.model_dump(by_alias=True)})
    errors = response.json()["errors"]

    assert response.status_code == 200
    assert errors.count("Conv2d expected 3 input channels but received 1.") == 1
    assert len(errors) == len(set(errors))


def test_concat_infers_channel_dimension():
    project = build_residual_project(branch_channels=5)
    concat = next(item for item in project.nodes if item.id == "Add_1")
    concat.type = "Concat"
    concat.data.label = "Concat"
    concat.data.params = {"dim": 0}
    linear = next(item for item in project.nodes if item.id == "Linear_1")
    linear.data.params["in_features"] = 9
    ir_graph = project_to_ir(project)

    global_errors, node_errors, _ = validate_graph(ir_graph)
    shapes = infer_graph_shapes(ir_graph)

    assert global_errors == []
    assert node_errors == {}
    assert shapes["Add_1"].output_shape == [9, 28, 28]

    import torch

    sample = torch.randn(2, 1, 28, 28)
    assert build_runtime_model(ir_graph)(sample).shape == (2, 10)


def test_concat_rejects_non_concat_dimension_mismatch():
    project = build_residual_project(branch_channels=5)
    concat = next(item for item in project.nodes if item.id == "Add_1")
    concat.type = "Concat"
    concat.data.label = "Concat"
    concat.data.params = {"dim": 0}
    branch = next(item for item in project.nodes if item.id == "Conv2d_2")
    branch.data.params["stride"] = 2

    _, node_errors, _ = validate_graph(project_to_ir(project))

    assert any("differ outside" in message for message in node_errors["Add_1"])


def test_validator_rejects_model_nodes_outside_input_output_path():
    project = build_residual_project()
    project.nodes.append(node("ReLU_disconnected", "ReLU", {"inplace": False}))

    _, node_errors, _ = validate_graph(project_to_ir(project))

    assert any("not reachable" in message for message in node_errors["ReLU_disconnected"])
    assert any("cannot reach" in message for message in node_errors["ReLU_disconnected"])


def test_extended_cnn_layers_codegen_and_runtime():
    import torch

    nodes = [
        node("Input_1", "Input", {"inputShape": [3, 16, 16]}),
        node("Conv2d_1", "Conv2d", {"in_channels": 3, "out_channels": 4, "kernel_size": 3, "stride": 1, "padding": 1, "dilation": 1, "groups": 1, "bias": False}),
        node("BatchNorm2d_1", "BatchNorm2d", {"num_features": 4, "eps": 1e-5, "momentum": 0.1, "affine": True, "track_running_stats": True}),
        node("LeakyReLU_1", "LeakyReLU", {"negative_slope": 0.01, "inplace": False}),
        node("AvgPool2d_1", "AvgPool2d", {"kernel_size": 2, "stride": 2, "padding": 0}),
        node("Dropout_1", "Dropout", {"p": 0.2, "inplace": False}),
        node("GELU_1", "GELU", {"approximate": "tanh"}),
        node("AdaptiveAvgPool2d_1", "AdaptiveAvgPool2d", {"output_size": 1}),
        node("Flatten_1", "Flatten", {"start_dim": 0, "end_dim": -1}),
        node("Linear_1", "Linear", {"in_features": 4, "out_features": 3, "bias": True}),
        node("Output_1", "Output"),
    ]
    edges = [
        GraphEdge(id=f"e{index}", source=source.id, target=target.id, sourceHandle="output", targetHandle="input")
        for index, (source, target) in enumerate(zip(nodes, nodes[1:]), start=1)
    ]
    project = ProjectGraph(
        version="3.0.0",
        metadata=ProjectMetadata(name="Extended Layers", createdAt="2026-01-01", updatedAt="2026-01-01"),
        nodes=nodes,
        edges=edges,
    )
    ir_graph = project_to_ir(project)
    global_errors, node_errors, _ = validate_graph(ir_graph)
    code = generate_model_code(ir_graph)
    namespace: dict[str, object] = {}
    exec(compile(code, "generated_layers.py", "exec"), namespace)
    sample = torch.randn(2, 3, 16, 16)

    assert global_errors == []
    assert node_errors == {}
    assert namespace["Model"]()(sample).shape == (2, 3)
    assert build_runtime_model(ir_graph)(sample).shape == (2, 3)


def test_training_endpoint_runs_small_residual_dag(monkeypatch, tmp_path):
    project = build_residual_project()
    payload = build_phase2_payload()
    training_nodes = [item for item in payload["project"]["nodes"] if item["type"] in {"Dataset", "DataLoader", "Loss", "Optimizer", "Metric", "Trainer"}]
    training_edges = [
        edge
        for edge in payload["project"]["edges"]
        if edge["source"].startswith(("Dataset", "DataLoader", "Loss", "Optimizer", "Metric"))
        or edge["target"].startswith("Trainer")
    ]
    project_payload = project.model_dump(by_alias=True)
    project_payload["nodes"].extend(training_nodes)
    project_payload["edges"].extend(training_edges)
    project_payload["edges"].append({"id": "e-output-loss", "source": "Output_1", "target": "Loss_1"})
    payload["project"] = project_payload
    runs_dir = tmp_path / "dag_training_runs"
    monkeypatch.setenv("VMB_TRAINING_RUNS_DIR", str(runs_dir))

    response = client.post("/run-training", json=payload)
    data = response.json()

    assert response.status_code == 200
    assert data["ok"] is True
    assert data["status"] == "completed"
    assert len(data["logs"]) == 1
