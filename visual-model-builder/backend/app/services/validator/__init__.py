"""Validation rules for model graphs and training graphs."""

from app.services.dataset_inspection import inspect_dataset_config, normalize_dataset_params
from app.services.graph_ir import IRGraph, topological_sort
from app.services.training import (
    get_input_shape,
    get_node_map,
    get_nodes_by_op,
    get_num_classes,
    resolve_training_components,
)

SUPPORTED_METRICS = {"Accuracy", "Precision", "Recall", "F1", "AllClassificationMetrics"}
SUPPORTED_MODULE_METADATA_VERSIONS = {"1.0.0", "1.1.0", "1.2.0"}


def _append_unique(items: list[str], message: str) -> None:
    if message and message not in items:
        items.append(message)


def _add_node_error(node_errors: dict[str, list[str]], node_id: str, message: str) -> None:
    bucket = node_errors.setdefault(node_id, [])
    if message not in bucket:
        bucket.append(message)


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and value > 0


def _is_non_negative_int(value: object) -> bool:
    return isinstance(value, int) and value >= 0


def _is_positive_number(value: object) -> bool:
    return isinstance(value, (int, float)) and float(value) > 0


def _validate_module_metadata(ir_graph: IRGraph, global_errors: list[str]) -> None:
    modules = ir_graph.modules
    if not modules:
        return

    definitions = modules.get("definitions")
    instances = modules.get("instances")
    series_items = modules.get("series")
    groups = modules.get("groups")
    module_version = modules.get("version")
    if module_version not in SUPPORTED_MODULE_METADATA_VERSIONS:
        _append_unique(
            global_errors,
            f"Unsupported module metadata version `{module_version}`; expected one of "
            f"{', '.join(sorted(SUPPORTED_MODULE_METADATA_VERSIONS))}.",
        )
        return
    if (
        not isinstance(definitions, list)
        or not isinstance(instances, list)
        or not isinstance(series_items, list)
        or not isinstance(groups, list)
    ):
        _append_unique(global_errors, "Module metadata is malformed.")
        return

    def_by_id = {str(item.get("id")): item for item in definitions if isinstance(item, dict)}
    instance_by_id = {str(item.get("id")): item for item in instances if isinstance(item, dict)}
    series_by_id = {str(item.get("id")): item for item in series_items if isinstance(item, dict)}
    concrete_node_map = {node.node_id: node for node in ir_graph.nodes}
    concrete_edges = {
        (
            edge.get("source"),
            edge.get("target"),
            edge.get("sourceHandle") or "output",
            edge.get("targetHandle") or "input",
        )
        for edge in ir_graph.edges
    }

    for label, raw_items, indexed in (
        ("definition", definitions, def_by_id),
        ("instance", instances, instance_by_id),
        ("series", series_items, series_by_id),
    ):
        if len(indexed) != len(raw_items):
            _append_unique(global_errors, f"Module metadata contains duplicate or invalid {label} IDs.")

    owned_concrete_ids: set[str] = set()
    for instance_id, instance in instance_by_id.items():
        definition_id = instance.get("definitionId")
        series_id = instance.get("seriesId")
        definition = def_by_id.get(str(definition_id))
        series = series_by_id.get(str(series_id))
        mapping = instance.get("nodeIdsByLocalId")
        if definition is None or series is None or not isinstance(mapping, dict):
            _append_unique(global_errors, f"Module instance `{instance_id}` references incomplete metadata.")
            continue
        local_nodes = definition.get("nodes")
        if not isinstance(local_nodes, list):
            _append_unique(global_errors, f"Module definition `{definition_id}` has invalid nodes.")
            continue
        local_by_id = {
            str(node.get("id")): node
            for node in local_nodes
            if isinstance(node, dict) and isinstance(node.get("id"), str)
        }
        if set(mapping) != set(local_by_id):
            _append_unique(global_errors, f"Module instance `{instance_id}` does not map every definition node exactly once.")
        for local_id, concrete_id in mapping.items():
            concrete_id = str(concrete_id)
            concrete = concrete_node_map.get(concrete_id)
            local_node = local_by_id.get(str(local_id))
            if concrete is None or local_node is None:
                _append_unique(global_errors, f"Module instance `{instance_id}` maps a missing node.")
                continue
            if concrete_id in owned_concrete_ids:
                _append_unique(global_errors, f"Expanded node `{concrete_id}` belongs to more than one module instance.")
            owned_concrete_ids.add(concrete_id)
            if concrete.op != local_node.get("type"):
                _append_unique(
                    global_errors,
                    f"Module instance `{instance_id}` node `{concrete_id}` does not match its definition type.",
                )
        for local_edge in definition.get("edges", []):
            if not isinstance(local_edge, dict):
                continue
            concrete_edge = (
                mapping.get(str(local_edge.get("source"))),
                mapping.get(str(local_edge.get("target"))),
                local_edge.get("sourceHandle") or "output",
                local_edge.get("targetHandle") or "input",
            )
            if concrete_edge not in concrete_edges:
                _append_unique(global_errors, f"Module instance `{instance_id}` is missing an internal expanded edge.")

    for series_id, series in series_by_id.items():
        definition_id = str(series.get("definitionId"))
        instance_ids = series.get("instanceIds")
        definition = def_by_id.get(definition_id)
        if definition is None or not isinstance(instance_ids, list) or not instance_ids:
            _append_unique(global_errors, f"Module series `{series_id}` is incomplete.")
            continue
        ordered_instances = []
        for index, raw_instance_id in enumerate(instance_ids):
            instance = instance_by_id.get(str(raw_instance_id))
            if (
                instance is None
                or instance.get("seriesId") != series_id
                or instance.get("definitionId") != definition_id
                or instance.get("index") != index
            ):
                _append_unique(global_errors, f"Module series `{series_id}` has a broken instance order.")
                continue
            ordered_instances.append(instance)

        output_binding = definition.get("outputBinding")
        input_bindings = definition.get("inputBindings")
        if not isinstance(output_binding, dict) or not isinstance(input_bindings, list):
            _append_unique(global_errors, f"Module definition `{definition_id}` has invalid boundary bindings.")
            continue
        for previous, current in zip(ordered_instances, ordered_instances[1:]):
            previous_mapping = previous.get("nodeIdsByLocalId", {})
            current_mapping = current.get("nodeIdsByLocalId", {})
            source = previous_mapping.get(str(output_binding.get("nodeId")))
            for binding in input_bindings:
                if not isinstance(binding, dict):
                    continue
                expected = (
                    source,
                    current_mapping.get(str(binding.get("nodeId"))),
                    output_binding.get("handle") or "output",
                    binding.get("handle") or "input",
                )
                if expected not in concrete_edges:
                    _append_unique(global_errors, f"Module series `{series_id}` is not continuously connected.")

    for group in groups:
        if not isinstance(group, dict) or any(str(value) not in series_by_id for value in group.get("seriesIds", [])):
            _append_unique(global_errors, "A module group references a missing series.")


def _validate_model_params(node, node_errors: dict[str, list[str]]) -> None:
    params = node.params

    if node.op == "Input":
        input_shape = params.get("inputShape")
        if not isinstance(input_shape, list) or len(input_shape) != 3 or not all(_is_positive_int(v) for v in input_shape):
            _add_node_error(node_errors, node.node_id, "Input requires inputShape as [C, H, W] with positive integers.")
    elif node.op == "Conv2d":
        defaults = {"dilation": 1, "groups": 1}
        for key in ("in_channels", "out_channels", "kernel_size", "stride", "dilation", "groups"):
            if not _is_positive_int(params.get(key, defaults.get(key))):
                _add_node_error(node_errors, node.node_id, f"Conv2d parameter `{key}` must be a positive integer.")
        if not _is_non_negative_int(params.get("padding")):
            _add_node_error(node_errors, node.node_id, "Conv2d parameter `padding` must be a non-negative integer.")
        groups = params.get("groups", 1)
        in_channels = params.get("in_channels")
        out_channels = params.get("out_channels")
        if _is_positive_int(groups) and _is_positive_int(in_channels) and in_channels % groups != 0:
            _add_node_error(node_errors, node.node_id, "Conv2d in_channels must be divisible by groups.")
        if _is_positive_int(groups) and _is_positive_int(out_channels) and out_channels % groups != 0:
            _add_node_error(node_errors, node.node_id, "Conv2d out_channels must be divisible by groups.")
    elif node.op in {"MaxPool2d", "AvgPool2d"}:
        for key in ("kernel_size", "stride"):
            if not _is_positive_int(params.get(key)):
                _add_node_error(node_errors, node.node_id, f"{node.op} parameter `{key}` must be a positive integer.")
        if not _is_non_negative_int(params.get("padding")):
            _add_node_error(node_errors, node.node_id, f"{node.op} parameter `padding` must be a non-negative integer.")
    elif node.op == "AdaptiveAvgPool2d":
        if not _is_positive_int(params.get("output_size")):
            _add_node_error(node_errors, node.node_id, "AdaptiveAvgPool2d output_size must be a positive integer.")
    elif node.op == "BatchNorm2d":
        if not _is_positive_int(params.get("num_features")):
            _add_node_error(node_errors, node.node_id, "BatchNorm2d num_features must be a positive integer.")
        if not _is_positive_number(params.get("eps")):
            _add_node_error(node_errors, node.node_id, "BatchNorm2d eps must be greater than 0.")
        momentum = params.get("momentum")
        if not isinstance(momentum, (int, float)) or not 0 <= float(momentum) <= 1:
            _add_node_error(node_errors, node.node_id, "BatchNorm2d momentum must be between 0 and 1.")
    elif node.op == "Dropout":
        probability = params.get("p")
        if not isinstance(probability, (int, float)) or not 0 <= float(probability) < 1:
            _add_node_error(node_errors, node.node_id, "Dropout p must be in [0, 1).")
    elif node.op == "LeakyReLU":
        if not isinstance(params.get("negative_slope"), (int, float)) or float(params["negative_slope"]) < 0:
            _add_node_error(node_errors, node.node_id, "LeakyReLU negative_slope must be zero or greater.")
    elif node.op == "GELU":
        if params.get("approximate") not in {"none", "tanh"}:
            _add_node_error(node_errors, node.node_id, "GELU approximate must be `none` or `tanh`.")
    elif node.op == "Concat":
        if not isinstance(params.get("dim"), int):
            _add_node_error(node_errors, node.node_id, "Concat dim must be an integer.")
    elif node.op == "Flatten":
        for key in ("start_dim", "end_dim"):
            if not isinstance(params.get(key), int):
                _add_node_error(node_errors, node.node_id, f"Flatten parameter `{key}` must be an integer.")
    elif node.op == "Linear":
        for key in ("in_features", "out_features"):
            if not _is_positive_int(params.get(key)):
                _add_node_error(node_errors, node.node_id, f"Linear parameter `{key}` must be a positive integer.")


def _validate_dataloader_params(node, node_errors: dict[str, list[str]], warnings: list[str]) -> None:
    params = node.params
    batch_size = params.get("batchSize")
    num_workers = params.get("numWorkers")
    prefetch_factor = params.get("prefetchFactor")
    collate_fn_type = params.get("collateFnType", "default")
    persistent_workers = bool(params.get("persistentWorkers", False))

    if not _is_positive_int(batch_size):
        _add_node_error(node_errors, node.node_id, "DataLoader `batchSize` must be a positive integer.")
    if not _is_non_negative_int(num_workers):
        _add_node_error(node_errors, node.node_id, "DataLoader `numWorkers` must be a non-negative integer.")
    if prefetch_factor not in {None, ""}:
        if not _is_positive_int(prefetch_factor):
            _add_node_error(node_errors, node.node_id, "DataLoader `prefetchFactor` must be a positive integer when provided.")
        elif int(num_workers or 0) == 0:
            _append_unique(warnings, "DataLoader `prefetchFactor` is ignored when `numWorkers` is 0.")
    if persistent_workers and int(num_workers or 0) == 0:
        _append_unique(
            warnings,
            "DataLoader `persistentWorkers` only takes effect when `numWorkers` is greater than 0.",
        )
    if collate_fn_type not in {"default", "custom_placeholder"}:
        _add_node_error(node_errors, node.node_id, "DataLoader `collateFnType` must be `default` or `custom_placeholder`.")
    elif collate_fn_type == "custom_placeholder":
        _append_unique(
            warnings,
            "DataLoader `collateFnType=custom_placeholder` is a reserved extension point, so the default collate function will still be used.",
        )


def _validate_training_params(node, node_errors: dict[str, list[str]], warnings: list[str]) -> None:
    params = node.params

    if node.op == "Dataset":
        normalized = normalize_dataset_params(params)
        if normalized["datasetMode"] not in {"builtin", "image_folder", "csv"}:
            _add_node_error(node_errors, node.node_id, "Dataset `datasetMode` must be `builtin`, `image_folder`, or `csv`.")
        if not _is_positive_int(normalized["imageSize"]):
            _add_node_error(node_errors, node.node_id, "Dataset `imageSize` must be a positive integer.")
    elif node.op == "DataLoader":
        _validate_dataloader_params(node, node_errors, warnings)
    elif node.op == "Loss":
        if params.get("lossType") not in {"CrossEntropyLoss", "MSELoss"}:
            _add_node_error(node_errors, node.node_id, "Loss `lossType` must be `CrossEntropyLoss` or `MSELoss`.")
    elif node.op == "Optimizer":
        if params.get("optimizerType") not in {"SGD", "Adam"}:
            _add_node_error(node_errors, node.node_id, "Optimizer `optimizerType` must be `SGD` or `Adam`.")
        if not _is_positive_number(params.get("lr")):
            _add_node_error(node_errors, node.node_id, "Optimizer `lr` must be greater than 0.")
        if not isinstance(params.get("weightDecay"), (int, float)) or float(params.get("weightDecay")) < 0:
            _add_node_error(node_errors, node.node_id, "Optimizer `weightDecay` must be zero or greater.")
        if params.get("optimizerType") == "SGD" and (
            not isinstance(params.get("momentum"), (int, float)) or float(params.get("momentum")) < 0
        ):
            _add_node_error(node_errors, node.node_id, "Optimizer `momentum` must be zero or greater for SGD.")
    elif node.op == "Trainer":
        if not _is_positive_int(params.get("epochs")):
            _add_node_error(node_errors, node.node_id, "Trainer `epochs` must be a positive integer.")
        if not _is_positive_int(params.get("logInterval")):
            _add_node_error(node_errors, node.node_id, "Trainer `logInterval` must be a positive integer.")
        if params.get("device") not in {"cpu", "auto"}:
            _add_node_error(node_errors, node.node_id, "Trainer `device` must be `cpu` or `auto`.")
    elif node.op == "Metric":
        if params.get("metricType") not in SUPPORTED_METRICS:
            _add_node_error(
                node_errors,
                node.node_id,
                "Metric `metricType` must be one of Accuracy, Precision, Recall, F1, or AllClassificationMetrics.",
            )


def _validate_common_graph(
    ir_graph: IRGraph,
    node_errors: dict[str, list[str]],
    global_errors: list[str],
    warnings: list[str],
) -> None:
    node_map = get_node_map(ir_graph)
    inputs = get_nodes_by_op(ir_graph, "Input")
    outputs = get_nodes_by_op(ir_graph, "Output")

    if len(inputs) != 1:
        global_errors.append("Graph requires exactly one Input node.")
    if len(outputs) != 1:
        global_errors.append("Graph requires exactly one Output node.")

    sorted_ids = topological_sort(ir_graph)
    if sorted_ids is None:
        global_errors.append("Graph contains a cycle.")

    for node in ir_graph.nodes:
        if node.category == "unknown":
            _add_node_error(node_errors, node.node_id, f"Unsupported node type `{node.op}`.")
            continue

        if not node.input_refs and not node.output_refs:
            _add_node_error(node_errors, node.node_id, f"Node `{node.node_id}` is disconnected.")

        if node.op == "Input":
            invalid_inputs = [ref for ref in node.input_refs if node_map.get(ref) and node_map[ref].op != "DataLoader"]
            if invalid_inputs:
                _add_node_error(node_errors, node.node_id, "Input may only receive connections from DataLoader.")
        elif node.op == "Output":
            invalid_outputs = [ref for ref in node.output_refs if node_map.get(ref) and node_map[ref].op != "Loss"]
            if invalid_outputs:
                _add_node_error(node_errors, node.node_id, "Output may only connect to Loss in the training pipeline.")
        elif node.category == "model":
            upstream_model_refs = [ref for ref in node.input_refs if node_map.get(ref) and node_map[ref].category == "model"]
            downstream_model_refs = [ref for ref in node.output_refs if node_map.get(ref) and node_map[ref].category == "model"]
            if node.op in {"Add", "Concat"}:
                if len(upstream_model_refs) != 2:
                    _add_node_error(node_errors, node.node_id, f"{node.op} requires exactly two model inputs.")
                model_bindings = [
                    binding
                    for binding in node.input_bindings
                    if binding.get("source") in node_map and node_map[str(binding["source"])].category == "model"
                ]
                target_handles = [binding.get("targetHandle") for binding in model_bindings]
                if set(target_handles) != {"input-0", "input-1"} or len(target_handles) != len(set(target_handles)):
                    _add_node_error(
                        node_errors,
                        node.node_id,
                        f"{node.op} inputs must occupy target ports `input-0` and `input-1` exactly once.",
                    )
            elif node.op == "Input":
                if upstream_model_refs:
                    _add_node_error(node_errors, node.node_id, "Input must not receive another model tensor.")
            elif len(upstream_model_refs) != 1:
                _add_node_error(node_errors, node.node_id, f"{node.op} requires exactly one upstream model connection.")

            if node.op == "Output" and downstream_model_refs:
                _add_node_error(node_errors, node.node_id, "Output must not connect to another model node.")

        if node.category == "model":
            _validate_model_params(node, node_errors)
        else:
            _validate_training_params(node, node_errors, warnings)

    if len(inputs) == 1 and len(outputs) == 1 and sorted_ids is not None:
        model_nodes = {node.node_id for node in ir_graph.nodes if node.category == "model"}
        model_forward = {node_id: [] for node_id in model_nodes}
        model_reverse = {node_id: [] for node_id in model_nodes}
        for edge in ir_graph.edges:
            source = edge.get("source")
            target = edge.get("target")
            if source in model_nodes and target in model_nodes:
                model_forward[str(source)].append(str(target))
                model_reverse[str(target)].append(str(source))

        def walk(start: str, adjacency: dict[str, list[str]]) -> set[str]:
            seen: set[str] = set()
            stack = [start]
            while stack:
                current = stack.pop()
                if current in seen:
                    continue
                seen.add(current)
                stack.extend(adjacency.get(current, []))
            return seen

        reachable_from_input = walk(inputs[0].node_id, model_forward)
        reaches_output = walk(outputs[0].node_id, model_reverse)
        for node_id in sorted(model_nodes - reachable_from_input):
            _add_node_error(node_errors, node_id, "Model node is not reachable from Input.")
        for node_id in sorted(model_nodes - reaches_output):
            _add_node_error(node_errors, node_id, "Model node cannot reach Output.")


def _validate_training_graph(
    ir_graph: IRGraph,
    node_errors: dict[str, list[str]],
    global_errors: list[str],
    warnings: list[str],
) -> None:
    node_map = get_node_map(ir_graph)
    dataset_nodes = get_nodes_by_op(ir_graph, "Dataset")
    dataloader_nodes = get_nodes_by_op(ir_graph, "DataLoader")
    loss_nodes = get_nodes_by_op(ir_graph, "Loss")
    optimizer_nodes = get_nodes_by_op(ir_graph, "Optimizer")
    trainer_nodes = get_nodes_by_op(ir_graph, "Trainer")
    metric_nodes = get_nodes_by_op(ir_graph, "Metric")
    components = resolve_training_components(ir_graph)

    if len(dataset_nodes) != 1:
        global_errors.append("The training graph supports exactly one Dataset node.")
    if len(dataloader_nodes) != 1:
        global_errors.append("The training graph supports exactly one DataLoader node.")
    if len(loss_nodes) != 1:
        global_errors.append("The training graph supports exactly one Loss node.")
    if len(optimizer_nodes) != 1:
        global_errors.append("The training graph supports exactly one Optimizer node.")
    if len(trainer_nodes) != 1:
        global_errors.append("The training graph requires exactly one Trainer node.")
    if len(metric_nodes) > 1:
        global_errors.append("The training graph supports at most one Metric node.")

    if components.dataset_node and components.dataloader_node:
        if components.dataloader_node.node_id not in components.dataset_node.output_refs:
            _add_node_error(node_errors, components.dataset_node.node_id, "Dataset must connect to DataLoader.")
        if any(node_map.get(ref) and node_map[ref].op != "Dataset" for ref in components.dataloader_node.input_refs):
            _add_node_error(node_errors, components.dataloader_node.node_id, "DataLoader may only receive input from Dataset.")

    if components.dataloader_node and components.input_node:
        if components.input_node.node_id not in components.dataloader_node.output_refs:
            _add_node_error(node_errors, components.dataloader_node.node_id, "DataLoader must connect to the model Input node.")

    if components.output_node and components.loss_node:
        if components.loss_node.node_id not in components.output_node.output_refs:
            _add_node_error(node_errors, components.output_node.node_id, "Model Output must connect to Loss.")
        if any(node_map.get(ref) and node_map[ref].op != "Output" for ref in components.loss_node.input_refs):
            _add_node_error(node_errors, components.loss_node.node_id, "Loss may only receive input from the model Output node.")

    if components.trainer_node:
        trainer_inputs = {node_map[ref].op for ref in components.trainer_node.input_refs if ref in node_map}
        if "Loss" not in trainer_inputs:
            _add_node_error(node_errors, components.trainer_node.node_id, "Trainer must receive Loss.")
        if "Optimizer" not in trainer_inputs:
            _add_node_error(node_errors, components.trainer_node.node_id, "Trainer must receive Optimizer.")
        if metric_nodes and "Metric" not in trainer_inputs:
            _add_node_error(node_errors, components.trainer_node.node_id, "Trainer must receive Metric when Metric exists.")

    if components.optimizer_node and components.trainer_node and components.optimizer_node.output_refs != [components.trainer_node.node_id]:
        _add_node_error(node_errors, components.optimizer_node.node_id, "Optimizer must connect to Trainer.")
    if components.metric_node and components.trainer_node and components.metric_node.output_refs != [components.trainer_node.node_id]:
        _add_node_error(node_errors, components.metric_node.node_id, "Metric must connect to Trainer.")
    if components.dataset_node and components.dataset_node.input_refs:
        _add_node_error(node_errors, components.dataset_node.node_id, "Dataset must not have upstream inputs.")
    if components.optimizer_node and components.optimizer_node.input_refs:
        _add_node_error(node_errors, components.optimizer_node.node_id, "Optimizer does not accept upstream inputs in the current phase.")
    if components.metric_node and components.metric_node.input_refs:
        _add_node_error(node_errors, components.metric_node.node_id, "Metric does not accept upstream inputs in the current phase.")
    if components.trainer_node and components.trainer_node.output_refs:
        _add_node_error(node_errors, components.trainer_node.node_id, "Trainer is the terminal node of the training pipeline.")

    if not components.dataset_node:
        return

    inspection = inspect_dataset_config(components.dataset_node.params)
    for message in inspection.errors:
        _add_node_error(node_errors, components.dataset_node.node_id, message)
    for message in inspection.warnings:
        _append_unique(warnings, f"Dataset: {message}")

    if inspection.dataset_mode == "csv":
        _add_node_error(
            node_errors,
            components.dataset_node.node_id,
            "CSV datasets are not yet runnable in this phase. Use `builtin` or `image_folder` for actual training.",
        )

    train_count = inspection.splits.get("train", inspection.sample_count)
    if inspection.success and train_count <= 0:
        _add_node_error(node_errors, components.dataset_node.node_id, "The training split is empty.")

    if inspection.success and components.input_node and inspection.input_shape:
        model_input_shape = get_input_shape(ir_graph)
        if model_input_shape != inspection.input_shape:
            _add_node_error(
                node_errors,
                components.input_node.node_id,
                f"Model Input shape {model_input_shape} does not match dataset input shape {inspection.input_shape}.",
            )

    if inspection.success and inspection.task_type == "classification":
        if inspection.num_classes <= 0:
            _add_node_error(node_errors, components.dataset_node.node_id, "Classification datasets must expose at least one class.")
        else:
            output_classes = get_num_classes(ir_graph)
            if output_classes != inspection.num_classes:
                target_node_id = components.output_node.node_id if components.output_node else components.dataset_node.node_id
                _add_node_error(
                    node_errors,
                    target_node_id,
                    f"Model output dimension {output_classes} does not match dataset classes {inspection.num_classes}.",
                )

        if components.loss_node and components.loss_node.params.get("lossType") != "CrossEntropyLoss":
            _append_unique(
                warnings,
                "Classification datasets are usually paired with CrossEntropyLoss. The current loss can run, but it is less aligned with the teaching goal.",
            )
    elif inspection.success and inspection.task_type == "regression":
        if components.loss_node and components.loss_node.params.get("lossType") != "MSELoss":
            _add_node_error(
                node_errors,
                components.loss_node.node_id,
                "Regression datasets should use MSELoss in the current training runtime.",
            )


def validate_graph(
    ir_graph: IRGraph,
    require_training: bool = False,
) -> tuple[list[str], dict[str, list[str]], list[str]]:
    """Validate graph structure, dataset config, and training constraints."""

    global_errors: list[str] = []
    node_errors: dict[str, list[str]] = {}
    warnings: list[str] = []

    _validate_module_metadata(ir_graph, global_errors)
    _validate_common_graph(ir_graph, node_errors, global_errors, warnings)

    if topological_sort(ir_graph) is not None:
        from app.services.shape_infer import infer_graph_shapes

        for node_id, result in infer_graph_shapes(ir_graph).items():
            for message in result.errors:
                _add_node_error(node_errors, node_id, message)

    if require_training:
        _validate_training_graph(ir_graph, node_errors, global_errors, warnings)

    return global_errors, node_errors, warnings
