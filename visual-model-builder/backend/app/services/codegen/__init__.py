"""Code generation entrypoints for model and training scripts."""

import re

from app.services.graph_ir import IRGraph, IRNode, ordered_input_refs, topological_sort
from app.services.training import has_training_nodes

from .training import generate_training_code


_codegen_rules: dict[str, object] = {}


def register_codegen_rule(op: str):
    """Decorator to register a code generation rule for a node op."""

    def wrapper(fn):
        _codegen_rules[op] = fn
        return fn

    return wrapper


def get_codegen_rule(op: str):
    return _codegen_rules.get(op)


@register_codegen_rule("Conv2d")
def codegen_conv2d(node: IRNode, var_name: str) -> tuple[str, str]:
    p = node.params
    init = (
        f"self.{var_name} = nn.Conv2d("
        f"{p.get('in_channels', 1)}, {p.get('out_channels', 16)}, "
        f"kernel_size={p.get('kernel_size', 3)}, stride={p.get('stride', 1)}, "
        f"padding={p.get('padding', 0)}, dilation={p.get('dilation', 1)}, "
        f"groups={p.get('groups', 1)}, bias={bool(p.get('bias', True))})"
    )
    return init, f"x = self.{var_name}(x)"


@register_codegen_rule("ReLU")
def codegen_relu(node: IRNode, var_name: str) -> tuple[str, str]:
    inplace = bool(node.params.get("inplace", False))
    init = f"self.{var_name} = nn.ReLU(inplace={str(inplace)})"
    return init, f"x = self.{var_name}(x)"


@register_codegen_rule("LeakyReLU")
def codegen_leaky_relu(node: IRNode, var_name: str) -> tuple[str, str]:
    p = node.params
    init = f"self.{var_name} = nn.LeakyReLU(negative_slope={p.get('negative_slope', 0.01)}, inplace={bool(p.get('inplace', False))})"
    return init, f"x = self.{var_name}(x)"


@register_codegen_rule("GELU")
def codegen_gelu(node: IRNode, var_name: str) -> tuple[str, str]:
    init = f"self.{var_name} = nn.GELU(approximate={node.params.get('approximate', 'none')!r})"
    return init, f"x = self.{var_name}(x)"


@register_codegen_rule("MaxPool2d")
def codegen_maxpool2d(node: IRNode, var_name: str) -> tuple[str, str]:
    p = node.params
    init = (
        f"self.{var_name} = nn.MaxPool2d("
        f"kernel_size={p.get('kernel_size', 2)}, stride={p.get('stride', 2)}, "
        f"padding={p.get('padding', 0)})"
    )
    return init, f"x = self.{var_name}(x)"


@register_codegen_rule("AvgPool2d")
def codegen_avgpool2d(node: IRNode, var_name: str) -> tuple[str, str]:
    p = node.params
    init = (
        f"self.{var_name} = nn.AvgPool2d("
        f"kernel_size={p.get('kernel_size', 2)}, stride={p.get('stride', 2)}, "
        f"padding={p.get('padding', 0)})"
    )
    return init, f"x = self.{var_name}(x)"


@register_codegen_rule("AdaptiveAvgPool2d")
def codegen_adaptive_avgpool2d(node: IRNode, var_name: str) -> tuple[str, str]:
    output_size = int(node.params.get("output_size", 1))
    return f"self.{var_name} = nn.AdaptiveAvgPool2d(({output_size}, {output_size}))", f"x = self.{var_name}(x)"


@register_codegen_rule("BatchNorm2d")
def codegen_batchnorm2d(node: IRNode, var_name: str) -> tuple[str, str]:
    p = node.params
    init = (
        f"self.{var_name} = nn.BatchNorm2d({p.get('num_features', 1)}, eps={p.get('eps', 1e-5)}, "
        f"momentum={p.get('momentum', 0.1)}, affine={bool(p.get('affine', True))}, "
        f"track_running_stats={bool(p.get('track_running_stats', True))})"
    )
    return init, f"x = self.{var_name}(x)"


@register_codegen_rule("Dropout")
def codegen_dropout(node: IRNode, var_name: str) -> tuple[str, str]:
    p = node.params
    init = f"self.{var_name} = nn.Dropout(p={p.get('p', 0.5)}, inplace={bool(p.get('inplace', False))})"
    return init, f"x = self.{var_name}(x)"


@register_codegen_rule("Flatten")
def codegen_flatten(node: IRNode, var_name: str) -> tuple[str, str]:
    p = node.params
    start_dim = int(p.get("start_dim", 0))
    if start_dim >= 0:
        # Graph params are sample-relative; generated runtime code receives batched tensors.
        start_dim += 1
    init = f"self.{var_name} = nn.Flatten(start_dim={start_dim}, end_dim={p.get('end_dim', -1)})"
    return init, f"x = self.{var_name}(x)"


@register_codegen_rule("Linear")
def codegen_linear(node: IRNode, var_name: str) -> tuple[str, str]:
    p = node.params
    bias = bool(p.get("bias", True))
    init = f"self.{var_name} = nn.Linear({p.get('in_features', 128)}, {p.get('out_features', 10)}, bias={str(bias)})"
    return init, f"x = self.{var_name}(x)"


def _safe_identifier(value: str) -> str:
    identifier = re.sub(r"\W+", "_", value).strip("_") or "node"
    return f"n_{identifier}" if identifier[0].isdigit() else identifier


def _module_layer_factory_code() -> str:
    return """def _make_layer(op, p):
    if op == "Conv2d":
        return nn.Conv2d(p.get("in_channels", 1), p.get("out_channels", 16),
                         kernel_size=p.get("kernel_size", 3), stride=p.get("stride", 1),
                         padding=p.get("padding", 0), dilation=p.get("dilation", 1),
                         groups=p.get("groups", 1), bias=bool(p.get("bias", True)))
    if op == "BatchNorm2d":
        return nn.BatchNorm2d(p.get("num_features", 1), eps=p.get("eps", 1e-5),
                              momentum=p.get("momentum", 0.1), affine=bool(p.get("affine", True)),
                              track_running_stats=bool(p.get("track_running_stats", True)))
    if op == "ReLU":
        return nn.ReLU(inplace=bool(p.get("inplace", False)))
    if op == "LeakyReLU":
        return nn.LeakyReLU(negative_slope=p.get("negative_slope", 0.01),
                            inplace=bool(p.get("inplace", False)))
    if op == "GELU":
        return nn.GELU(approximate=p.get("approximate", "none"))
    if op == "MaxPool2d":
        return nn.MaxPool2d(kernel_size=p.get("kernel_size", 2), stride=p.get("stride", 2),
                            padding=p.get("padding", 0))
    if op == "AvgPool2d":
        return nn.AvgPool2d(kernel_size=p.get("kernel_size", 2), stride=p.get("stride", 2),
                            padding=p.get("padding", 0))
    if op == "AdaptiveAvgPool2d":
        size = int(p.get("output_size", 1))
        return nn.AdaptiveAvgPool2d((size, size))
    if op == "Dropout":
        return nn.Dropout(p=p.get("p", 0.5), inplace=bool(p.get("inplace", False)))
    if op == "Flatten":
        start_dim = int(p.get("start_dim", 0))
        if start_dim >= 0:
            start_dim += 1
        return nn.Flatten(start_dim=start_dim, end_dim=int(p.get("end_dim", -1)))
    if op == "Linear":
        return nn.Linear(p.get("in_features", 128), p.get("out_features", 10),
                         bias=bool(p.get("bias", True)))
    raise ValueError(f"Unsupported module layer: {op}")
"""


def _definition_topological_ids(definition: dict) -> list[str] | None:
    nodes = definition.get("nodes", [])
    edges = definition.get("edges", [])
    node_ids = [str(node.get("id")) for node in nodes if isinstance(node, dict)]
    in_degree = {node_id: 0 for node_id in node_ids}
    adjacency = {node_id: [] for node_id in node_ids}
    for edge in edges:
        if not isinstance(edge, dict):
            continue
        source = str(edge.get("source"))
        target = str(edge.get("target"))
        if source not in adjacency or target not in in_degree:
            return None
        adjacency[source].append(target)
        in_degree[target] += 1
    queue = [node_id for node_id in node_ids if in_degree[node_id] == 0]
    ordered = []
    while queue:
        current = queue.pop(0)
        ordered.append(current)
        for target in adjacency[current]:
            in_degree[target] -= 1
            if in_degree[target] == 0:
                queue.append(target)
    return ordered if len(ordered) == len(node_ids) else None


def _input_binding_sort_key(binding: dict, index: int) -> tuple[int, int]:
    handle = binding.get("targetHandle") or binding.get("handle")
    if isinstance(handle, str) and handle.startswith("input-"):
        try:
            return (0, int(handle.removeprefix("input-")))
        except ValueError:
            pass
    return (1, index)


def _generate_definition_class(definition: dict, class_name: str) -> str:
    nodes = definition.get("nodes", [])
    node_by_id = {str(node.get("id")): node for node in nodes if isinstance(node, dict)}
    ordered_ids = _definition_topological_ids(definition) or list(node_by_id)
    defaults = {
        node_id: dict(node_by_id[node_id].get("data", {}).get("params", {}))
        for node_id in ordered_ids
    }
    incoming: dict[str, list[dict]] = {node_id: [] for node_id in ordered_ids}
    for edge in definition.get("edges", []):
        if isinstance(edge, dict) and str(edge.get("target")) in incoming:
            incoming[str(edge.get("target"))].append(
                {
                    "source": str(edge.get("source")),
                    "targetHandle": edge.get("targetHandle") or "input",
                }
            )
    for binding in definition.get("inputBindings", []):
        if isinstance(binding, dict) and str(binding.get("nodeId")) in incoming:
            incoming[str(binding.get("nodeId"))].append(
                {
                    "source": "__module_input__",
                    "targetHandle": binding.get("handle") or "input",
                }
            )

    lines = [
        f"class {class_name}(nn.Module):",
        f"    DEFAULTS = {defaults!r}",
        "",
        "    def __init__(self, config=None):",
        "        super().__init__()",
        "        self.config = copy.deepcopy(self.DEFAULTS)",
        "        for node_id, patch in (config or {}).items():",
        "            self.config.setdefault(node_id, {}).update(patch)",
        "        self.layers = nn.ModuleDict()",
    ]
    for node_id in ordered_ids:
        op = str(node_by_id[node_id].get("type"))
        if op not in {"Add", "Concat"}:
            lines.append(
                f"        self.layers[{node_id!r}] = _make_layer({op!r}, self.config[{node_id!r}])"
            )
    lines.extend(["", "    def forward(self, x):", "        values = {}"])
    for node_id in ordered_ids:
        node = node_by_id[node_id]
        op = str(node.get("type"))
        bindings = sorted(
            enumerate(incoming[node_id]),
            key=lambda item: _input_binding_sort_key(item[1], item[0]),
        )
        expressions = [
            "x" if binding["source"] == "__module_input__" else f"values[{binding['source']!r}]"
            for _, binding in bindings
        ]
        if op == "Add":
            expression = f"{expressions[0]} + {expressions[1]}"
        elif op == "Concat":
            dim = int(node.get("data", {}).get("params", {}).get("dim", 0))
            runtime_dim = dim + 1 if dim >= 0 else dim
            expression = f"torch.cat([{', '.join(expressions)}], dim={runtime_dim})"
        else:
            source_expression = expressions[0] if expressions else "x"
            expression = f"self.layers[{node_id!r}]({source_expression})"
        lines.append(f"        values[{node_id!r}] = {expression}")
    output_binding = definition.get("outputBinding", {})
    lines.append(f"        return values[{str(output_binding.get('nodeId'))!r}]")
    return "\n".join(lines)


def _generate_modular_model_code(ir_graph: IRGraph) -> str:
    modules = ir_graph.modules or {}
    definitions = [item for item in modules.get("definitions", []) if isinstance(item, dict)]
    instances = [item for item in modules.get("instances", []) if isinstance(item, dict)]
    series_items = [item for item in modules.get("series", []) if isinstance(item, dict)]
    if not instances or not series_items:
        return ""

    sorted_ids = topological_sort(ir_graph)
    if sorted_ids is None:
        return "# Error: Graph contains a cycle, cannot generate code.\n"
    node_map = {node.node_id: node for node in ir_graph.nodes}
    model_nodes = [node_map[node_id] for node_id in sorted_ids if node_map[node_id].category == "model"]
    model_order = {node.node_id: index for index, node in enumerate(model_nodes)}
    definition_by_id = {str(item.get("id")): item for item in definitions}
    instance_by_id = {str(item.get("id")): item for item in instances}
    series_by_id = {str(item.get("id")): item for item in series_items}
    class_names = {
        definition_id: f"Module_{_safe_identifier(str(definition.get('name') or definition_id))}_{index + 1}"
        for index, (definition_id, definition) in enumerate(definition_by_id.items())
    }
    series_names = {
        series_id: f"series_{index + 1}_{_safe_identifier(str(series.get('label') or series_id)).lower()}"
        for index, (series_id, series) in enumerate(series_by_id.items())
    }

    member_to_instance: dict[str, str] = {}
    trigger_to_instance: dict[str, str] = {}
    instance_output: dict[str, str] = {}
    instance_input: dict[str, str | None] = {}
    for instance_id, instance in instance_by_id.items():
        mapping = instance.get("nodeIdsByLocalId", {})
        definition = definition_by_id.get(str(instance.get("definitionId")), {})
        member_ids = {str(value) for value in mapping.values()}
        for node_id in member_ids:
            member_to_instance[node_id] = instance_id
        ordered_members = sorted(member_ids, key=lambda node_id: model_order.get(node_id, 10**9))
        if ordered_members:
            trigger_to_instance[ordered_members[0]] = instance_id
        output_binding = definition.get("outputBinding", {})
        instance_output[instance_id] = str(mapping.get(str(output_binding.get("nodeId"))))
        external_sources = []
        for edge in ir_graph.edges:
            source = str(edge.get("source"))
            target = str(edge.get("target"))
            if target in member_ids and source not in member_ids and node_map.get(source) and node_map[source].category == "model":
                external_sources.append(source)
        instance_input[instance_id] = external_sources[0] if external_sources else None

    ordinary_init_lines: list[str] = []
    module_names: dict[str, str] = {}
    counter: dict[str, int] = {}
    for node in model_nodes:
        if node.node_id in member_to_instance or node.op in {"Input", "Output", "Add", "Concat"}:
            continue
        op_lower = node.op.lower()
        counter[op_lower] = counter.get(op_lower, 0) + 1
        var_name = f"{op_lower}_{counter[op_lower]}"
        module_names[node.node_id] = var_name
        rule = get_codegen_rule(node.op)
        if rule:
            init_line, _ = rule(node, var_name)
            ordinary_init_lines.append(init_line)

    code_parts = ["import copy\nimport torch\nimport torch.nn as nn\n\n", _module_layer_factory_code(), "\n"]
    for definition_id, definition in definition_by_id.items():
        code_parts.append(_generate_definition_class(definition, class_names[definition_id]))
        code_parts.append("\n\n")
    code_parts.extend(["class Model(nn.Module):\n", "    def __init__(self):\n", "        super().__init__()\n"])
    for line in ordinary_init_lines:
        code_parts.append(f"        {line}\n")
    for series_id, series in series_by_id.items():
        class_name = class_names[str(series.get("definitionId"))]
        configs = [
            repr(instance_by_id[str(instance_id)].get("overrides", {}))
            for instance_id in series.get("instanceIds", [])
        ]
        constructors = ", ".join(f"{class_name}(config={config})" for config in configs)
        code_parts.append(f"        self.{series_names[series_id]} = nn.ModuleList([{constructors}])\n")

    code_parts.append("\n    def forward(self, x):\n")
    tensor_names: dict[str, str] = {}
    output_tensor = "x"
    for index, node in enumerate(model_nodes):
        if node.node_id in member_to_instance:
            instance_id = trigger_to_instance.get(node.node_id)
            if not instance_id:
                continue
            instance = instance_by_id[instance_id]
            series_id = str(instance.get("seriesId"))
            series = series_by_id[series_id]
            position = [str(value) for value in series.get("instanceIds", [])].index(instance_id)
            source_id = instance_input.get(instance_id)
            source_tensor = tensor_names.get(str(source_id), "x")
            output_id = instance_output[instance_id]
            tensor_name = f"tensor_{index}_{_safe_identifier(output_id)}"
            code_parts.append(
                f"        {tensor_name} = self.{series_names[series_id]}[{position}]({source_tensor})\n"
            )
            tensor_names[output_id] = tensor_name
            tensor_names[node.node_id] = tensor_name
            continue

        tensor_name = f"tensor_{index}_{_safe_identifier(node.node_id)}"
        tensor_names[node.node_id] = tensor_name
        if node.op == "Input":
            code_parts.append(f"        {tensor_name} = x\n")
            continue
        input_refs = ordered_input_refs(node, node_map, model_only=True)
        input_tensors = [tensor_names[ref] for ref in input_refs if ref in tensor_names]
        if not input_tensors:
            code_parts.append(f"        {tensor_name} = x\n")
        elif node.op == "Output":
            code_parts.append(f"        {tensor_name} = {input_tensors[0]}\n")
            output_tensor = tensor_name
        elif node.op == "Add":
            code_parts.append(f"        {tensor_name} = {input_tensors[0]} + {input_tensors[1]}\n")
        elif node.op == "Concat":
            dim = int(node.params.get("dim", 0))
            runtime_dim = dim + 1 if dim >= 0 else dim
            code_parts.append(f"        {tensor_name} = torch.cat([{', '.join(input_tensors)}], dim={runtime_dim})\n")
        else:
            code_parts.append(f"        {tensor_name} = self.{module_names[node.node_id]}({input_tensors[0]})\n")
    code_parts.append(f"        return {output_tensor}\n")
    return "".join(code_parts)


def generate_model_code(ir_graph: IRGraph) -> str:
    """Generate PyTorch model code from an IR graph."""
    modular_code = _generate_modular_model_code(ir_graph)
    if modular_code:
        return modular_code
    sorted_ids = topological_sort(ir_graph)
    if sorted_ids is None:
        return "# Error: Graph contains a cycle, cannot generate code.\n"

    node_map = {node.node_id: node for node in ir_graph.nodes}
    init_lines: list[str] = []
    counter: dict[str, int] = {}
    module_names: dict[str, str] = {}
    model_nodes = [node_map[node_id] for node_id in sorted_ids if node_map[node_id].category == "model"]

    for node in model_nodes:
        if node.op in {"Input", "Output", "Add", "Concat"}:
            continue

        op_lower = node.op.lower()
        counter[op_lower] = counter.get(op_lower, 0) + 1
        var_name = f"{op_lower}_{counter[op_lower]}"
        module_names[node.node_id] = var_name

        rule = get_codegen_rule(node.op)
        if rule:
            init_line, _ = rule(node, var_name)
            init_lines.append(init_line)

    code = "import torch\nimport torch.nn as nn\n\n\n"
    code += "class Model(nn.Module):\n"
    code += "    def __init__(self):\n"
    code += "        super().__init__()\n"
    for line in init_lines:
        code += f"        {line}\n"
    code += "\n"
    code += "    def forward(self, x):\n"
    tensor_names: dict[str, str] = {}
    output_tensor = "x"
    for index, node in enumerate(model_nodes):
        tensor_name = f"tensor_{index}_{_safe_identifier(node.node_id)}"
        tensor_names[node.node_id] = tensor_name
        if node.op == "Input":
            code += f"        {tensor_name} = x\n"
            continue

        input_refs = ordered_input_refs(node, node_map, model_only=True)
        input_tensors = [tensor_names[ref] for ref in input_refs if ref in tensor_names]
        if not input_tensors:
            code += f"        {tensor_name} = x\n"
        elif node.op == "Output":
            code += f"        {tensor_name} = {input_tensors[0]}\n"
            output_tensor = tensor_name
        elif node.op == "Add":
            code += f"        {tensor_name} = {input_tensors[0]} + {input_tensors[1]}\n"
        elif node.op == "Concat":
            dim = int(node.params.get("dim", 0))
            runtime_dim = dim + 1 if dim >= 0 else dim
            code += f"        {tensor_name} = torch.cat([{', '.join(input_tensors)}], dim={runtime_dim})\n"
        else:
            code += f"        {tensor_name} = self.{module_names[node.node_id]}({input_tensors[0]})\n"
    code += f"        return {output_tensor}\n"
    return code


def generate_code(ir_graph: IRGraph, force_training: bool = False) -> str:
    """Generate model code or training code depending on the graph."""

    if force_training or has_training_nodes(ir_graph):
        return generate_training_code(ir_graph)
    return generate_model_code(ir_graph)
