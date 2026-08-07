"""Shape inference for model nodes."""

from typing import Any

from pydantic import BaseModel, Field

from app.schemas.responses import NodeShapeResult
from app.services.graph_ir import IRGraph, ordered_input_refs, topological_sort
from app.services.training import get_node_map


class ShapeResult(BaseModel):
    """Result of shape inference for a single node."""

    ok: bool
    input_shape: list[int] | None = None
    output_shape: list[int] | None = None
    errors: list[str] = Field(default_factory=list)


ShapeInferFn = type(lambda input_shape, params: ShapeResult(ok=True))

_shape_rules: dict[str, Any] = {}


def register_shape_rule(op: str):
    """Decorator to register a shape inference rule for a node op."""

    def wrapper(fn):
        _shape_rules[op] = fn
        return fn

    return wrapper


def get_shape_rule(op: str):
    """Get the shape inference function for a node op."""

    return _shape_rules.get(op)


@register_shape_rule("Input")
def infer_input(input_shape: list[int] | None, params: dict) -> ShapeResult:
    shape = params.get("inputShape")
    if not shape or not isinstance(shape, list) or len(shape) != 3:
        return ShapeResult(ok=False, errors=["Input requires inputShape as [C, H, W]."])
    if not all(isinstance(value, int) and value > 0 for value in shape):
        return ShapeResult(ok=False, errors=["Input shape values must be positive integers."])
    return ShapeResult(ok=True, output_shape=shape)


@register_shape_rule("Conv2d")
def infer_conv2d(input_shape: list[int] | None, params: dict) -> ShapeResult:
    if not input_shape or len(input_shape) != 3:
        return ShapeResult(ok=False, input_shape=input_shape, errors=["Conv2d expects a [C, H, W] input tensor."])

    in_channels = params.get("in_channels", 1)
    if input_shape[0] != in_channels:
        return ShapeResult(
            ok=False,
            input_shape=input_shape,
            errors=[f"Conv2d expected {in_channels} input channels but received {input_shape[0]}."],
        )

    out_channels = params.get("out_channels", 16)
    kernel_size = params.get("kernel_size", 3)
    stride = params.get("stride", 1)
    padding = params.get("padding", 0)
    dilation = params.get("dilation", 1)

    effective_kernel = dilation * (kernel_size - 1) + 1
    h = (input_shape[1] + 2 * padding - effective_kernel) // stride + 1
    w = (input_shape[2] + 2 * padding - effective_kernel) // stride + 1

    if h <= 0 or w <= 0:
        return ShapeResult(
            ok=False,
            input_shape=input_shape,
            errors=["Conv2d produced a non-positive spatial size. Check kernel, stride, and padding."],
        )

    return ShapeResult(ok=True, input_shape=input_shape, output_shape=[out_channels, h, w])


@register_shape_rule("ReLU")
@register_shape_rule("LeakyReLU")
@register_shape_rule("GELU")
@register_shape_rule("Dropout")
def infer_relu(input_shape: list[int] | None, params: dict) -> ShapeResult:
    return ShapeResult(ok=True, input_shape=input_shape, output_shape=input_shape)


@register_shape_rule("MaxPool2d")
def infer_maxpool2d(input_shape: list[int] | None, params: dict) -> ShapeResult:
    if not input_shape or len(input_shape) != 3:
        return ShapeResult(ok=False, input_shape=input_shape, errors=["MaxPool2d expects a [C, H, W] input tensor."])

    kernel_size = params.get("kernel_size", 2)
    stride = params.get("stride", 2)
    padding = params.get("padding", 0)

    h = (input_shape[1] + 2 * padding - kernel_size) // stride + 1
    w = (input_shape[2] + 2 * padding - kernel_size) // stride + 1

    if h <= 0 or w <= 0:
        return ShapeResult(
            ok=False,
            input_shape=input_shape,
            errors=["MaxPool2d produced a non-positive spatial size. Check kernel, stride, and padding."],
        )

    return ShapeResult(ok=True, input_shape=input_shape, output_shape=[input_shape[0], h, w])


@register_shape_rule("AvgPool2d")
def infer_avgpool2d(input_shape: list[int] | None, params: dict) -> ShapeResult:
    return infer_maxpool2d(input_shape, params)


@register_shape_rule("AdaptiveAvgPool2d")
def infer_adaptive_avgpool2d(input_shape: list[int] | None, params: dict) -> ShapeResult:
    if not input_shape or len(input_shape) != 3:
        return ShapeResult(ok=False, input_shape=input_shape, errors=["AdaptiveAvgPool2d expects a [C, H, W] input tensor."])
    output_size = params.get("output_size", 1)
    if not isinstance(output_size, int) or output_size <= 0:
        return ShapeResult(ok=False, input_shape=input_shape, errors=["AdaptiveAvgPool2d output_size must be positive."])
    return ShapeResult(ok=True, input_shape=input_shape, output_shape=[input_shape[0], output_size, output_size])


@register_shape_rule("BatchNorm2d")
def infer_batchnorm2d(input_shape: list[int] | None, params: dict) -> ShapeResult:
    if not input_shape or len(input_shape) != 3:
        return ShapeResult(ok=False, input_shape=input_shape, errors=["BatchNorm2d expects a [C, H, W] input tensor."])
    num_features = params.get("num_features", 1)
    if input_shape[0] != num_features:
        return ShapeResult(
            ok=False,
            input_shape=input_shape,
            errors=[f"BatchNorm2d expected num_features={num_features} but received {input_shape[0]} channels."],
        )
    return ShapeResult(ok=True, input_shape=input_shape, output_shape=input_shape)


@register_shape_rule("Flatten")
def infer_flatten(input_shape: list[int] | None, params: dict) -> ShapeResult:
    if not input_shape:
        return ShapeResult(ok=False, errors=["Flatten is missing an input shape."])

    start_dim = params.get("start_dim", 1)
    end_dim = params.get("end_dim", -1)
    rank = len(input_shape)
    start = start_dim if start_dim >= 0 else rank + start_dim
    end = end_dim if end_dim >= 0 else rank + end_dim

    if start < 0:
        start = 0
    if end >= rank:
        end = rank - 1

    if start > end or start >= rank:
        return ShapeResult(
            ok=False,
            input_shape=input_shape,
            errors=[f"Flatten dimensions are invalid for input rank {rank}: start_dim={start_dim}, end_dim={end_dim}."],
        )

    flat_size = 1
    for dim in input_shape[start : end + 1]:
        flat_size *= dim

    out_shape = input_shape[:start] + [flat_size] + input_shape[end + 1 :]
    return ShapeResult(ok=True, input_shape=input_shape, output_shape=out_shape)


@register_shape_rule("Linear")
def infer_linear(input_shape: list[int] | None, params: dict) -> ShapeResult:
    if not input_shape:
        return ShapeResult(ok=False, errors=["Linear is missing an input shape."])

    in_features = params.get("in_features", 128)
    if input_shape[-1] != in_features:
        return ShapeResult(
            ok=False,
            input_shape=input_shape,
            errors=[f"Linear expected in_features={in_features} but received {input_shape[-1]} features."],
        )

    out_features = params.get("out_features", 10)
    out_shape = list(input_shape)
    out_shape[-1] = out_features
    return ShapeResult(ok=True, input_shape=input_shape, output_shape=out_shape)


@register_shape_rule("Output")
def infer_output(input_shape: list[int] | None, params: dict) -> ShapeResult:
    return ShapeResult(ok=True, input_shape=input_shape, output_shape=input_shape)


def infer_add(input_shapes: list[list[int] | None]) -> ShapeResult:
    if len(input_shapes) != 2 or any(shape is None for shape in input_shapes):
        return ShapeResult(ok=False, errors=["Add requires two resolved input shapes."])
    first, second = input_shapes
    if first != second:
        return ShapeResult(ok=False, input_shape=first, errors=[f"Add inputs must have identical shapes, received {first} and {second}."])
    return ShapeResult(ok=True, input_shape=first, output_shape=list(first or []))


def infer_concat(input_shapes: list[list[int] | None], params: dict) -> ShapeResult:
    if len(input_shapes) != 2 or any(shape is None for shape in input_shapes):
        return ShapeResult(ok=False, errors=["Concat requires two resolved input shapes."])
    first, second = input_shapes
    if first is None or second is None or len(first) != len(second):
        return ShapeResult(ok=False, input_shape=first, errors=["Concat inputs must have the same rank."])
    dim = params.get("dim", 0)
    if not isinstance(dim, int):
        return ShapeResult(ok=False, input_shape=first, errors=["Concat dim must be an integer."])
    normalized_dim = dim if dim >= 0 else len(first) + dim
    if normalized_dim < 0 or normalized_dim >= len(first):
        return ShapeResult(ok=False, input_shape=first, errors=[f"Concat dim={dim} is invalid for rank {len(first)}."])
    mismatches = [index for index in range(len(first)) if index != normalized_dim and first[index] != second[index]]
    if mismatches:
        return ShapeResult(
            ok=False,
            input_shape=first,
            errors=[f"Concat inputs differ outside dim={dim}: received {first} and {second}."],
        )
    output_shape = list(first)
    output_shape[normalized_dim] += second[normalized_dim]
    return ShapeResult(ok=True, input_shape=first, output_shape=output_shape)


@register_shape_rule("Dataset")
@register_shape_rule("DataLoader")
@register_shape_rule("Optimizer")
@register_shape_rule("Trainer")
@register_shape_rule("Metric")
def infer_semantic_node(input_shape: list[int] | None, params: dict) -> ShapeResult:
    return ShapeResult(ok=True, input_shape=input_shape, output_shape=None)


@register_shape_rule("Loss")
def infer_loss(input_shape: list[int] | None, params: dict) -> ShapeResult:
    return ShapeResult(ok=True, input_shape=input_shape, output_shape=None)


def infer_graph_shapes(ir_graph: IRGraph) -> dict[str, NodeShapeResult]:
    """Run shape inference over the entire graph following topological order."""

    sorted_ids = topological_sort(ir_graph)
    if sorted_ids is None:
        return {}

    node_map = get_node_map(ir_graph)
    results: dict[str, NodeShapeResult] = {}
    shapes_env: dict[str, list[int] | None] = {}

    for node_id in sorted_ids:
        node = node_map[node_id]
        input_shape = None
        input_shapes: list[list[int] | None] = []

        if node.category == "model" and node.op != "Input":
            model_inputs = ordered_input_refs(node, node_map, model_only=True)
            input_shapes = [shapes_env.get(ref) for ref in model_inputs]
            if input_shapes:
                input_shape = input_shapes[0]
        elif node.input_refs:
            input_shape = shapes_env.get(node.input_refs[0])
            input_shapes = [input_shape]

        if node.op == "Add":
            result = infer_add(input_shapes)
        elif node.op == "Concat":
            result = infer_concat(input_shapes, node.params)
        else:
            rule = get_shape_rule(node.op)
            result = rule(input_shape, node.params) if rule else None

        if result is not None:
            results[node_id] = NodeShapeResult(
                input_shape=result.input_shape,
                input_shapes=input_shapes,
                output_shape=result.output_shape,
                errors=result.errors,
            )
            node.inferred_input_shape = result.input_shape
            node.inferred_output_shape = result.output_shape
            node.errors = result.errors
            shapes_env[node_id] = result.output_shape if result.ok else None
            continue

        results[node_id] = NodeShapeResult(
            input_shape=input_shape,
            input_shapes=input_shapes,
            output_shape=None,
            errors=[f"Unknown node type `{node.op}`."],
        )
        shapes_env[node_id] = None

    return results
