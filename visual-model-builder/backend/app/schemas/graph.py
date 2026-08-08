"""
Pydantic schemas for graph data structures.

These mirror the frontend TypeScript types and define the
shared contract between frontend and backend.
"""

from pydantic import BaseModel, Field
from typing import Any


class GraphNodeData(BaseModel):
    """Data payload attached to each node instance."""
    label: str
    params: dict[str, Any] = Field(default_factory=dict)
    inferred_input_shape: list[int] | None = Field(None, alias="inferredInputShape")
    inferred_output_shape: list[int] | None = Field(None, alias="inferredOutputShape")
    errors: list[str] = Field(default_factory=list)

    model_config = {"populate_by_name": True}


class Position(BaseModel):
    """2D position on canvas."""
    x: float
    y: float


class GraphNode(BaseModel):
    """A node instance on the canvas."""
    id: str
    type: str
    position: Position
    data: GraphNodeData


class GraphEdge(BaseModel):
    """An edge connecting two nodes."""
    id: str
    source: str
    target: str
    source_handle: str | None = Field(None, alias="sourceHandle")
    target_handle: str | None = Field(None, alias="targetHandle")

    model_config = {"populate_by_name": True}


class ProjectMetadata(BaseModel):
    """Project metadata."""
    name: str
    created_at: str = Field(alias="createdAt")
    updated_at: str = Field(alias="updatedAt")

    model_config = {"populate_by_name": True}


class ModulePortBinding(BaseModel):
    node_id: str = Field(alias="nodeId")
    handle: str

    model_config = {"populate_by_name": True}


class ModuleDefinition(BaseModel):
    id: str
    name: str
    version: str
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    input_bindings: list[ModulePortBinding] = Field(alias="inputBindings")
    output_binding: ModulePortBinding = Field(alias="outputBinding")

    model_config = {"populate_by_name": True}


class ModuleInstanceLayout(BaseModel):
    x: float
    y: float
    width: float
    height: float


class ModuleInstance(BaseModel):
    id: str
    definition_id: str = Field(alias="definitionId")
    series_id: str = Field(alias="seriesId")
    index: int
    node_ids_by_local_id: dict[str, str] = Field(alias="nodeIdsByLocalId")
    overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)
    layout: ModuleInstanceLayout
    group_id: str | None = Field(None, alias="groupId")

    model_config = {"populate_by_name": True}


class ModuleSeries(BaseModel):
    id: str
    label: str
    definition_id: str = Field(alias="definitionId")
    instance_ids: list[str] = Field(alias="instanceIds")

    model_config = {"populate_by_name": True}


class ModuleGroup(BaseModel):
    id: str
    kind: str
    label: str
    series_ids: list[str] = Field(alias="seriesIds")
    layout: ModuleInstanceLayout
    params: dict[str, Any] = Field(default_factory=dict)

    model_config = {"populate_by_name": True}


class ModuleViewState(BaseModel):
    version: str = "1.1.0"
    level: str = "overview"
    scope_id: str | None = Field(None, alias="scopeId")
    focused_instance_id: str | None = Field(None, alias="focusedInstanceId")
    cursor_by_scope: dict[str, int] = Field(default_factory=dict, alias="cursorByScope")
    expanded_stage_stack_id: str | None = Field(None, alias="expandedStageStackId")
    expanded_block_stack_id: str | None = Field(None, alias="expandedBlockStackId")
    compact_positions: dict[str, Position] = Field(default_factory=dict, alias="compactPositions")

    model_config = {"populate_by_name": True}


class ProjectModules(BaseModel):
    version: str = "1.2.0"
    definitions: list[ModuleDefinition] = Field(default_factory=list)
    instances: list[ModuleInstance] = Field(default_factory=list)
    series: list[ModuleSeries] = Field(default_factory=list)
    groups: list[ModuleGroup] = Field(default_factory=list)
    view: ModuleViewState = Field(default_factory=ModuleViewState)


class ProjectGraph(BaseModel):
    """Full project graph (serializable)."""
    version: str
    metadata: ProjectMetadata
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    modules: ProjectModules | None = None
