import React, { useCallback, useEffect, useMemo, useRef } from 'react';
import {
  ReactFlow,
  Background,
  Controls,
  MiniMap,
  Panel,
  addEdge,
  applyEdgeChanges,
  applyNodeChanges,
  type Connection,
  type Edge,
  type EdgeChange,
  Handle,
  type Node,
  type NodeChange,
  type NodeProps,
  Position,
  type OnSelectionChangeParams,
  useReactFlow,
} from '@xyflow/react';
import '@xyflow/react/dist/style.css';

import { getNextNodeId, hasCycle } from '../../graph/graphUtils';
import {
  BLOCK_HEIGHT,
  BLOCK_WIDTH,
  buildBlockStacks,
  buildCanvasProjection,
  captureCompactNodePositions,
  GAP_WIDTH,
  getProjectionStructureKey,
  STAGE_HEIGHT,
  STAGE_WIDTH,
  translateCompactItems,
} from '../../graph/canvasProjection';
import { createModuleFromSelection } from '../../graph/moduleOperations';
import { getNodeBehavior } from '../../registry';
import { nodeRegistry } from '../../registry/nodeRegistry';
import { useAppStore } from '../../store';
import type { GraphEdge, GraphNode, GraphNodeData, ModuleViewState, ProjectGraph } from '../../types';
import {
  BlockCardNode,
  BlockStackNode,
  ProjectionGapNode,
  StageStackNode,
  StageSummaryNode,
} from './ProjectionNodes';

const GenericNode: React.FC<NodeProps> = ({ data, selected }) => {
  const behavior = getNodeBehavior(String(data.type ?? data.label));
  const category = behavior?.template.category ?? 'layer';
  const errors = Array.isArray(data.errors) ? data.errors.filter((error): error is string => typeof error === 'string') : [];
  const outputShape = Array.isArray(data.inferredOutputShape) ? data.inferredOutputShape.join('x') : null;
  const inputPortIds = behavior?.template.inputPortIds
    ?? (behavior?.template.inputPorts ? ['input'] : []);
  const outputPortIds = behavior?.template.outputPortIds
    ?? (behavior?.template.outputPorts ? ['output'] : []);

  return (
    <div
      className={`vmb-node vmb-node--${category} ${selected ? 'selected' : ''} ${errors.length > 0 ? 'has-error' : ''}`}
    >
      {inputPortIds.map((portId, index) => (
        <Handle
          key={portId}
          id={portId}
          type="target"
          position={Position.Left}
          className="vmb-node-handle"
          style={{ top: `${((index + 1) / (inputPortIds.length + 1)) * 100}%` }}
          title={portId}
        />
      ))}
      <div className="vmb-node-header">
        <span className="vmb-node-icon" aria-hidden="true" />
        <div className="vmb-node-title">{String(data.label)}</div>
        <span className="vmb-node-category">{category}</span>
      </div>
      <div className="vmb-node-meta">
        <span>{behavior?.template.inputPorts ?? 0} in</span>
        <span>{behavior?.template.outputPorts ?? 0} out</span>
        {outputShape ? <strong>{outputShape}</strong> : null}
      </div>
      {errors.length > 0 ? (
        <div className="vmb-node-error">{errors[0]}</div>
      ) : null}
      {outputPortIds.map((portId, index) => (
        <Handle
          key={portId}
          id={portId}
          type="source"
          position={Position.Right}
          className="vmb-node-handle"
          style={{ top: `${((index + 1) / (outputPortIds.length + 1)) * 100}%` }}
          title={portId}
        />
      ))}
    </div>
  );
};

const ModuleFrameNode: React.FC<NodeProps> = ({ data, selected }) => (
  <div
    className={`module-frame-node ${selected ? 'selected' : ''}`}
    onClick={(event) => {
      event.stopPropagation();
      if (typeof data.onSelect === 'function') {
        data.onSelect();
      }
    }}
  >
    <div className="module-frame-title">
      <strong>{String(data.label)}</strong>
      <span>{String(data.caption ?? '')}</span>
    </div>
  </div>
);

const nodeTypes = {
  ...Object.fromEntries(Object.keys(nodeRegistry).map((key) => [key, GenericNode])),
  ModuleFrame: ModuleFrameNode,
  StageSummary: StageSummaryNode,
  StageStack: StageStackNode,
  BlockCard: BlockCardNode,
  BlockStack: BlockStackNode,
  ProjectionGap: ProjectionGapNode,
};

const FULL_VIEW_FALLBACK: ModuleViewState = {
  version: '1.1.0',
  level: 'full',
  scopeId: null,
  focusedInstanceId: null,
  cursorByScope: {},
  expandedStageStackId: null,
  expandedBlockStackId: null,
  compactPositions: {},
};

function getMiniMapNodeColor(node: Node<GraphNodeData>): string {
  const behavior = getNodeBehavior(node.type ?? String(node.data.type ?? node.data.label));
  if (behavior?.template.category === 'train') {
    return '#14b8a6';
  }
  if (behavior?.template.category === 'activation') {
    return '#f59e0b';
  }
  if (behavior?.template.category === 'merge') {
    return '#a855f7';
  }
  if (behavior?.template.category === 'io') {
    return '#22c55e';
  }
  return '#3b82f6';
}

function isFinitePosition(position: GraphNode['position']): boolean {
  return Number.isFinite(position.x) && Number.isFinite(position.y);
}

function asPosition(value: unknown): GraphNode['position'] | null {
  if (!value || typeof value !== 'object' || !('x' in value) || !('y' in value)) return null;
  const x = Number(value.x);
  const y = Number(value.y);
  return Number.isFinite(x) && Number.isFinite(y) ? { x, y } : null;
}

function asPositionRecord(value: unknown): Record<string, GraphNode['position']> {
  if (!value || typeof value !== 'object') return {};
  const result: Record<string, GraphNode['position']> = {};
  for (const [key, candidate] of Object.entries(value as Record<string, unknown>)) {
    const position = asPosition(candidate);
    if (position) result[key] = position;
  }
  return result;
}

function translateModuleDrag(origin: ProjectGraph, frameNode: Node) {
  const modules = origin.modules;
  if (!modules) return null;

  let originPosition = asPosition(frameNode.data.projectionOrigin);
  let memberIds = new Set<string>();
  const itemOrigins = asPositionRecord(frameNode.data.dragItemOrigins);
  if (Array.isArray(frameNode.data.dragMemberIds)) {
    memberIds = new Set(frameNode.data.dragMemberIds.map(String));
  } else if (frameNode.id.startsWith('module-frame:')) {
    const instanceId = frameNode.id.slice('module-frame:'.length);
    const instance = modules.instances.find((item) => item.id === instanceId);
    if (!instance) return null;
    originPosition = { x: instance.layout.x, y: instance.layout.y };
    memberIds = new Set(Object.values(instance.nodeIdsByLocalId));
  } else if (frameNode.id.startsWith('module-group:')) {
    const groupId = frameNode.id.slice('module-group:'.length);
    const group = modules.groups.find((item) => item.id === groupId);
    if (!group) return null;
    originPosition = { x: group.layout.x, y: group.layout.y };
    const seriesIds = new Set(group.seriesIds);
    memberIds = new Set(
      modules.instances
        .filter((instance) => seriesIds.has(instance.seriesId))
        .flatMap((instance) => Object.values(instance.nodeIdsByLocalId)),
    );
  } else {
    return null;
  }

  if (!originPosition || memberIds.size === 0) return null;
  return translateCompactItems(origin, memberIds, itemOrigins, originPosition, frameNode.position);
}

const Canvas: React.FC = () => {
  const { fitView, screenToFlowPosition } = useReactFlow();
  const fitViewRef = useRef(fitView);
  const selectedNodeIds = useAppStore((state) => state.selectedNodeIds);
  const selectedModuleSeriesId = useAppStore((state) => state.selectedModuleSeriesId);
  const setSelectedNodeId = useAppStore((state) => state.setSelectedNodeId);
  const setSelectedNodeIds = useAppStore((state) => state.setSelectedNodeIds);
  const setSelectedModuleSeriesId = useAppStore((state) => state.setSelectedModuleSeriesId);
  const setModuleViewState = useAppStore((state) => state.setModuleViewState);
  const project = useAppStore((state) => state.project);
  const addNode = useAppStore((state) => state.addNode);
  const setStoreNodes = useAppStore((state) => state.setNodes);
  const setStoreEdges = useAppStore((state) => state.setEdges);
  const syncNodesFromCanvas = useAppStore((state) => state.syncNodesFromCanvas);
  const syncModuleDragFromCanvas = useAppStore((state) => state.syncModuleDragFromCanvas);
  const commitModuleDragFromCanvas = useAppStore((state) => state.commitModuleDragFromCanvas);
  const syncEdgesFromCanvas = useAppStore((state) => state.syncEdgesFromCanvas);
  const applyGraphTransaction = useAppStore((state) => state.applyGraphTransaction);
  const dragOriginProjectRef = useRef<ProjectGraph | null>(null);
  const frameDragOriginProjectRef = useRef<ProjectGraph | null>(null);
  const frameDragProjectedOriginRef = useRef<GraphNode['position'] | null>(null);
  const frameDragDataRef = useRef<Node['data'] | null>(null);
  const frameDragLatestNodeRef = useRef<Node | null>(null);
  const frameDragAnimationRef = useRef<number | null>(null);

  const moduleFrameNodes = useMemo(() => {
    const modules = project.modules;
    if (!modules) return [] as Node<GraphNodeData>[];
    const seriesById = new Map(modules.series.map((series) => [series.id, series]));
    const instanceFrames = modules.instances.map((instance) => {
      const series = seriesById.get(instance.seriesId);
      return {
        id: `module-frame:${instance.id}`,
        type: 'ModuleFrame',
        position: { x: instance.layout.x, y: instance.layout.y },
        style: { width: instance.layout.width, height: instance.layout.height },
        data: {
          label: series?.label ?? 'Module',
          params: {},
          frameKind: 'instance',
          instanceId: instance.id,
          seriesId: instance.seriesId,
          onSelect: () => setSelectedModuleSeriesId(instance.seriesId),
          caption: `${instance.index + 1}/${series?.instanceIds.length ?? 1} · ×${series?.instanceIds.length ?? 1}`,
        },
        selected: selectedModuleSeriesId === instance.seriesId,
        draggable: true,
        selectable: true,
        connectable: false,
        deletable: false,
        zIndex: 1,
      } as Node<GraphNodeData>;
    });
    const groupFrames = modules.groups.map((group) => ({
      id: `module-group:${group.id}`,
      type: 'ModuleFrame',
      position: { x: group.layout.x, y: group.layout.y },
      style: { width: group.layout.width, height: group.layout.height },
      data: {
        label: group.label,
        params: {},
        frameKind: 'group',
        groupId: group.id,
        seriesId: group.seriesIds[0] ?? '',
        onSelect: () => setSelectedModuleSeriesId(group.seriesIds[0] ?? null),
        caption: group.kind === 'resnet-stage' ? `Stage · N=${String(group.params?.blockCount ?? '')}` : 'Group',
      },
      selected: group.seriesIds.includes(selectedModuleSeriesId ?? ''),
      draggable: true,
      selectable: true,
      connectable: false,
      deletable: false,
      zIndex: 0,
    } as Node<GraphNodeData>));
    return [...groupFrames, ...instanceFrames];
  }, [project.modules, selectedModuleSeriesId, setSelectedModuleSeriesId]);

  const moduleView = project.modules?.view ?? FULL_VIEW_FALLBACK;
  const projection = useMemo(
    () => buildCanvasProjection(project, moduleView),
    [moduleView, project],
  );
  const isFullView = moduleView.level === 'full' || projection.scopes.length === 0;
  const graphNodes = useMemo(() => projection.nodes.map((node) => {
    const seriesIds = Array.isArray(node.data.seriesIds) ? node.data.seriesIds.map(String) : [];
    const isStageProxy = node.type === 'StageSummary' || node.type === 'StageStack';
    const isBlockProxy = node.type === 'BlockCard' || node.type === 'BlockStack';
    const isProxy = isStageProxy || isBlockProxy || node.type === 'ProjectionGap';
    const style = isStageProxy
      ? { width: STAGE_WIDTH, height: STAGE_HEIGHT }
      : isBlockProxy
        ? { width: BLOCK_WIDTH, height: BLOCK_HEIGHT }
        : node.type === 'ProjectionGap'
          ? { width: GAP_WIDTH, height: 72 }
          : undefined;
    return {
      ...node,
      style,
      selected: isProxy
        ? seriesIds.includes(selectedModuleSeriesId ?? '') || node.data.seriesId === selectedModuleSeriesId
        : selectedNodeIds.includes(node.id),
      draggable: Array.isArray(node.data.dragMemberIds) || !isProxy,
      selectable: node.type !== 'ProjectionGap',
      connectable: isFullView && !isProxy,
      deletable: !isProxy,
      zIndex: isProxy ? 4 : 3,
    } as Node<GraphNodeData>;
  }), [isFullView, projection.nodes, selectedModuleSeriesId, selectedNodeIds]);
  const nodes = useMemo(
    () => isFullView ? [...moduleFrameNodes, ...graphNodes] : graphNodes,
    [graphNodes, isFullView, moduleFrameNodes],
  );
  const fitTargetNodes = useMemo(() => {
    if (moduleView.level === 'overview') {
      return projection.nodes.filter((node) =>
        node.type === 'StageSummary'
        || node.type === 'StageStack'
        || node.data.gapKind === 'stage') as Node[];
    }
    if ((moduleView.level === 'blocks' || moduleView.level === 'instance') && moduleView.scopeId) {
      return projection.nodes.filter((node) => node.data.scopeId === moduleView.scopeId) as Node[];
    }
    return projection.nodes as Node[];
  }, [moduleView.level, moduleView.scopeId, projection.nodes]);
  const edges = useMemo(
    () => projection.edges.map((edge) => ({ ...edge, selectable: isFullView })) as Edge[],
    [isFullView, projection.edges],
  );
  const fitTargetNodesRef = useRef<Node[]>(fitTargetNodes);
  useEffect(() => {
    fitTargetNodesRef.current = fitTargetNodes;
  }, [fitTargetNodes]);
  useEffect(() => {
    fitViewRef.current = fitView;
  }, [fitView]);
  const projectedNodeById = useMemo(() => new Map(nodes.map((node) => [node.id, node])), [nodes]);
  const fitStructureKey = useMemo(
    () => getProjectionStructureKey(project, moduleView, projection),
    [moduleView, project, projection],
  );

  useEffect(() => {
    if (project.nodes.length === 0) return;

    let frameId = 0;
    const timerId = window.setTimeout(() => {
      frameId = window.requestAnimationFrame(() => {
        void fitViewRef.current({
          nodes: fitTargetNodesRef.current,
          padding: 0.25,
          duration: 180,
          includeHiddenNodes: false,
        });
      });
    }, 100);

    return () => {
      window.clearTimeout(timerId);
      if (frameId) window.cancelAnimationFrame(frameId);
    };
  }, [fitStructureKey, project.nodes.length]);

  useEffect(() => () => {
    if (frameDragAnimationRef.current !== null) {
      window.cancelAnimationFrame(frameDragAnimationRef.current);
    }
  }, []);

  const shouldRecordNodeHistory = (changes: NodeChange[]) =>
    changes.some((change) => {
      if (change.type === 'remove' || change.type === 'replace' || change.type === 'add') {
        return true;
      }
      if (change.type === 'position') {
        return change.dragging !== true;
      }
      return false;
    });

  const shouldRecordEdgeHistory = (changes: EdgeChange[]) =>
    changes.some((change) => change.type === 'remove' || change.type === 'replace' || change.type === 'add');

  const onNodesChange = useCallback(
    (changes: NodeChange[]) => {
      const currentProject = useAppStore.getState().project;
      const graphNodeIds = new Set(currentProject.nodes.map((node) => node.id));
      const moduleMemberIds = new Set(
        currentProject.modules?.instances.flatMap((instance) => Object.values(instance.nodeIdsByLocalId)) ?? [],
      );
      const relevantChanges = changes.filter(
        (change) =>
          'id' in change
          && graphNodeIds.has(change.id)
          && !(change.type === 'remove' && moduleMemberIds.has(change.id))
          && (
            change.type === 'remove'
            || change.type === 'replace'
            || change.type === 'position'
          ),
      );

      if (relevantChanges.length === 0) {
        return;
      }

      const normalizedChanges = isFullView
        ? relevantChanges
        : relevantChanges.map((change) => {
            if (change.type !== 'position' || !change.position) return change;
            const projected = projectedNodeById.get(change.id);
            const original = currentProject.nodes.find((node) => node.id === change.id);
            if (!projected || !original) return change;
            return {
              ...change,
              position: {
                x: original.position.x + change.position.x - projected.position.x,
                y: original.position.y + change.position.y - projected.position.y,
              },
            };
          });
      const latestNodes = useAppStore.getState().project.nodes as unknown as Node[];
      const nextNodes = applyNodeChanges(normalizedChanges, latestNodes) as unknown as GraphNode[];
      const isDragging = normalizedChanges.some(
        (change) => change.type === 'position' && change.dragging === true,
      );
      if (isDragging && !dragOriginProjectRef.current) {
        dragOriginProjectRef.current = useAppStore.getState().project;
      }

      const compactTailChanges = isFullView
        ? []
        : relevantChanges.filter((change) => {
            if (change.type !== 'position' || !change.position) return false;
            return typeof projectedNodeById.get(change.id)?.data.compactPositionKey === 'string';
          });
      if (compactTailChanges.length > 0 && currentProject.modules) {
        const compactUpdates = Object.fromEntries(compactTailChanges.flatMap((change) =>
          change.type === 'position' && change.position
            ? [[change.id, { ...change.position }]]
            : []));
        const nextView = captureCompactNodePositions(
          currentProject.modules.view,
          projectedNodeById.values() as Iterable<GraphNode>,
          compactUpdates,
        );
        const commitsDrag = compactTailChanges.some(
          (change) => change.type === 'position' && change.dragging !== true,
        );
        if (commitsDrag) {
          commitModuleDragFromCanvas(
            nextNodes,
            nextView,
            dragOriginProjectRef.current ?? currentProject,
          );
          dragOriginProjectRef.current = null;
        } else {
          syncModuleDragFromCanvas(nextNodes, nextView);
        }
        return;
      }
      if (shouldRecordNodeHistory(normalizedChanges)) {
        const commitsDrag = normalizedChanges.some(
          (change) => change.type === 'position' && change.dragging !== true,
        );
        setStoreNodes(nextNodes, commitsDrag ? dragOriginProjectRef.current ?? undefined : undefined);
        dragOriginProjectRef.current = null;
        return;
      }
      syncNodesFromCanvas(nextNodes);
    },
    [
      commitModuleDragFromCanvas,
      isFullView,
      projectedNodeById,
      setStoreNodes,
      syncModuleDragFromCanvas,
      syncNodesFromCanvas,
    ],
  );

  const onEdgesChange = useCallback(
    (changes: EdgeChange[]) => {
      if (!isFullView) return;
      const currentProject = useAppStore.getState().project;
      const instanceByNode = new Map<string, string>();
      for (const instance of currentProject.modules?.instances ?? []) {
        for (const nodeId of Object.values(instance.nodeIdsByLocalId)) {
          instanceByNode.set(nodeId, instance.id);
        }
      }
      const relevantChanges = changes.filter(
        (change) => {
          if (change.type !== 'remove' && change.type !== 'replace' && change.type !== 'add') {
            return false;
          }
          if (change.type === 'remove') {
            const edge = currentProject.edges.find((item) => item.id === change.id);
            const sourceInstance = edge ? instanceByNode.get(edge.source) : undefined;
            const targetInstance = edge ? instanceByNode.get(edge.target) : undefined;
            if (sourceInstance && sourceInstance === targetInstance) {
              return false;
            }
          }
          return true;
        },
      );

      if (relevantChanges.length === 0) {
        return;
      }

      const latestEdges = useAppStore.getState().project.edges as unknown as Edge[];
      const nextEdges = applyEdgeChanges(relevantChanges, latestEdges) as unknown as GraphEdge[];
      if (shouldRecordEdgeHistory(relevantChanges)) {
        setStoreEdges(nextEdges);
        return;
      }
      syncEdgesFromCanvas(nextEdges);
    },
    [isFullView, setStoreEdges, syncEdgesFromCanvas],
  );

  const onConnect = useCallback(
    (params: Connection) => {
      if (!isFullView) return;
      const latestEdges = useAppStore.getState().project.edges as unknown as Edge[];
      setStoreEdges(addEdge({
        ...params,
        sourceHandle: params.sourceHandle ?? 'output',
        targetHandle: params.targetHandle ?? 'input',
      }, latestEdges) as unknown as GraphEdge[]);
    },
    [isFullView, setStoreEdges],
  );

  const isValidConnection = useCallback((connection: Connection | Edge) => {
    if (!connection.source || !connection.target || connection.source === connection.target) {
      return false;
    }

    const state = useAppStore.getState();
    const sourceNode = state.project.nodes.find((node) => node.id === connection.source);
    const targetNode = state.project.nodes.find((node) => node.id === connection.target);
    if (!sourceNode || !targetNode) {
      return false;
    }

    const targetBehavior = getNodeBehavior(targetNode.type);
    const targetHandle = connection.targetHandle ?? 'input';
    if (targetBehavior?.template.inputPortIds) {
      if (!targetBehavior.template.inputPortIds.includes(targetHandle)) {
        return false;
      }
      if (state.project.edges.some((edge) => edge.target === targetNode.id && (edge.targetHandle ?? 'input') === targetHandle)) {
        return false;
      }
    } else {
      const sourceIsModel = getNodeBehavior(sourceNode.type)?.template.category !== 'train';
      const targetIsModel = targetBehavior?.template.category !== 'train';
      if (sourceIsModel && targetIsModel && targetNode.type !== 'Input') {
        const hasModelInput = state.project.edges.some((edge) => {
          const upstream = state.project.nodes.find((node) => node.id === edge.source);
          return edge.target === targetNode.id && getNodeBehavior(upstream?.type ?? '')?.template.category !== 'train';
        });
        if (hasModelInput) {
          return false;
        }
      }
    }

    const candidateEdge: GraphEdge = {
      id: '__candidate__',
      source: connection.source,
      target: connection.target,
      sourceHandle: connection.sourceHandle ?? 'output',
      targetHandle,
    };
    return !hasCycle(state.project.nodes, [...state.project.edges, candidateEdge]);
  }, []);

  const onNodeClick = useCallback(
    (_event: React.MouseEvent, node: Node) => {
      const seriesId = typeof node.data.seriesId === 'string' ? node.data.seriesId : null;
      if (
        (node.type === 'ModuleFrame'
          || node.type === 'StageSummary'
          || node.type === 'StageStack'
          || node.type === 'BlockCard'
          || node.type === 'BlockStack')
        && seriesId
      ) {
        setSelectedModuleSeriesId(seriesId);
        return;
      }
      if (node.type === 'ProjectionGap') return;
      setSelectedNodeId(node.id);
    },
    [setSelectedModuleSeriesId, setSelectedNodeId],
  );

  const onPaneClick = useCallback(() => {
    setSelectedNodeId(null);
  }, [setSelectedNodeId]);

  const onSelectionChange = useCallback(
    ({ nodes: selectedNodes }: OnSelectionChangeParams) => {
      const graphNodeIds = new Set(useAppStore.getState().project.nodes.map((node) => node.id));
      const selectedGraphIds = selectedNodes
        .filter((node) => graphNodeIds.has(node.id))
        .map((node) => node.id);
      if (selectedGraphIds.length > 0) {
        setSelectedNodeIds(selectedGraphIds);
      }
    },
    [setSelectedNodeIds],
  );

  const onNodeDragStart = useCallback(
    (_event: React.MouseEvent, node: Node) => {
      if (node.type === 'ModuleFrame' || Array.isArray(node.data.dragMemberIds)) {
        frameDragOriginProjectRef.current = useAppStore.getState().project;
        frameDragProjectedOriginRef.current = { ...node.position };
        frameDragDataRef.current = { ...node.data };
        frameDragLatestNodeRef.current = null;
      }
    },
    [],
  );

  const onNodeDrag = useCallback(
    (_event: React.MouseEvent, node: Node) => {
      if (node.type !== 'ModuleFrame' && !Array.isArray(node.data.dragMemberIds)) return;
      frameDragLatestNodeRef.current = {
        ...node,
        position: { ...node.position },
        data: node.type !== 'ModuleFrame' && frameDragProjectedOriginRef.current
          ? { ...frameDragDataRef.current, projectionOrigin: frameDragProjectedOriginRef.current }
          : frameDragDataRef.current ?? node.data,
      };
      if (frameDragAnimationRef.current !== null) return;
      frameDragAnimationRef.current = window.requestAnimationFrame(() => {
        frameDragAnimationRef.current = null;
        const origin = frameDragOriginProjectRef.current;
        const latestNode = frameDragLatestNodeRef.current;
        if (!origin || !latestNode) return;
        const result = translateModuleDrag(origin, latestNode);
        if (result) {
          syncModuleDragFromCanvas(result.nodes, result.view);
        }
      });
    },
    [syncModuleDragFromCanvas],
  );

  const onNodeDragStop = useCallback(
    (_event: React.MouseEvent, node: Node) => {
      if (node.type !== 'ModuleFrame' && !Array.isArray(node.data.dragMemberIds)) return;
      if (frameDragAnimationRef.current !== null) {
        window.cancelAnimationFrame(frameDragAnimationRef.current);
        frameDragAnimationRef.current = null;
      }
      frameDragLatestNodeRef.current = null;
      const origin = frameDragOriginProjectRef.current;
      frameDragOriginProjectRef.current = null;
      const projectedOrigin = frameDragProjectedOriginRef.current;
      frameDragProjectedOriginRef.current = null;
      const initialData = frameDragDataRef.current;
      frameDragDataRef.current = null;
      if (!origin) return;
      const dragNode = node.type !== 'ModuleFrame' && projectedOrigin
        ? { ...node, data: { ...initialData, projectionOrigin: projectedOrigin } }
        : { ...node, data: initialData ?? node.data };
      const result = translateModuleDrag(origin, dragNode);
      if (result) {
        commitModuleDragFromCanvas(result.nodes, result.view, origin);
      }
    },
    [commitModuleDragFromCanvas],
  );

  const handleCreateModule = useCallback(() => {
    const name = window.prompt('Module name', 'Custom Module');
    if (name === null) return;
    const countText = window.prompt('Repeat count (1-32)', '1');
    if (countText === null) return;
    const result = createModuleFromSelection(project, selectedNodeIds, name, Number(countText));
    if (result.errors.length > 0) {
      window.alert(result.errors.join('\n'));
      return;
    }
    applyGraphTransaction(result.project);
    setSelectedModuleSeriesId(result.seriesId);
  }, [applyGraphTransaction, project, selectedNodeIds, setSelectedModuleSeriesId]);

  const onDragOver = useCallback((event: React.DragEvent) => {
    event.preventDefault();
    event.dataTransfer.dropEffect = 'move';
  }, []);

  const onDrop = useCallback(
    (event: React.DragEvent) => {
      event.preventDefault();
      if (!isFullView) {
        setModuleViewState({ ...moduleView, level: 'full' });
        return;
      }
      const nodeType = event.dataTransfer.getData('application/vmb-node-type');
      if (!nodeType) {
        return;
      }

      const behavior = getNodeBehavior(nodeType);
      if (!behavior) {
        return;
      }

      const latestNodes = useAppStore.getState().project.nodes;

      const position = screenToFlowPosition({
        x: event.clientX,
        y: event.clientY,
      });
      const safePosition = isFinitePosition(position)
        ? position
        : {
            x: 80 + latestNodes.length * 40,
            y: 80 + latestNodes.length * 40,
          };

      const newNode: GraphNode = {
        id: getNextNodeId(nodeType, latestNodes),
        type: nodeType,
        position: safePosition,
        data: {
          label: behavior.template.displayName,
          type: behavior.template.type,
          params: behavior.defaultData(),
          inferredInputShape: null,
          inferredOutputShape: null,
          errors: [],
        },
      };

      addNode(newNode);
      setSelectedNodeId(newNode.id);
    },
    [addNode, isFullView, moduleView, screenToFlowPosition, setModuleViewState, setSelectedNodeId],
  );

  const activeScope = projection.scopes.find((scope) => scope.id === moduleView.scopeId);
  const focusedIndex = activeScope && moduleView.focusedInstanceId
    ? activeScope.instanceIds.indexOf(moduleView.focusedInstanceId)
    : -1;
  const cursorIndex = activeScope
    ? Math.min(
        activeScope.instanceIds.length - 1,
        Math.max(0, focusedIndex >= 0 ? focusedIndex : moduleView.cursorByScope[activeScope.id] ?? 0),
      )
    : 0;
  const navigableInstanceIds = useMemo(() => {
    if (!activeScope) return [];
    return buildBlockStacks(project, activeScope).flatMap((stack) =>
      stack.itemIds.length > 1
        ? [stack.itemIds[0], stack.itemIds[stack.itemIds.length - 1]]
        : stack.itemIds);
  }, [activeScope, project]);
  const currentInstanceId = activeScope?.instanceIds[cursorIndex] ?? null;
  const navigationIndex = currentInstanceId ? navigableInstanceIds.indexOf(currentInstanceId) : -1;

  const showOverview = useCallback(() => {
    setModuleViewState({
      ...moduleView,
      level: 'overview',
      scopeId: null,
      focusedInstanceId: null,
    });
  }, [moduleView, setModuleViewState]);

  const showBlocks = useCallback(() => {
    if (!activeScope) return;
    setModuleViewState({
      ...moduleView,
      level: 'blocks',
      scopeId: activeScope.id,
      focusedInstanceId: null,
    });
  }, [activeScope, moduleView, setModuleViewState]);

  const moveCursor = useCallback((delta: number) => {
    if (!activeScope || navigableInstanceIds.length === 0) return;
    const safeNavigationIndex = navigationIndex >= 0 ? navigationIndex : 0;
    const nextNavigationIndex = Math.min(
      navigableInstanceIds.length - 1,
      Math.max(0, safeNavigationIndex + delta),
    );
    const nextInstanceId = navigableInstanceIds[nextNavigationIndex];
    const nextIndex = activeScope.instanceIds.indexOf(nextInstanceId);
    setModuleViewState({
      ...moduleView,
      focusedInstanceId: moduleView.level === 'instance' ? nextInstanceId : null,
      cursorByScope: { ...moduleView.cursorByScope, [activeScope.id]: nextIndex },
    });
  }, [activeScope, moduleView, navigableInstanceIds, navigationIndex, setModuleViewState]);

  const stepBack = useCallback(() => {
    if (moduleView.level === 'instance') {
      showBlocks();
    } else if (moduleView.level === 'blocks' && moduleView.expandedBlockStackId) {
      setModuleViewState({ ...moduleView, expandedBlockStackId: null });
    } else if (moduleView.level !== 'overview') {
      showOverview();
    } else if (moduleView.expandedStageStackId) {
      setModuleViewState({ ...moduleView, expandedStageStackId: null });
    }
  }, [moduleView, setModuleViewState, showBlocks, showOverview]);

  useEffect(() => {
    const handleEscape = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      const target = event.target;
      if (target instanceof HTMLInputElement || target instanceof HTMLTextAreaElement || target instanceof HTMLSelectElement) return;
      stepBack();
    };
    window.addEventListener('keydown', handleEscape);
    return () => window.removeEventListener('keydown', handleEscape);
  }, [stepBack]);

  return (
    <div
      className="canvas-wrapper"
      data-module-view-level={moduleView.level}
      data-expanded-stage-stack-id={moduleView.expandedStageStackId ?? ''}
      data-expanded-block-stack-id={moduleView.expandedBlockStackId ?? ''}
      data-focused-instance-id={moduleView.focusedInstanceId ?? ''}
      data-inferred-shape-count={project.nodes.filter((node) => Array.isArray(node.data.inferredOutputShape)).length}
    >
      <ReactFlow
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        onNodesChange={onNodesChange}
        onEdgesChange={onEdgesChange}
        onConnect={onConnect}
        isValidConnection={isValidConnection}
        onNodeClick={onNodeClick}
        onNodeDragStart={onNodeDragStart}
        onNodeDrag={onNodeDrag}
        onNodeDragStop={onNodeDragStop}
        onSelectionChange={onSelectionChange}
        onPaneClick={onPaneClick}
        onDragOver={onDragOver}
        onDrop={onDrop}
        nodesConnectable={isFullView}
        minZoom={0.1}
        selectionOnDrag
        multiSelectionKeyCode="Shift"
      >
        <Background />
        <Controls />
        <MiniMap
          className="canvas-minimap"
          nodeColor={getMiniMapNodeColor}
          maskColor="rgba(8, 13, 20, 0.72)"
          bgColor="rgba(15, 23, 42, 0.92)"
          pannable
          zoomable
        />
        <Panel position="top-left" className="canvas-view-toolbar">
          <div className="canvas-view-breadcrumb" aria-label="Canvas detail level">
            <button type="button" onClick={showOverview} className={moduleView.level === 'overview' ? 'active' : ''}>
              Overview
            </button>
            {activeScope ? (
              <>
                <span>›</span>
                <button type="button" onClick={showBlocks} className={moduleView.level === 'blocks' ? 'active' : ''}>
                  {activeScope.label}
                </button>
              </>
            ) : null}
            {moduleView.level === 'instance' && activeScope ? (
              <>
                <span>›</span>
                <strong>Block {cursorIndex + 1}</strong>
              </>
            ) : null}
          </div>
          <div className="canvas-view-actions">
            {activeScope && (moduleView.level === 'blocks' || moduleView.level === 'instance') ? (
              <>
                <button type="button" onClick={() => moveCursor(-1)} disabled={navigationIndex <= 0}>←</button>
                <span>{cursorIndex + 1}/{activeScope.instanceIds.length}</span>
                <button type="button" onClick={() => moveCursor(1)} disabled={navigationIndex >= navigableInstanceIds.length - 1}>→</button>
              </>
            ) : null}
            <button
              type="button"
              onClick={() => setModuleViewState({
                ...moduleView,
                level: moduleView.level === 'full' ? 'overview' : 'full',
                focusedInstanceId: null,
              })}
            >
              {moduleView.level === 'full' ? 'Compact view' : 'Full DAG'}
            </button>
          </div>
        </Panel>
        <Panel position="top-right">
          <button
            className="canvas-clear-btn"
            onClick={handleCreateModule}
            disabled={selectedNodeIds.length === 0}
          >
            Create Module ({selectedNodeIds.length})
          </button>
          <button className="canvas-clear-btn" onClick={() => useAppStore.getState().resetProject()}>
            Clear Canvas
          </button>
        </Panel>
      </ReactFlow>
    </div>
  );
};

export default Canvas;
