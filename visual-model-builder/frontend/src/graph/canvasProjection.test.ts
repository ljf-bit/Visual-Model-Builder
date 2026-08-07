import { describe, expect, it } from 'vitest';

import type {
  GraphNode,
  ModuleDefinition,
  ModuleViewState,
  ProjectGraph,
  ProjectModules,
} from '../types';
import {
  buildBlockStacks,
  buildCanvasProjection,
  buildProjectionScopes,
  buildStageStacks,
  captureCompactNodePositions,
  getProjectionStructureKey,
  initializeProjectCompactView,
  prepareModuleViewTransition,
  translateCompactItems,
} from './canvasProjection';
import { createResNet18Project, createStageStackDemoProject } from './projectTemplates';

function boundsWidth(nodes: Array<{ position: { x: number }; type: string }>): number {
  if (nodes.length === 0) return 0;
  const minX = Math.min(...nodes.map((node) => node.position.x));
  const maxX = Math.max(...nodes.map((node) => node.position.x + (
    node.type === 'StageSummary' || node.type === 'StageStack' ? 360 : 190)));
  return maxX - minX;
}

function projectionSize(type: string): { width: number; height: number } {
  if (type === 'StageSummary' || type === 'StageStack') return { width: 360, height: 210 };
  if (type === 'BlockCard' || type === 'BlockStack') return { width: 190, height: 128 };
  return { width: 74, height: 72 };
}

function expectNoProjectionOverlap(nodes: GraphNode[]): void {
  const candidates = nodes.filter((node) =>
    node.type === 'StageSummary'
    || node.type === 'StageStack'
    || node.type === 'BlockCard'
    || node.type === 'BlockStack'
    || node.type === 'ProjectionGap');
  for (let leftIndex = 0; leftIndex < candidates.length; leftIndex += 1) {
    const left = candidates[leftIndex];
    const leftSize = projectionSize(left.type);
    for (let rightIndex = leftIndex + 1; rightIndex < candidates.length; rightIndex += 1) {
      const right = candidates[rightIndex];
      const rightSize = projectionSize(right.type);
      const overlaps = !(
        left.position.x + leftSize.width + 14 <= right.position.x
        || right.position.x + rightSize.width + 14 <= left.position.x
        || left.position.y + leftSize.height + 14 <= right.position.y
        || right.position.y + rightSize.height + 14 <= left.position.y
      );
      expect(overlaps, `${left.id} overlaps ${right.id}`).toBe(false);
    }
  }
}

function view(patch: Partial<ModuleViewState> = {}): ModuleViewState {
  return {
    version: '1.1.0',
    level: 'overview',
    scopeId: null,
    focusedInstanceId: null,
    cursorByScope: {},
    expandedStageStackId: null,
    expandedBlockStackId: null,
    compactPositions: {},
    ...patch,
  };
}

function withResolvedModuleShapes(project: ProjectGraph): ProjectGraph {
  const clone = JSON.parse(JSON.stringify(project)) as ProjectGraph;
  const memberIds = new Set(clone.modules?.instances.flatMap((instance) =>
    Object.values(instance.nodeIdsByLocalId)) ?? []);
  clone.nodes = clone.nodes.map((node) => memberIds.has(node.id)
    ? {
        ...node,
        data: {
          ...node.data,
          inferredInputShape: [64, 8, 8],
          inferredInputShapes: [[64, 8, 8]],
          inferredOutputShape: [64, 8, 8],
        },
      }
    : node);
  return clone;
}

function singleNodeDefinition(id: string, type: string): ModuleDefinition {
  return {
    id,
    name: type,
    version: '1.0.0',
    nodes: [{
      id: 'node_1',
      type,
      position: { x: 0, y: 0 },
      data: { label: type, params: {}, inferredInputShape: null, inferredOutputShape: null, errors: [] },
    }],
    edges: [],
    inputBindings: [{ nodeId: 'node_1', handle: 'input' }],
    outputBinding: { nodeId: 'node_1', handle: 'output' },
  };
}

function repeatedStageProject(): ProjectGraph {
  const types = ['ReLU', 'ReLU', 'ReLU', 'GELU', 'ReLU'];
  const nodes: GraphNode[] = [{
    id: 'Input_1',
    type: 'Input',
    position: { x: 0, y: 100 },
    data: { label: 'Input', params: { inputShape: [4, 8, 8] }, inferredOutputShape: [4, 8, 8] },
  }];
  const modules: ProjectModules = {
    version: '1.2.0',
    definitions: [singleNodeDefinition('relu-def', 'ReLU'), singleNodeDefinition('gelu-def', 'GELU')],
    instances: [],
    series: [],
    groups: [],
    view: view(),
  };
  types.forEach((type, index) => {
    const number = index + 1;
    const nodeId = `stage-node-${number}`;
    const instanceId = `stage-instance-${number}`;
    const seriesId = `stage-series-${number}`;
    const groupId = `stage-group-${number}`;
    nodes.push({
      id: nodeId,
      type,
      position: { x: number * 300, y: 100 },
      data: {
        label: type,
        params: {},
        inferredInputShape: [4, 8, 8],
        inferredInputShapes: [[4, 8, 8]],
        inferredOutputShape: [4, 8, 8],
        errors: [],
      },
    });
    modules.instances.push({
      id: instanceId,
      definitionId: type === 'ReLU' ? 'relu-def' : 'gelu-def',
      seriesId,
      index: 0,
      nodeIdsByLocalId: { node_1: nodeId },
      overrides: {},
      layout: { x: number * 300 - 40, y: 50, width: 240, height: 180 },
      groupId,
    });
    modules.series.push({ id: seriesId, label: `${type} stage`, definitionId: type === 'ReLU' ? 'relu-def' : 'gelu-def', instanceIds: [instanceId] });
    modules.groups.push({
      id: groupId,
      kind: 'resnet-stage',
      label: `Stage ${number}`,
      seriesIds: [seriesId],
      layout: { x: number * 300 - 80, y: 10, width: 320, height: 260 },
    });
  });
  nodes.push({
    id: 'Output_1',
    type: 'Output',
    position: { x: 1900, y: 100 },
    data: { label: 'Output', params: {}, inferredInputShape: [4, 8, 8], inferredOutputShape: [4, 8, 8] },
  });
  const chain = nodes.map((node) => node.id);
  return {
    version: '3.3.0',
    metadata: { name: 'Repeated stages', createdAt: '2026-08-06', updatedAt: '2026-08-06' },
    nodes,
    edges: chain.slice(0, -1).map((source, index) => ({
      id: `edge-${index + 1}`,
      source,
      target: chain[index + 1],
      sourceHandle: 'output',
      targetHandle: 'input',
    })),
    modules,
  };
}

describe('canvas module projection', () => {
  it('compresses ResNet-18 into four distinct Stage summaries without changing the DAG', () => {
    const project = withResolvedModuleShapes(createResNet18Project());
    const projection = buildCanvasProjection(project, view());
    const memberIds = new Set(project.modules!.instances.flatMap((instance) =>
      Object.values(instance.nodeIdsByLocalId)));

    expect(projection.nodes.filter((node) => node.type === 'StageSummary')).toHaveLength(4);
    expect(projection.nodes.filter((node) => node.type === 'StageStack')).toHaveLength(0);
    expect(projection.nodes.some((node) => memberIds.has(node.id))).toBe(false);
    expect(boundsWidth(projection.nodes)).toBeLessThan(boundsWidth(project.nodes) * 0.5);
    expect(project.nodes).toHaveLength(createResNet18Project().nodes.length);
    expect(project.edges).toHaveLength(createResNet18Project().edges.length);
    const visibleIds = new Set(projection.nodes.map((node) => node.id));
    expect(projection.edges.every((edge) => visibleIds.has(edge.source) && visibleIds.has(edge.target))).toBe(true);
  });

  it('stacks only consecutive execution-equivalent stages and expands their endpoints', () => {
    const project = repeatedStageProject();
    const stacks = buildStageStacks(project);
    expect(stacks.map((stack) => stack.itemIds.length)).toEqual([3, 1, 1]);

    const collapsed = buildCanvasProjection(project, view());
    expect(collapsed.nodes.filter((node) => node.type === 'StageStack')).toHaveLength(1);
    expect(collapsed.nodes.filter((node) => node.type === 'StageSummary')).toHaveLength(2);

    const expanded = buildCanvasProjection(project, view({ expandedStageStackId: stacks[0].id }));
    expect(expanded.nodes.filter((node) => node.type === 'StageSummary')).toHaveLength(4);
    expect(expanded.nodes.filter((node) => node.data.gapKind === 'stage')).toHaveLength(1);
  });

  it('collapses 32 identical blocks and expands only the first and last', () => {
    const project = withResolvedModuleShapes(createResNet18Project([32, 1, 1, 1]));
    const stage = buildProjectionScopes(project).find((scope) => scope.label === 'Stage 1')!;
    const stack = buildBlockStacks(project, stage)[0];
    expect(stack.itemIds).toHaveLength(32);

    const collapsed = buildCanvasProjection(project, view({ level: 'blocks', scopeId: stage.id }));
    expect(collapsed.nodes.filter((node) => node.type === 'BlockStack')).toHaveLength(1);
    expect(collapsed.nodes.filter((node) => node.type === 'BlockCard')).toHaveLength(0);

    const expanded = buildCanvasProjection(project, view({
      level: 'blocks',
      scopeId: stage.id,
      expandedBlockStackId: stack.id,
    }));
    expect(expanded.nodes.filter((node) => node.type === 'BlockCard')).toHaveLength(2);
    expect(expanded.nodes.filter((node) => node.data.gapKind === 'block')).toHaveLength(1);
  });

  it('ignores a stale focused instance outside the internal-node level', () => {
    const project = withResolvedModuleShapes(createResNet18Project());
    const stage = buildProjectionScopes(project).find((scope) => scope.label === 'Stage 1')!;
    const projection = buildCanvasProjection(project, view({
      level: 'blocks',
      scopeId: stage.id,
      focusedInstanceId: stage.instanceIds[0],
    }));

    expect(projection.nodes.filter((node) => node.type === 'BlockStack')).toHaveLength(1);
    expect(projection.nodes.filter((node) => node.type === 'BlockCard')).toHaveLength(0);
  });

  it('splits a block stack when effective parameters differ', () => {
    const project = withResolvedModuleShapes(createResNet18Project([3, 1, 1, 1]));
    const stage = buildProjectionScopes(project).find((scope) => scope.label === 'Stage 1')!;
    const middle = project.modules!.instances.find((instance) => instance.id === stage.instanceIds[1])!;
    const concreteId = Object.values(middle.nodeIdsByLocalId)[0];
    const concrete = project.nodes.find((node) => node.id === concreteId)!;
    concrete.data.params = { ...concrete.data.params, out_channels: 999 };

    expect(buildBlockStacks(project, stage).map((stack) => stack.itemIds.length)).toEqual([1, 1, 1]);
  });

  it('splits a block stack when resolved boundary shapes differ', () => {
    const project = withResolvedModuleShapes(createResNet18Project([3, 1, 1, 1]));
    const stage = buildProjectionScopes(project).find((scope) => scope.label === 'Stage 1')!;
    const middle = project.modules!.instances.find((instance) => instance.id === stage.instanceIds[1])!;
    const outputId = middle.nodeIdsByLocalId.node_7;
    const output = project.nodes.find((node) => node.id === outputId)!;
    output.data.inferredOutputShape = [65, 8, 8];

    expect(buildBlockStacks(project, stage).map((stack) => stack.itemIds.length)).toEqual([1, 1, 1]);
  });

  it('reveals only a focused endpoint instance internal nodes', () => {
    const project = withResolvedModuleShapes(createResNet18Project());
    const stage = buildProjectionScopes(project).find((scope) => scope.label === 'Stage 1')!;
    const stack = buildBlockStacks(project, stage)[0];
    const instance = project.modules!.instances.find((candidate) => candidate.id === stack.itemIds[0])!;
    const memberIds = Object.values(instance.nodeIdsByLocalId);
    const projection = buildCanvasProjection(project, view({
      level: 'instance',
      scopeId: stage.id,
      focusedInstanceId: instance.id,
      expandedBlockStackId: stack.id,
      cursorByScope: { [stage.id]: 0 },
    }));

    expect(memberIds.every((nodeId) => projection.visibleActualNodeIds.has(nodeId))).toBe(true);
    const otherMemberIds = project.modules!.instances
      .filter((candidate) => candidate.id !== instance.id)
      .flatMap((candidate) => Object.values(candidate.nodeIdsByLocalId));
    expect(otherMemberIds.some((nodeId) => projection.visibleActualNodeIds.has(nodeId))).toBe(false);
  });

  it('persists compact positions and translates every member in a collapsed stack', () => {
    const project = repeatedStageProject();
    const projection = buildCanvasProjection(project, view());
    const stackNode = projection.nodes.find((node) => node.type === 'StageStack')!;
    const memberIds = stackNode.data.dragMemberIds as string[];
    const itemOrigins = stackNode.data.dragItemOrigins as Record<string, { x: number; y: number }>;
    const result = translateCompactItems(project, memberIds, itemOrigins, stackNode.position, {
      x: stackNode.position.x + 125,
      y: stackNode.position.y + 40,
    })!;

    for (const memberId of memberIds) {
      const before = project.nodes.find((node) => node.id === memberId)!;
      const after = result.nodes.find((node) => node.id === memberId)!;
      expect(after.position).toEqual({ x: before.position.x + 125, y: before.position.y + 40 });
    }
    expect(Object.keys(result.view.compactPositions)).toEqual(expect.arrayContaining(Object.keys(itemOrigins)));
  });

  it('moves one Stage without shifting neighbouring Stages or ordinary nodes', () => {
    const source = withResolvedModuleShapes(createResNet18Project());
    const project = initializeProjectCompactView(source);
    const beforeProjection = buildCanvasProjection(project, project.modules!.view);
    const stage = beforeProjection.nodes.find((node) =>
      node.type === 'StageSummary' && node.data.scopeId === 'group:ResNet18_Stage_2')!;
    const members = new Set((stage.data.dragMemberIds as string[]).map(String));
    const result = translateCompactItems(
      project,
      members,
      stage.data.dragItemOrigins as Record<string, { x: number; y: number }>,
      stage.position,
      { x: stage.position.x + 180, y: stage.position.y + 55 },
    )!;
    const moved: ProjectGraph = {
      ...project,
      nodes: result.nodes,
      modules: { ...project.modules!, view: result.view },
    };
    const afterProjection = buildCanvasProjection(moved, result.view);
    const beforeById = new Map(beforeProjection.nodes.map((node) => [node.id, node.position]));

    for (const node of afterProjection.nodes) {
      if (node.id === stage.id) continue;
      expect(node.position, node.id).toEqual(beforeById.get(node.id));
    }
    for (const node of result.nodes) {
      const before = project.nodes.find((candidate) => candidate.id === node.id)!;
      if (members.has(node.id)) {
        expect(node.position).toEqual({ x: before.position.x + 180, y: before.position.y + 55 });
      } else {
        expect(node.position, node.id).toEqual(before.position);
      }
    }
  });

  it('moves the first node after the final Stage left without shifting downstream nodes', () => {
    const project = initializeProjectCompactView(withResolvedModuleShapes(createStageStackDemoProject()));
    const beforeProjection = buildCanvasProjection(project, project.modules!.view);
    const tailNodes = beforeProjection.nodes
      .filter((node) => typeof node.data.compactPositionKey === 'string')
      .sort((left, right) => left.position.x - right.position.x);
    expect(tailNodes.length).toBeGreaterThan(1);

    const dragged = tailNodes[0];
    const draggedPosition = { x: dragged.position.x - 240, y: dragged.position.y + 25 };
    const nextView = captureCompactNodePositions(
      project.modules!.view,
      beforeProjection.nodes,
      { [dragged.id]: draggedPosition },
    );
    const movedProject: ProjectGraph = {
      ...project,
      nodes: project.nodes.map((node) => node.id === dragged.id
        ? {
            ...node,
            position: {
              x: node.position.x - 240,
              y: node.position.y + 25,
            },
          }
        : node),
      modules: { ...project.modules!, view: nextView },
    };
    const afterProjection = buildCanvasProjection(movedProject, nextView);
    const afterById = new Map(afterProjection.nodes.map((node) => [node.id, node.position]));

    expect(afterById.get(dragged.id)).toEqual(draggedPosition);
    for (const node of tailNodes.slice(1)) {
      expect(afterById.get(node.id), node.id).toEqual(node.position);
    }
  });

  it('reflows Stage and Block expansions once without overlapping visible cards', () => {
    let project = initializeProjectCompactView(withResolvedModuleShapes(createStageStackDemoProject()));
    const stageStack = buildStageStacks(project)[0];
    expect(stageStack.itemIds).toHaveLength(4);

    const expandedStageView = prepareModuleViewTransition(project, {
      ...project.modules!.view,
      expandedStageStackId: stageStack.id,
    });
    project = { ...project, modules: { ...project.modules!, view: expandedStageView } };
    const expandedStages = buildCanvasProjection(project, expandedStageView);
    expect(expandedStages.nodes.filter((node) => node.type === 'StageSummary')).toHaveLength(2);
    expectNoProjectionOverlap(expandedStages.nodes);

    const firstScope = buildProjectionScopes(project)[0];
    const blocksView = prepareModuleViewTransition(project, {
      ...expandedStageView,
      level: 'blocks',
      scopeId: firstScope.id,
      focusedInstanceId: null,
      expandedStageStackId: null,
    });
    project = { ...project, modules: { ...project.modules!, view: blocksView } };
    const blockStack = buildBlockStacks(project, firstScope)[0];
    const expandedBlocksView = prepareModuleViewTransition(project, {
      ...blocksView,
      expandedBlockStackId: blockStack.id,
    });
    const expandedBlocks = buildCanvasProjection(project, expandedBlocksView);
    expect(expandedBlocks.nodes.filter((node) => node.type === 'BlockCard')).toHaveLength(2);
    expect(expandedBlocks.nodes.some((node) =>
      node.type === 'StageSummary' && node.data.scopeId === firstScope.id)).toBe(false);
    expectNoProjectionOverlap(expandedBlocks.nodes);
    expect(buildCanvasProjection(project, expandedBlocksView).nodes.map((node) => node.position)).toEqual(
      expandedBlocks.nodes.map((node) => node.position),
    );
  });

  it('does not change the automatic-fit structure key when nodes only move', () => {
    const project = withResolvedModuleShapes(createResNet18Project());
    const initialView = view();
    const initialProjection = buildCanvasProjection(project, initialView);
    const moved = JSON.parse(JSON.stringify(project)) as ProjectGraph;
    moved.nodes = moved.nodes.map((node) => ({ ...node, position: { x: node.position.x + 80, y: node.position.y + 20 } }));
    moved.modules!.view.compactPositions['group:ResNet18_Stage_2'] = { x: 1600, y: 240 };
    const movedProjection = buildCanvasProjection(moved, moved.modules!.view);

    expect(getProjectionStructureKey(project, initialView, initialProjection)).toBe(
      getProjectionStructureKey(moved, moved.modules!.view, movedProjection),
    );
  });

  it('returns the complete graph in full mode', () => {
    const project = createResNet18Project();
    const projection = buildCanvasProjection(project, view({ level: 'full' }));

    expect(projection.nodes.map((node) => node.id)).toEqual(project.nodes.map((node) => node.id));
    expect(projection.edges).toEqual(project.edges);
  });
});
