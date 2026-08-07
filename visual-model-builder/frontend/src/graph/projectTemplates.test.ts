import { describe, expect, it } from 'vitest';

import { buildModuleDefinitionFlow } from '../features/inspector/moduleDefinitionFlow';
import { useAppStore } from '../store';
import type { ProjectGraph } from '../types';
import { normalizeProjectGraph, topologicalSort } from './graphUtils';
import {
  createResidualCnnProject,
  createResNet18Project,
  createStageStackDemoProject,
  insertBasicResidualBlock,
} from './projectTemplates';

function buildLegacyProject(): ProjectGraph {
  return {
    version: '2.0.0',
    metadata: { name: 'Legacy', createdAt: '2026-01-01', updatedAt: '2026-01-01' },
    nodes: [
      {
        id: 'Input_1',
        type: 'Input',
        position: { x: 0, y: 0 },
        data: { label: 'Input', params: { inputShape: [3, 32, 32] }, inferredOutputShape: [3, 32, 32] },
      },
      {
        id: 'Output_1',
        type: 'Output',
        position: { x: 220, y: 0 },
        data: { label: 'Output', params: {} },
      },
    ],
    edges: [{ id: 'e1', source: 'Input_1', target: 'Output_1' }],
  };
}

describe('project graph v3.3 migration', () => {
  it('upgrades legacy edges with default handles', () => {
    const migrated = normalizeProjectGraph(buildLegacyProject());

    expect(migrated?.version).toBe('3.3.0');
    expect(migrated?.edges[0]).toMatchObject({ sourceHandle: 'output', targetHandle: 'input' });
    expect(migrated?.modules).toEqual({
      version: '1.2.0',
      definitions: [],
      instances: [],
      series: [],
      groups: [],
      view: {
        version: '1.1.0',
        level: 'overview',
        scopeId: null,
        focusedInstanceId: null,
        cursorByScope: {},
        expandedStageStackId: null,
        expandedBlockStackId: null,
        compactPositions: {},
      },
    });
  });

  it('upgrades a 3.2 module view and preserves valid 3.3 compact positions', () => {
    const legacy = createResNet18Project() as ProjectGraph & { modules: NonNullable<ProjectGraph['modules']> };
    legacy.version = '3.2.0';
    const rawLegacy = JSON.parse(JSON.stringify(legacy)) as Record<string, unknown>;
    const rawModules = rawLegacy.modules as Record<string, unknown>;
    rawModules.version = '1.1.0';
    rawModules.view = {
      version: '1.0.0',
      level: 'overview',
      scopeId: null,
      focusedInstanceId: null,
      cursorByScope: {},
    };

    const migrated = normalizeProjectGraph(rawLegacy)!;
    expect(migrated.version).toBe('3.3.0');
    expect(migrated.modules?.version).toBe('1.2.0');
    expect(migrated.modules?.view).toMatchObject({
      version: '1.1.0',
      expandedStageStackId: null,
      expandedBlockStackId: null,
      compactPositions: {},
    });

    migrated.modules!.view.compactPositions['group:ResNet18_Stage_2'] = { x: 1440, y: 220 };
    const tailNodeId = migrated.nodes.find((node) => node.type === 'AdaptiveAvgPool2d')!.id;
    migrated.modules!.view.compactPositions[`node:${tailNodeId}`] = { x: 2650, y: 240 };
    const restored = normalizeProjectGraph(JSON.parse(JSON.stringify(migrated)))!;
    expect(restored.modules?.view.compactPositions['group:ResNet18_Stage_2']).toEqual({ x: 1440, y: 220 });
    expect(restored.modules?.view.compactPositions[`node:${tailNodeId}`]).toEqual({ x: 2650, y: 240 });
  });
});

describe('complex CNN templates', () => {
  it('keeps Residual CNN input, first convolution, and dataset preprocessing aligned', () => {
    const project = createResidualCnnProject();
    const input = project.nodes.find((node) => node.type === 'Input');
    const firstConv = project.nodes.find((node) => node.type === 'Conv2d');
    const dataset = project.nodes.find((node) => node.type === 'Dataset');

    expect(input?.id).toMatch(/^ResidualCNN_Input_/);
    expect(input?.data.params.inputShape).toEqual([3, 32, 32]);
    expect(firstConv?.data.params.in_channels).toBe(3);
    expect(dataset?.data.params).toMatchObject({ imageSize: 32, colorMode: 'rgb' });
  });

  it('creates acyclic residual and ResNet-18 projects with complete merge ports', () => {
    for (const project of [createResidualCnnProject(), createResNet18Project()]) {
      expect(topologicalSort(project.nodes, project.edges)).not.toBeNull();
      expect(new Set(project.nodes.map((node) => node.id)).size).toBe(project.nodes.length);
      const mergeNodes = project.nodes.filter((node) => node.type === 'Add' || node.type === 'Concat');
      expect(mergeNodes.length).toBeGreaterThan(0);
      for (const mergeNode of mergeNodes) {
        const ports = project.edges
          .filter((edge) => edge.target === mergeNode.id)
          .map((edge) => edge.targetHandle)
          .sort();
        expect(ports).toEqual(['input-0', 'input-1']);
      }
    }
  });

  it('organizes ResNet-18 as four observable stages with [2, 2, 2, 2] blocks', () => {
    const project = createResNet18Project();
    const stages = project.modules?.groups.filter((group) => group.kind === 'resnet-stage') ?? [];

    expect(stages).toHaveLength(4);
    expect(stages.map((stage) => stage.params?.blockCount)).toEqual([2, 2, 2, 2]);
    expect(project.modules?.instances).toHaveLength(8);
    expect(project.modules?.instances.every((instance) =>
      Object.values(instance.nodeIdsByLocalId).every((nodeId) =>
        project.nodes.some((node) => node.id === nodeId)))).toBe(true);
  });

  it('creates a trainable Stage Stack Demo with four identical two-block stages', () => {
    const project = createStageStackDemoProject();
    const stages = project.modules?.groups.filter((group) => group.kind === 'resnet-stage') ?? [];
    const dataset = project.nodes.find((node) => node.type === 'Dataset');
    const input = project.nodes.find((node) => node.type === 'Input');
    const linear = project.nodes.find((node) => node.type === 'Linear');

    expect(stages).toHaveLength(4);
    expect(stages.map((stage) => stage.params?.blockCount)).toEqual([2, 2, 2, 2]);
    expect(project.modules?.instances).toHaveLength(8);
    expect(project.modules?.series).toHaveLength(4);
    expect(project.modules?.series.every((series) => series.instanceIds.length === 2)).toBe(true);
    expect(input?.data.params.inputShape).toEqual([3, 32, 32]);
    expect(dataset?.data.params).toMatchObject({
      datasetName: 'FakeData',
      imageSize: 32,
      colorMode: 'rgb',
      numClasses: 10,
    });
    expect(linear?.data.params).toMatchObject({ in_features: 16, out_features: 10 });
    expect(topologicalSort(project.nodes, project.edges)).not.toBeNull();
    for (const add of project.nodes.filter((node) => node.type === 'Add')) {
      expect(project.edges
        .filter((edge) => edge.target === add.id)
        .map((edge) => edge.targetHandle)
        .sort()).toEqual(['input-0', 'input-1']);
    }
  });

  it('renders every module input and output port with a matching edge', () => {
    const projects = [
      createResidualCnnProject(),
      createResNet18Project(),
      createResNet18Project([1, 3, 2, 1]),
      createStageStackDemoProject(),
    ];

    for (const project of projects) {
      for (const definition of project.modules?.definitions ?? []) {
        const flow = buildModuleDefinitionFlow(definition);

        for (const node of flow.nodes) {
          const inputPortIds = Array.isArray(node.data.inputPortIds)
            ? node.data.inputPortIds.map(String)
            : [];
          const outputPortIds = Array.isArray(node.data.outputPortIds)
            ? node.data.outputPortIds.map(String)
            : [];

          for (const portId of inputPortIds) {
            const connections = flow.edges.filter((edge) =>
              edge.target === node.id && (edge.targetHandle ?? 'input') === portId);
            expect(
              connections,
              `${definition.name}:${node.id}.${portId} must have exactly one input edge`,
            ).toHaveLength(1);
          }
          for (const portId of outputPortIds) {
            const connections = flow.edges.filter((edge) =>
              edge.source === node.id && (edge.sourceHandle ?? 'output') === portId);
            expect(
              connections.length,
              `${definition.name}:${node.id}.${portId} must have an output edge`,
            ).toBeGreaterThan(0);
          }
        }
      }
    }
  });

  it.each([
    [1, 2, 3, 4],
    [32, 1, 1, 1],
  ])('supports independent stage counts %j', (...counts) => {
    const project = createResNet18Project(counts);
    const stages = project.modules?.groups.filter((group) => group.kind === 'resnet-stage') ?? [];

    expect(stages.map((stage) => stage.params?.blockCount)).toEqual(counts);
    expect(project.modules?.instances).toHaveLength(counts.reduce((sum, count) => sum + count, 0));
    expect(topologicalSort(project.nodes, project.edges)).not.toBeNull();
  });

  it('inserts a BasicBlock and rewires one downstream edge', () => {
    const legacy = buildLegacyProject();
    const result = insertBasicResidualBlock(legacy, 'Input_1');

    expect(result).not.toBeNull();
    expect(result?.project.nodes.filter((node) => node.type === 'Add')).toHaveLength(1);
    expect(result?.project.edges.some((edge) => edge.source === 'Input_1' && edge.target === 'Output_1')).toBe(false);
    expect(result?.project.edges.some((edge) => edge.source === result?.terminalNodeId && edge.target === 'Output_1')).toBe(true);
  });

  it('records BasicBlock insertion as one undo step', () => {
    const store = useAppStore.getState();
    store.setProject(buildLegacyProject());
    useAppStore.getState().setSelectedNodeId('Input_1');
    const beforeCount = useAppStore.getState().project.nodes.length;

    const result = insertBasicResidualBlock(useAppStore.getState().project, 'Input_1');
    expect(result).not.toBeNull();
    useAppStore.getState().applyGraphTransaction(result!.project, result!.terminalNodeId);
    expect(useAppStore.getState().project.nodes.length).toBe(beforeCount + 7);
    expect(useAppStore.getState().undoProjectChange()).toBe(true);
    expect(useAppStore.getState().project.nodes.length).toBe(beforeCount);
  });

  it('commits a compact module drag as one undo step with persisted positions', () => {
    useAppStore.getState().setProject(createResNet18Project());
    const origin = useAppStore.getState().project;
    const memberId = origin.modules!.instances[0].nodeIdsByLocalId.node_1;
    const before = origin.nodes.find((node) => node.id === memberId)!;
    const movedNodes = origin.nodes.map((node) => node.id === memberId
      ? { ...node, position: { x: node.position.x + 90, y: node.position.y + 30 } }
      : node);
    const movedView = {
      ...origin.modules!.view,
      compactPositions: {
        ...origin.modules!.view.compactPositions,
        'group:ResNet18_Stage_1': { x: 1020, y: 160 },
      },
    };

    useAppStore.getState().syncModuleDragFromCanvas(movedNodes, movedView);
    useAppStore.getState().commitModuleDragFromCanvas(movedNodes, movedView, origin);
    expect(useAppStore.getState().project.nodes.find((node) => node.id === memberId)?.position).toEqual({
      x: before.position.x + 90,
      y: before.position.y + 30,
    });
    expect(useAppStore.getState().project.modules?.view.compactPositions['group:ResNet18_Stage_1']).toEqual({ x: 1020, y: 160 });
    expect(useAppStore.getState().undoProjectChange()).toBe(true);
    expect(useAppStore.getState().project.nodes.find((node) => node.id === memberId)?.position).toEqual(before.position);
  });
});
