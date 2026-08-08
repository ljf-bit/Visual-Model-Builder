import { describe, expect, it } from 'vitest';

import type { ProjectGraph } from '../types';
import { normalizeProjectGraph } from './graphUtils';
import {
  createModuleFromSelection,
  exportModuleDefinition,
  importModuleDefinition,
  refreshModuleLayouts,
  setModuleSeriesCount,
  ungroupModuleSeries,
  validateModuleSelection,
} from './moduleOperations';
import { createResidualCnnProject, createResNet18Project } from './projectTemplates';

function selectedBasicBlock(project: ProjectGraph): string[] {
  const instance = project.modules?.instances[0];
  return instance ? Object.values(instance.nodeIdsByLocalId) : [];
}

describe('module operations', () => {
  it('rejects global and training nodes and accepts a fanned-out BasicBlock input', () => {
    const organized = createResidualCnnProject();
    const flat: ProjectGraph = {
      ...organized,
      modules: undefined,
    };
    const blockIds = selectedBasicBlock(organized);

    expect(validateModuleSelection(flat, blockIds).ok).toBe(true);
    expect(validateModuleSelection(flat, [
      organized.nodes.find((node) => node.type === 'Input')!.id,
      ...blockIds,
    ]).ok).toBe(false);
  });

  it('creates repeated instances, reconnects the tail, and preserves one undo-sized graph result', () => {
    const organized = createResidualCnnProject();
    const flat: ProjectGraph = { ...organized, modules: undefined };
    const blockIds = selectedBasicBlock(organized);
    const created = createModuleFromSelection(flat, blockIds, 'Reusable BasicBlock', 3);

    expect(created.errors).toEqual([]);
    expect(created.project.modules?.series[0].instanceIds).toHaveLength(3);
    expect(created.project.modules?.instances).toHaveLength(3);

    const reduced = setModuleSeriesCount(created.project, created.seriesId, 1);
    expect(reduced.errors).toEqual([]);
    expect(reduced.project.modules?.series[0].instanceIds).toHaveLength(1);
    expect(reduced.project.nodes.length).toBe(flat.nodes.length);

    const ungrouped = ungroupModuleSeries(reduced.project, created.seriesId);
    expect(ungrouped.modules?.instances).toHaveLength(0);
    expect(ungrouped.nodes).toHaveLength(reduced.project.nodes.length);
  });

  it('round-trips module files, deduplicates content, and renames conflicts', () => {
    const project = createResidualCnnProject();
    const definition = project.modules!.definitions[0];
    const exported = exportModuleDefinition(project, definition.id)!;
    const deduplicated = importModuleDefinition(project, exported);

    expect(deduplicated.definitionId).toBe(definition.id);
    expect(deduplicated.project.modules?.definitions).toHaveLength(1);

    const changed = structuredClone(exported);
    changed.definition.nodes[0].data.params = {
      ...changed.definition.nodes[0].data.params,
      kernel_size: 5,
    };
    const imported = importModuleDefinition(project, changed);
    expect(imported.project.modules?.definitions).toHaveLength(2);
    expect(imported.project.modules?.definitions[1].name).toContain('Imported');
  });

  it('drops damaged organization while retaining the expanded DAG during migration', () => {
    const project = createResidualCnnProject();
    const damaged = structuredClone(project);
    damaged.modules!.instances[0].nodeIdsByLocalId.node_1 = 'missing-node';
    const migrated = normalizeProjectGraph(damaged);

    expect(migrated?.nodes).toHaveLength(project.nodes.length);
    expect(migrated?.modules?.instances).toHaveLength(0);
  });

  it('resizes a Stage group to contain moved internal block nodes', () => {
    const project = createResNet18Project();
    const tailNode = project.nodes.find((node) => node.type === 'AdaptiveAvgPool2d')!;
    project.modules!.view.compactPositions[`node:${tailNode.id}`] = { x: 2600, y: 320 };
    const stage = project.modules!.groups.find((group) => group.label === 'Stage 2')!;
    const stageSeriesIds = new Set(stage.seriesIds);
    const stageInstances = project.modules!.instances.filter((instance) =>
      stageSeriesIds.has(instance.seriesId));
    const movedNodeIds = new Set(
      Object.values(stageInstances[stageInstances.length - 1].nodeIdsByLocalId),
    );
    const movedNodes = project.nodes.map((node) =>
      movedNodeIds.has(node.id)
        ? { ...node, position: { x: node.position.x + 640, y: node.position.y + 180 } }
        : node);
    const resized = refreshModuleLayouts(project.modules, movedNodes)!;
    const resizedStage = resized.groups.find((group) => group.id === stage.id)!;
    const containedInstances = resized.instances.filter((instance) =>
      stageSeriesIds.has(instance.seriesId));

    expect(resizedStage.layout.width).toBeGreaterThan(stage.layout.width);
    expect(resizedStage.layout.height).toBeGreaterThan(stage.layout.height);
    expect(resized.view.compactPositions[`node:${tailNode.id}`]).toEqual({ x: 2600, y: 320 });
    expect(containedInstances.every((instance) =>
      instance.layout.x >= resizedStage.layout.x
      && instance.layout.y >= resizedStage.layout.y
      && instance.layout.x + instance.layout.width <= resizedStage.layout.x + resizedStage.layout.width
      && instance.layout.y + instance.layout.height <= resizedStage.layout.y + resizedStage.layout.height,
    )).toBe(true);
  });
});
