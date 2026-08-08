import { getNodeBehavior } from '../registry';
import type {
  GraphEdge,
  GraphNode,
  ModuleDefinition,
  ModuleExportFile,
  ModuleInstance,
  ModuleInstanceLayout,
  ModuleSeries,
  ProjectGraph,
  ProjectModules,
} from '../types';
import { hasCycle } from './graphUtils';

const MODULE_FILE_VERSION = '1.0.0' as const;
const PROJECT_MODULES_VERSION = '1.2.0' as const;
const MODULE_PADDING = 48;
const MODULE_HEADER = 44;
const MODULE_GAP = 80;
export const MIN_MODULE_REPEAT = 1;
export const MAX_MODULE_REPEAT = 32;

export function createEmptyProjectModules(): ProjectModules {
  return {
    version: PROJECT_MODULES_VERSION,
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
  };
}

export function refreshModuleLayouts(
  modules: ProjectModules | undefined,
  nodes: GraphNode[],
): ProjectModules | undefined {
  if (!modules) return undefined;
  const nextModules = clone(modules);
  const nodeById = new Map(nodes.map((node) => [node.id, node]));
  for (const instance of nextModules.instances) {
    const members = Object.values(instance.nodeIdsByLocalId)
      .map((nodeId) => nodeById.get(nodeId))
      .filter((node): node is GraphNode => Boolean(node));
    if (members.length > 0) {
      instance.layout = boundsForNodes(members);
    }
  }
  for (const group of nextModules.groups) {
    const seriesIds = new Set(group.seriesIds);
    const layouts = nextModules.instances
      .filter((instance) => seriesIds.has(instance.seriesId))
      .map((instance) => instance.layout);
    if (layouts.length === 0) continue;
    const minX = Math.min(...layouts.map((layout) => layout.x));
    const minY = Math.min(...layouts.map((layout) => layout.y));
    const maxX = Math.max(...layouts.map((layout) => layout.x + layout.width));
    const maxY = Math.max(...layouts.map((layout) => layout.y + layout.height));
    group.layout = {
      x: minX - MODULE_GAP,
      y: minY - MODULE_GAP,
      width: maxX - minX + MODULE_GAP * 2,
      height: maxY - minY + MODULE_GAP * 2,
    };
  }
  const validCompactItemIds = new Set([
    ...nextModules.instances.map((instance) => instance.id),
    ...nextModules.series.map((series) => `series:${series.id}`),
    ...nextModules.groups.map((group) => `group:${group.id}`),
    ...nodes.map((node) => `node:${node.id}`),
  ]);
  nextModules.view.compactPositions = Object.fromEntries(
    Object.entries(nextModules.view.compactPositions).filter(([itemId]) => validCompactItemIds.has(itemId)),
  );
  return nextModules;
}

function clone<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T;
}

function nextId(prefix: string, used: Iterable<string>): string {
  const usedIds = new Set(used);
  let index = 1;
  while (usedIds.has(`${prefix}_${index}`)) {
    index += 1;
  }
  return `${prefix}_${index}`;
}

function boundsForNodes(nodes: GraphNode[]): ModuleInstanceLayout {
  const minX = Math.min(...nodes.map((node) => node.position.x));
  const minY = Math.min(...nodes.map((node) => node.position.y));
  const maxX = Math.max(...nodes.map((node) => node.position.x + 190));
  const maxY = Math.max(...nodes.map((node) => node.position.y + 90));
  return {
    x: minX - MODULE_PADDING,
    y: minY - MODULE_HEADER - MODULE_PADDING / 2,
    width: maxX - minX + MODULE_PADDING * 2,
    height: maxY - minY + MODULE_PADDING + MODULE_HEADER,
  };
}

function memberNodeIds(modules: ProjectModules | undefined): Set<string> {
  return new Set(
    modules?.instances.flatMap((instance) => Object.values(instance.nodeIdsByLocalId)) ?? [],
  );
}

export interface ModuleSelectionValidation {
  ok: boolean;
  errors: string[];
  selectedNodes: GraphNode[];
  internalEdges: GraphEdge[];
  incomingEdges: GraphEdge[];
  outgoingEdges: GraphEdge[];
}

export function validateModuleSelection(
  project: ProjectGraph,
  selectedNodeIds: string[],
): ModuleSelectionValidation {
  const selected = new Set(selectedNodeIds);
  const selectedNodes = project.nodes.filter((node) => selected.has(node.id));
  const errors: string[] = [];

  if (selectedNodes.length === 0) {
    errors.push('Select at least one model node.');
  }
  if (selectedNodes.length !== selected.size) {
    errors.push('The selection contains a missing node.');
  }

  const existingMembers = memberNodeIds(project.modules);
  if (selectedNodes.some((node) => existingMembers.has(node.id))) {
    errors.push('Ungroup existing modules before nesting them in another module.');
  }

  for (const node of selectedNodes) {
    const category = getNodeBehavior(node.type)?.template.category;
    if (!category || category === 'train' || node.type === 'Input' || node.type === 'Output') {
      errors.push('Modules may contain model layers only; global Input, Output, and training nodes are excluded.');
      break;
    }
  }

  const internalEdges = project.edges.filter((edge) => selected.has(edge.source) && selected.has(edge.target));
  const incomingEdges = project.edges.filter((edge) => !selected.has(edge.source) && selected.has(edge.target));
  const outgoingEdges = project.edges.filter((edge) => selected.has(edge.source) && !selected.has(edge.target));

  const inputSources = new Set(incomingEdges.map((edge) => `${edge.source}::${edge.sourceHandle ?? 'output'}`));
  if (incomingEdges.length === 0 || inputSources.size !== 1) {
    errors.push('A module requires one external input tensor; it may fan out to multiple internal targets.');
  }

  const outputSources = new Set(outgoingEdges.map((edge) => `${edge.source}::${edge.sourceHandle ?? 'output'}`));
  if (outgoingEdges.length === 0 || outputSources.size !== 1) {
    errors.push('A module requires one internal output tensor; it may fan out to multiple downstream targets.');
  }

  if (selectedNodes.length > 0 && hasCycle(selectedNodes, internalEdges)) {
    errors.push('A module definition must be acyclic.');
  }

  if (errors.length === 0) {
    const forward = new Map(selectedNodes.map((node) => [node.id, [] as string[]]));
    const reverse = new Map(selectedNodes.map((node) => [node.id, [] as string[]]));
    for (const edge of internalEdges) {
      forward.get(edge.source)?.push(edge.target);
      reverse.get(edge.target)?.push(edge.source);
    }
    const inputTargets = incomingEdges.map((edge) => edge.target);
    const outputSource = outgoingEdges[0].source;
    const walk = (starts: string[], adjacency: Map<string, string[]>) => {
      const seen = new Set<string>();
      const stack = [...starts];
      while (stack.length > 0) {
        const current = stack.pop()!;
        if (seen.has(current)) continue;
        seen.add(current);
        stack.push(...(adjacency.get(current) ?? []));
      }
      return seen;
    };
    const fromInput = walk(inputTargets, forward);
    const toOutput = walk([outputSource], reverse);
    if (selectedNodes.some((node) => !fromInput.has(node.id) || !toOutput.has(node.id))) {
      errors.push('Every module node must be reachable from the module input and able to reach its output.');
    }
  }

  return { ok: errors.length === 0, errors, selectedNodes, internalEdges, incomingEdges, outgoingEdges };
}

function createDefinition(
  id: string,
  name: string,
  validation: ModuleSelectionValidation,
): { definition: ModuleDefinition; localByConcrete: Record<string, string> } {
  const bounds = boundsForNodes(validation.selectedNodes);
  const localByConcrete: Record<string, string> = {};
  const nodes = validation.selectedNodes.map((node, index) => {
    const localId = `node_${index + 1}`;
    localByConcrete[node.id] = localId;
    return {
      ...clone(node),
      id: localId,
      position: {
        x: node.position.x - bounds.x,
        y: node.position.y - bounds.y,
      },
      data: {
        ...clone(node.data),
        inferredInputShape: null,
        inferredInputShapes: [],
        inferredOutputShape: null,
        errors: [],
      },
    };
  });
  const edges = validation.internalEdges.map((edge, index) => ({
    ...clone(edge),
    id: `edge_${index + 1}`,
    source: localByConcrete[edge.source],
    target: localByConcrete[edge.target],
  }));
  return {
    definition: {
      id,
      name,
      version: MODULE_FILE_VERSION,
      nodes,
      edges,
      inputBindings: validation.incomingEdges.map((edge) => ({
        nodeId: localByConcrete[edge.target],
        handle: edge.targetHandle ?? 'input',
      })),
      outputBinding: {
        nodeId: localByConcrete[validation.outgoingEdges[0].source],
        handle: validation.outgoingEdges[0].sourceHandle ?? 'output',
      },
    },
    localByConcrete,
  };
}

function instantiateDefinition(
  definition: ModuleDefinition,
  instanceId: string,
  seriesId: string,
  index: number,
  layout: ModuleInstanceLayout,
  usedNodeIds: Set<string>,
): { instance: ModuleInstance; nodes: GraphNode[]; edges: GraphEdge[] } {
  const nodeIdsByLocalId: Record<string, string> = {};
  const nodes = definition.nodes.map((node) => {
    const base = `${instanceId}_${node.type}`;
    const id = nextId(base, usedNodeIds);
    usedNodeIds.add(id);
    nodeIdsByLocalId[node.id] = id;
    return {
      ...clone(node),
      id,
      position: {
        x: layout.x + node.position.x,
        y: layout.y + node.position.y,
      },
    };
  });
  const edges = definition.edges.map((edge, edgeIndex) => ({
    ...clone(edge),
    id: `${instanceId}_edge_${edgeIndex + 1}`,
    source: nodeIdsByLocalId[edge.source],
    target: nodeIdsByLocalId[edge.target],
  }));
  return {
    instance: {
      id: instanceId,
      definitionId: definition.id,
      seriesId,
      index,
      nodeIdsByLocalId,
      overrides: {},
      layout,
    },
    nodes,
    edges,
  };
}

function linkInstances(
  definition: ModuleDefinition,
  sourceInstance: ModuleInstance,
  targetInstance: ModuleInstance,
): GraphEdge[] {
  const source = sourceInstance.nodeIdsByLocalId[definition.outputBinding.nodeId];
  return definition.inputBindings.map((binding, index) => ({
    id: `${sourceInstance.id}_to_${targetInstance.id}_${index + 1}`,
    source,
    target: targetInstance.nodeIdsByLocalId[binding.nodeId],
    sourceHandle: definition.outputBinding.handle,
    targetHandle: binding.handle,
  }));
}

export function createModuleFromSelection(
  project: ProjectGraph,
  selectedNodeIds: string[],
  name: string,
  repeatCount = 1,
): { project: ProjectGraph; seriesId: string; errors: string[] } {
  const validation = validateModuleSelection(project, selectedNodeIds);
  const count = Math.trunc(repeatCount);
  if (count < MIN_MODULE_REPEAT || count > MAX_MODULE_REPEAT) {
    validation.errors.push(`Repeat count must be between ${MIN_MODULE_REPEAT} and ${MAX_MODULE_REPEAT}.`);
  }
  if (!validation.ok || validation.errors.length > 0) {
    return { project, seriesId: '', errors: validation.errors };
  }

  const modules = clone(project.modules ?? createEmptyProjectModules());
  const definitionId = nextId('ModuleDefinition', modules.definitions.map((item) => item.id));
  const seriesId = nextId('ModuleSeries', modules.series.map((item) => item.id));
  const { definition, localByConcrete } = createDefinition(definitionId, name.trim() || 'Custom Module', validation);
  const firstLayout = boundsForNodes(validation.selectedNodes);
  const firstInstanceId = nextId('ModuleInstance', modules.instances.map((item) => item.id));
  const firstInstance: ModuleInstance = {
    id: firstInstanceId,
    definitionId,
    seriesId,
    index: 0,
    nodeIdsByLocalId: Object.fromEntries(
      Object.entries(localByConcrete).map(([concreteId, localId]) => [localId, concreteId]),
    ),
    overrides: {},
    layout: firstLayout,
  };

  const usedNodeIds = new Set(project.nodes.map((node) => node.id));
  const instances = [firstInstance];
  const addedNodes: GraphNode[] = [];
  const addedEdges: GraphEdge[] = [];
  for (let index = 1; index < count; index += 1) {
    const previous = instances[index - 1];
    const layout = {
      ...firstLayout,
      x: previous.layout.x + previous.layout.width + MODULE_GAP,
    };
    const instanceId = nextId('ModuleInstance', [
      ...modules.instances.map((item) => item.id),
      ...instances.map((item) => item.id),
    ]);
    const created = instantiateDefinition(definition, instanceId, seriesId, index, layout, usedNodeIds);
    instances.push(created.instance);
    addedNodes.push(...created.nodes);
    addedEdges.push(...created.edges, ...linkInstances(definition, previous, created.instance));
  }

  const tail = instances[instances.length - 1];
  const tailOutputId = tail.nodeIdsByLocalId[definition.outputBinding.nodeId];
  const outgoingIds = new Set(validation.outgoingEdges.map((edge) => edge.id));
  const edges = project.edges
    .filter((edge) => !outgoingIds.has(edge.id))
    .concat(
      addedEdges,
      validation.outgoingEdges.map((edge, index) => ({
        ...edge,
        id: `${seriesId}_out_${index + 1}`,
        source: tailOutputId,
        sourceHandle: definition.outputBinding.handle,
      })),
    );
  const series: ModuleSeries = {
    id: seriesId,
    label: name.trim() || 'Custom Module',
    definitionId,
    instanceIds: instances.map((instance) => instance.id),
  };

  return {
    project: {
      ...project,
      version: '3.3.0',
      metadata: { ...project.metadata, updatedAt: new Date().toISOString() },
      nodes: [...project.nodes, ...addedNodes],
      edges,
      modules: {
        ...modules,
        definitions: [...modules.definitions, definition],
        instances: [...modules.instances, ...instances],
        series: [...modules.series, series],
      },
    },
    seriesId,
    errors: [],
  };
}

export function setModuleSeriesCount(
  project: ProjectGraph,
  seriesId: string,
  requestedCount: number,
): { project: ProjectGraph; errors: string[] } {
  const count = Math.trunc(requestedCount);
  if (count < MIN_MODULE_REPEAT || count > MAX_MODULE_REPEAT) {
    return { project, errors: [`Repeat count must be between ${MIN_MODULE_REPEAT} and ${MAX_MODULE_REPEAT}.`] };
  }
  const modules = clone(project.modules ?? createEmptyProjectModules());
  const series = modules.series.find((item) => item.id === seriesId);
  const definition = series && modules.definitions.find((item) => item.id === series.definitionId);
  if (!series || !definition || series.instanceIds.length === 0) {
    return { project, errors: ['Module series metadata is incomplete.'] };
  }
  if (count === series.instanceIds.length) {
    return { project, errors: [] };
  }

  let nodes = clone(project.nodes);
  let edges = clone(project.edges);
  const instancesById = new Map(modules.instances.map((instance) => [instance.id, instance]));
  const currentInstances = series.instanceIds.map((id) => instancesById.get(id)).filter(Boolean) as ModuleInstance[];
  const currentMemberIds = new Set(currentInstances.flatMap((instance) => Object.values(instance.nodeIdsByLocalId)));
  const oldTail = currentInstances[currentInstances.length - 1];
  const oldTailOutput = oldTail.nodeIdsByLocalId[definition.outputBinding.nodeId];
  const externalOutgoing = edges.filter((edge) => edge.source === oldTailOutput && !currentMemberIds.has(edge.target));
  const externalOutgoingIds = new Set(externalOutgoing.map((edge) => edge.id));
  edges = edges.filter((edge) => !externalOutgoingIds.has(edge.id));

  if (count > currentInstances.length) {
    const usedNodeIds = new Set(nodes.map((node) => node.id));
    for (let index = currentInstances.length; index < count; index += 1) {
      const previous = currentInstances[index - 1];
      const layout = {
        ...previous.layout,
        x: previous.layout.x + previous.layout.width + MODULE_GAP,
      };
      const instanceId = nextId('ModuleInstance', modules.instances.map((item) => item.id));
      const created = instantiateDefinition(definition, instanceId, seriesId, index, layout, usedNodeIds);
      modules.instances.push(created.instance);
      currentInstances.push(created.instance);
      series.instanceIds.push(created.instance.id);
      nodes.push(...created.nodes);
      edges.push(...created.edges, ...linkInstances(definition, previous, created.instance));
    }
  } else {
    const removed = currentInstances.slice(count);
    const removedInstanceIds = new Set(removed.map((instance) => instance.id));
    const removedNodeIds = new Set(removed.flatMap((instance) => Object.values(instance.nodeIdsByLocalId)));
    nodes = nodes.filter((node) => !removedNodeIds.has(node.id));
    edges = edges.filter((edge) => !removedNodeIds.has(edge.source) && !removedNodeIds.has(edge.target));
    modules.instances = modules.instances.filter((instance) => !removedInstanceIds.has(instance.id));
    series.instanceIds = series.instanceIds.slice(0, count);
    currentInstances.splice(count);
  }

  const newTail = currentInstances[currentInstances.length - 1];
  const newTailOutput = newTail.nodeIdsByLocalId[definition.outputBinding.nodeId];
  edges.push(...externalOutgoing.map((edge) => ({
    ...edge,
    source: newTailOutput,
    sourceHandle: definition.outputBinding.handle,
  })));

  if (hasCycle(nodes, edges)) {
    return { project, errors: ['Changing the repeat count would create a cycle.'] };
  }
  const refreshedModules = refreshModuleLayouts(modules, nodes) ?? modules;
  return {
    project: {
      ...project,
      version: '3.3.0',
      metadata: { ...project.metadata, updatedAt: new Date().toISOString() },
      nodes,
      edges,
      modules: refreshedModules,
    },
    errors: [],
  };
}

/**
 * Adds module organization to concrete nodes that already exist in the graph.
 * Templates use this to keep the expanded DAG as the source of truth while
 * describing repeated blocks without cloning or rewiring them.
 */
export function organizeExistingModuleSeries(
  project: ProjectGraph,
  name: string,
  instanceNodeIdGroups: string[][],
  groupId?: string,
): { project: ProjectGraph; seriesId: string; errors: string[] } {
  if (instanceNodeIdGroups.length === 0) {
    return { project, seriesId: '', errors: ['A module series requires at least one instance.'] };
  }
  const validations = instanceNodeIdGroups.map((nodeIds) => validateModuleSelection(project, nodeIds));
  const errors = validations.flatMap((validation, index) =>
    validation.errors.map((error) => `Instance ${index + 1}: ${error}`));
  if (errors.length > 0) {
    return { project, seriesId: '', errors };
  }

  const modules = clone(project.modules ?? createEmptyProjectModules());
  const definitionId = nextId('ModuleDefinition', modules.definitions.map((item) => item.id));
  const seriesId = nextId('ModuleSeries', modules.series.map((item) => item.id));
  const { definition } = createDefinition(definitionId, name, validations[0]);
  const instances: ModuleInstance[] = [];

  for (const [index, validation] of validations.entries()) {
    if (
      validation.selectedNodes.length !== definition.nodes.length
      || validation.selectedNodes.some((node, nodeIndex) => node.type !== definition.nodes[nodeIndex].type)
    ) {
      return {
        project,
        seriesId: '',
        errors: [`Instance ${index + 1} does not match the node types in the first instance.`],
      };
    }
    const instanceId = nextId('ModuleInstance', [
      ...modules.instances.map((item) => item.id),
      ...instances.map((item) => item.id),
    ]);
    const nodeIdsByLocalId: Record<string, string> = {};
    const overrides: Record<string, Record<string, unknown>> = {};
    for (const [nodeIndex, concreteNode] of validation.selectedNodes.entries()) {
      const definitionNode = definition.nodes[nodeIndex];
      nodeIdsByLocalId[definitionNode.id] = concreteNode.id;
      const defaultParams = definitionNode.data.params;
      const changedParams = Object.fromEntries(
        Object.entries(concreteNode.data.params).filter(
          ([key, value]) => JSON.stringify(value) !== JSON.stringify(defaultParams[key]),
        ),
      );
      if (Object.keys(changedParams).length > 0) {
        overrides[definitionNode.id] = changedParams;
      }
    }
    instances.push({
      id: instanceId,
      definitionId,
      seriesId,
      index,
      nodeIdsByLocalId,
      overrides,
      layout: boundsForNodes(validation.selectedNodes),
      groupId,
    });
  }

  const series: ModuleSeries = {
    id: seriesId,
    label: name,
    definitionId,
    instanceIds: instances.map((instance) => instance.id),
  };
  return {
    project: {
      ...project,
      version: '3.3.0',
      modules: {
        ...modules,
        definitions: [...modules.definitions, definition],
        instances: [...modules.instances, ...instances],
        series: [...modules.series, series],
      },
    },
    seriesId,
    errors: [],
  };
}

export function ungroupModuleSeries(project: ProjectGraph, seriesId: string): ProjectGraph {
  const modules = clone(project.modules ?? createEmptyProjectModules());
  const series = modules.series.find((item) => item.id === seriesId);
  if (!series) return project;
  const removedInstanceIds = new Set(series.instanceIds);
  const referencedDefinitions = new Set(
    modules.series.filter((item) => item.id !== seriesId).map((item) => item.definitionId),
  );
  modules.series = modules.series.filter((item) => item.id !== seriesId);
  modules.instances = modules.instances.filter((instance) => !removedInstanceIds.has(instance.id));
  modules.groups = modules.groups
    .map((group) => ({ ...group, seriesIds: group.seriesIds.filter((id) => id !== seriesId) }))
    .filter((group) => group.seriesIds.length > 0);
  modules.definitions = modules.definitions.filter(
    (definition) => definition.id !== series.definitionId || referencedDefinitions.has(definition.id),
  );
  return {
    ...project,
    version: '3.3.0',
    metadata: { ...project.metadata, updatedAt: new Date().toISOString() },
    modules,
  };
}

function definitionFingerprint(definition: ModuleDefinition): string {
  const comparable = {
    ...definition,
    id: '',
    name: '',
  };
  return JSON.stringify(comparable);
}

export function exportModuleDefinition(project: ProjectGraph, definitionId: string): ModuleExportFile | null {
  const definition = project.modules?.definitions.find((item) => item.id === definitionId);
  if (!definition) return null;
  return {
    format: 'visual-model-builder-module',
    version: MODULE_FILE_VERSION,
    definition: clone(definition),
  };
}

export function importModuleDefinition(
  project: ProjectGraph,
  file: ModuleExportFile,
): { project: ProjectGraph; definitionId: string; errors: string[] } {
  if (file?.format !== 'visual-model-builder-module' || file.version !== MODULE_FILE_VERSION || !file.definition) {
    return { project, definitionId: '', errors: ['Unsupported module file.'] };
  }
  const modules = clone(project.modules ?? createEmptyProjectModules());
  const fingerprint = definitionFingerprint(file.definition);
  const identical = modules.definitions.find((item) => definitionFingerprint(item) === fingerprint);
  if (identical) {
    return { project, definitionId: identical.id, errors: [] };
  }
  const names = new Set(modules.definitions.map((item) => item.name));
  let name = file.definition.name;
  if (names.has(name)) {
    let index = 2;
    while (names.has(`${name} Imported ${index}`)) index += 1;
    name = `${name} Imported ${index}`;
  }
  const definition = {
    ...clone(file.definition),
    id: nextId('ModuleDefinition', modules.definitions.map((item) => item.id)),
    name,
  };
  modules.definitions.push(definition);
  return {
    project: {
      ...project,
      version: '3.3.0',
      metadata: { ...project.metadata, updatedAt: new Date().toISOString() },
      modules,
    },
    definitionId: definition.id,
    errors: [],
  };
}

export function insertModuleDefinitionAfterNode(
  project: ProjectGraph,
  definitionId: string,
  selectedNodeId: string,
): { project: ProjectGraph; seriesId: string; errors: string[] } {
  const modules = clone(project.modules ?? createEmptyProjectModules());
  const definition = modules.definitions.find((item) => item.id === definitionId);
  const selectedNode = project.nodes.find((node) => node.id === selectedNodeId);
  if (!definition || !selectedNode) {
    return { project, seriesId: '', errors: ['Select a model node before inserting the module.'] };
  }
  const selectedBehavior = getNodeBehavior(selectedNode.type);
  if (!selectedBehavior || selectedBehavior.template.category === 'train' || selectedNode.type === 'Output') {
    return { project, seriesId: '', errors: ['The module must be inserted after a model node.'] };
  }
  const modelNodeIds = new Set(
    project.nodes
      .filter((node) => getNodeBehavior(node.type)?.template.category !== 'train')
      .map((node) => node.id),
  );
  const outgoing = project.edges.filter(
    (edge) => edge.source === selectedNodeId && modelNodeIds.has(edge.target),
  );
  if (outgoing.length > 1) {
    return { project, seriesId: '', errors: ['The selected node may have at most one model downstream.'] };
  }

  const seriesId = nextId('ModuleSeries', modules.series.map((item) => item.id));
  const instanceId = nextId('ModuleInstance', modules.instances.map((item) => item.id));
  const definitionBounds = boundsForNodes(definition.nodes);
  const layout: ModuleInstanceLayout = {
    ...definitionBounds,
    x: selectedNode.position.x + 230,
    y: selectedNode.position.y - Math.max(0, definitionBounds.height / 2 - 80),
  };
  const created = instantiateDefinition(
    definition,
    instanceId,
    seriesId,
    0,
    layout,
    new Set(project.nodes.map((node) => node.id)),
  );
  const outputNodeId = created.instance.nodeIdsByLocalId[definition.outputBinding.nodeId];
  const removedEdgeIds = new Set(outgoing.map((edge) => edge.id));
  const boundaryEdges: GraphEdge[] = definition.inputBindings.map((binding, index) => ({
    id: `${instanceId}_input_${index + 1}`,
    source: selectedNodeId,
    target: created.instance.nodeIdsByLocalId[binding.nodeId],
    sourceHandle: 'output',
    targetHandle: binding.handle,
  }));
  boundaryEdges.push(...outgoing.map((edge, index) => ({
    ...edge,
    id: `${instanceId}_output_${index + 1}`,
    source: outputNodeId,
    sourceHandle: definition.outputBinding.handle,
  })));
  const series: ModuleSeries = {
    id: seriesId,
    label: definition.name,
    definitionId,
    instanceIds: [instanceId],
  };
  const nextProject: ProjectGraph = {
    ...project,
    version: '3.3.0',
    metadata: { ...project.metadata, updatedAt: new Date().toISOString() },
    nodes: [...project.nodes, ...created.nodes],
    edges: [
      ...project.edges.filter((edge) => !removedEdgeIds.has(edge.id)),
      ...created.edges,
      ...boundaryEdges,
    ],
    modules: {
      ...modules,
      instances: [...modules.instances, created.instance],
      series: [...modules.series, series],
    },
  };
  if (hasCycle(nextProject.nodes, nextProject.edges)) {
    return { project, seriesId: '', errors: ['Inserting this module would create a cycle.'] };
  }
  return { project: nextProject, seriesId, errors: [] };
}

export function findModuleInstanceForNode(project: ProjectGraph, nodeId: string): ModuleInstance | undefined {
  return project.modules?.instances.find((instance) => Object.values(instance.nodeIdsByLocalId).includes(nodeId));
}
