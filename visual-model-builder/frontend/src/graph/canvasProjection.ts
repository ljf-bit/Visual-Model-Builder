import type {
  GraphEdge,
  GraphNode,
  ModuleDefinition,
  ModuleGroup,
  ModuleInstance,
  ModuleInstanceLayout,
  ModuleViewState,
  ProjectGraph,
} from '../types';

export const STAGE_WIDTH = 360;
export const STAGE_HEIGHT = 210;
export const BLOCK_WIDTH = 190;
export const BLOCK_HEIGHT = 128;
export const GAP_WIDTH = 74;

const TOKEN_GAP = 42;
const SCOPE_GAP = 96;
const FOCUSED_MIN_WIDTH = 760;
const STACK_VISUAL_OUTSET = 14;
const TRAINING_NODE_TYPES = new Set(['Dataset', 'DataLoader', 'Loss', 'Optimizer', 'Metric', 'Trainer']);

export interface ProjectionScope {
  id: string;
  label: string;
  kind: 'group' | 'series';
  group?: ModuleGroup;
  seriesIds: string[];
  instanceIds: string[];
  memberIds: string[];
  layout: ModuleInstanceLayout;
}

export interface SemanticStack {
  id: string;
  kind: 'stage' | 'block';
  itemIds: string[];
  signature: string | null;
}

export interface CanvasProjection {
  nodes: GraphNode[];
  edges: GraphEdge[];
  scopes: ProjectionScope[];
  stageStacks: SemanticStack[];
  visibleActualNodeIds: Set<string>;
}

export interface CompactTranslationResult {
  nodes: GraphNode[];
  view: ModuleViewState;
}

type Position = GraphNode['position'];

interface BlockToken {
  id: string;
  kind: 'instance' | 'stack' | 'gap';
  instances: ModuleInstance[];
  width: number;
  stackId?: string;
}

interface TopToken {
  id: string;
  kind: 'scope' | 'stage-stack' | 'stage-gap' | 'active-scope';
  scopes: ProjectionScope[];
  width: number;
  stackId?: string;
  blockTokens?: BlockToken[];
}

function stableValue(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(stableValue);
  if (value && typeof value === 'object') {
    return Object.fromEntries(
      Object.entries(value as Record<string, unknown>)
        .sort(([left], [right]) => left.localeCompare(right))
        .map(([key, child]) => [key, stableValue(child)]),
    );
  }
  return value;
}

function stableStringify(value: unknown): string {
  return JSON.stringify(stableValue(value));
}

function unionBounds(layouts: ModuleInstanceLayout[]): ModuleInstanceLayout {
  const minX = Math.min(...layouts.map((layout) => layout.x));
  const minY = Math.min(...layouts.map((layout) => layout.y));
  const maxX = Math.max(...layouts.map((layout) => layout.x + layout.width));
  const maxY = Math.max(...layouts.map((layout) => layout.y + layout.height));
  return { x: minX, y: minY, width: maxX - minX, height: maxY - minY };
}

function topologicalRanks(project: ProjectGraph): Map<string, number> {
  const nodeOrder = new Map(project.nodes.map((node, index) => [node.id, index]));
  const indegree = new Map(project.nodes.map((node) => [node.id, 0]));
  const outgoing = new Map(project.nodes.map((node) => [node.id, [] as string[]]));
  for (const edge of project.edges) {
    if (!indegree.has(edge.source) || !indegree.has(edge.target)) continue;
    indegree.set(edge.target, (indegree.get(edge.target) ?? 0) + 1);
    outgoing.get(edge.source)?.push(edge.target);
  }
  const queue = project.nodes
    .filter((node) => indegree.get(node.id) === 0)
    .map((node) => node.id)
    .sort((left, right) => (nodeOrder.get(left) ?? 0) - (nodeOrder.get(right) ?? 0));
  const ordered: string[] = [];
  while (queue.length > 0) {
    const current = queue.shift()!;
    ordered.push(current);
    for (const target of outgoing.get(current) ?? []) {
      const next = (indegree.get(target) ?? 0) - 1;
      indegree.set(target, next);
      if (next === 0) {
        queue.push(target);
        queue.sort((left, right) => (nodeOrder.get(left) ?? 0) - (nodeOrder.get(right) ?? 0));
      }
    }
  }
  for (const node of project.nodes) {
    if (!ordered.includes(node.id)) ordered.push(node.id);
  }
  return new Map(ordered.map((id, index) => [id, index]));
}

export function buildProjectionScopes(project: ProjectGraph): ProjectionScope[] {
  const modules = project.modules;
  if (!modules) return [];
  const rankById = topologicalRanks(project);
  const seriesById = new Map(modules.series.map((series) => [series.id, series]));
  const instancesById = new Map(modules.instances.map((instance) => [instance.id, instance]));
  const groupedSeriesIds = new Set(modules.groups.flatMap((group) => group.seriesIds));
  const scopes: ProjectionScope[] = [];

  const instanceRank = (instance: ModuleInstance) => Math.min(
    ...Object.values(instance.nodeIdsByLocalId).map((nodeId) => rankById.get(nodeId) ?? Number.MAX_SAFE_INTEGER),
  );

  for (const group of modules.groups) {
    const instances = group.seriesIds
      .flatMap((seriesId) => seriesById.get(seriesId)?.instanceIds ?? [])
      .map((instanceId) => instancesById.get(instanceId))
      .filter((instance): instance is ModuleInstance => Boolean(instance))
      .sort((left, right) => instanceRank(left) - instanceRank(right) || left.index - right.index);
    if (instances.length === 0) continue;
    scopes.push({
      id: `group:${group.id}`,
      label: group.label,
      kind: 'group',
      group,
      seriesIds: [...group.seriesIds],
      instanceIds: instances.map((instance) => instance.id),
      memberIds: instances.flatMap((instance) => Object.values(instance.nodeIdsByLocalId)),
      layout: group.layout,
    });
  }

  for (const series of modules.series) {
    if (groupedSeriesIds.has(series.id)) continue;
    const instances = series.instanceIds
      .map((instanceId) => instancesById.get(instanceId))
      .filter((instance): instance is ModuleInstance => Boolean(instance))
      .sort((left, right) => instanceRank(left) - instanceRank(right) || left.index - right.index);
    if (instances.length === 0) continue;
    scopes.push({
      id: `series:${series.id}`,
      label: series.label,
      kind: 'series',
      seriesIds: [series.id],
      instanceIds: instances.map((instance) => instance.id),
      memberIds: instances.flatMap((instance) => Object.values(instance.nodeIdsByLocalId)),
      layout: unionBounds(instances.map((instance) => instance.layout)),
    });
  }

  return scopes.sort((left, right) => {
    const leftRank = Math.min(...left.memberIds.map((id) => rankById.get(id) ?? Number.MAX_SAFE_INTEGER));
    const rightRank = Math.min(...right.memberIds.map((id) => rankById.get(id) ?? Number.MAX_SAFE_INTEGER));
    return leftRank - rightRank;
  });
}

function definitionOrder(definition: ModuleDefinition): string[] {
  const indexById = new Map(definition.nodes.map((node, index) => [node.id, index]));
  const indegree = new Map(definition.nodes.map((node) => [node.id, 0]));
  const outgoing = new Map(definition.nodes.map((node) => [node.id, [] as string[]]));
  for (const edge of definition.edges) {
    if (!indegree.has(edge.source) || !indegree.has(edge.target)) continue;
    indegree.set(edge.target, (indegree.get(edge.target) ?? 0) + 1);
    outgoing.get(edge.source)?.push(edge.target);
  }
  const queue = definition.nodes
    .filter((node) => indegree.get(node.id) === 0)
    .map((node) => node.id)
    .sort((left, right) => (indexById.get(left) ?? 0) - (indexById.get(right) ?? 0));
  const result: string[] = [];
  while (queue.length > 0) {
    const current = queue.shift()!;
    result.push(current);
    for (const target of outgoing.get(current) ?? []) {
      const next = (indegree.get(target) ?? 0) - 1;
      indegree.set(target, next);
      if (next === 0) queue.push(target);
    }
  }
  return result;
}

export function getInstanceSemanticSignature(
  project: ProjectGraph,
  instance: ModuleInstance,
): string | null {
  const modules = project.modules;
  const definition = modules?.definitions.find((item) => item.id === instance.definitionId);
  if (!definition) return null;
  const concreteById = new Map(project.nodes.map((node) => [node.id, node]));
  const localById = new Map(definition.nodes.map((node) => [node.id, node]));
  const incomingByTarget = new Map(definition.nodes.map((node) => [node.id, [] as GraphEdge[]]));
  for (const edge of definition.edges) incomingByTarget.get(edge.target)?.push(edge);
  const inputBindingsByTarget = new Map<string, string[]>();
  for (const binding of definition.inputBindings) {
    const bucket = inputBindingsByTarget.get(binding.nodeId) ?? [];
    bucket.push(binding.handle);
    inputBindingsByTarget.set(binding.nodeId, bucket);
  }

  const fingerprints = new Map<string, string>();
  for (const localId of definitionOrder(definition)) {
    const localNode = localById.get(localId);
    const concreteId = instance.nodeIdsByLocalId[localId];
    const concrete = concreteById.get(concreteId);
    if (!localNode || !concrete || !Array.isArray(concrete.data.inferredOutputShape)) return null;
    const incoming = (incomingByTarget.get(localId) ?? []).map((edge) => ({
      targetHandle: edge.targetHandle ?? 'input',
      sourceHandle: edge.sourceHandle ?? 'output',
      source: fingerprints.get(edge.source) ?? `unresolved:${edge.source}`,
    }));
    for (const handle of inputBindingsByTarget.get(localId) ?? []) {
      incoming.push({ targetHandle: handle, sourceHandle: 'output', source: 'MODULE_INPUT' });
    }
    incoming.sort((left, right) => stableStringify(left).localeCompare(stableStringify(right)));
    fingerprints.set(localId, stableStringify({
      type: concrete.type,
      params: concrete.data.params,
      inputShape: concrete.data.inferredInputShape ?? null,
      inputShapes: concrete.data.inferredInputShapes ?? [],
      outputShape: concrete.data.inferredOutputShape,
      incoming,
    }));
  }

  const outputFingerprint = fingerprints.get(definition.outputBinding.nodeId);
  if (!outputFingerprint) return null;
  return stableStringify({
    output: { handle: definition.outputBinding.handle, fingerprint: outputFingerprint },
    nodes: [...fingerprints.values()].sort(),
  });
}

function directConnection(project: ProjectGraph, leftIds: Iterable<string>, rightIds: Iterable<string>): boolean {
  const left = new Set(leftIds);
  const right = new Set(rightIds);
  return project.edges.some((edge) => left.has(edge.source) && right.has(edge.target));
}

export function getScopeSemanticSignature(project: ProjectGraph, scope: ProjectionScope): string | null {
  const modules = project.modules;
  if (!modules) return null;
  const instancesById = new Map(modules.instances.map((instance) => [instance.id, instance]));
  const instances = scope.instanceIds
    .map((id) => instancesById.get(id))
    .filter((instance): instance is ModuleInstance => Boolean(instance));
  const signatures = instances.map((instance) => getInstanceSemanticSignature(project, instance));
  if (signatures.some((signature) => signature === null)) return null;
  const ownerByNode = new Map<string, number>();
  instances.forEach((instance, index) => {
    for (const nodeId of Object.values(instance.nodeIdsByLocalId)) ownerByNode.set(nodeId, index);
  });
  const links = project.edges.flatMap((edge) => {
    const source = ownerByNode.get(edge.source);
    const target = ownerByNode.get(edge.target);
    if (source === undefined || target === undefined || source === target) return [];
    return [{ source, target, sourceHandle: edge.sourceHandle ?? 'output', targetHandle: edge.targetHandle ?? 'input' }];
  });
  return stableStringify({ instances: signatures, links });
}

function groupConsecutive<T>(
  items: T[],
  getId: (item: T) => string,
  getSignature: (item: T) => string | null,
  connects: (left: T, right: T) => boolean,
  kind: SemanticStack['kind'],
): SemanticStack[] {
  const result: SemanticStack[] = [];
  for (const item of items) {
    const id = getId(item);
    const signature = getSignature(item);
    const previous = result[result.length - 1];
    const previousItem = previous
      ? items.find((candidate) => getId(candidate) === previous.itemIds[previous.itemIds.length - 1])
      : undefined;
    if (previous && previousItem && signature !== null && previous.signature === signature && connects(previousItem, item)) {
      previous.itemIds.push(id);
      previous.id = `${kind}-stack:${previous.itemIds[0]}:${id}`;
    } else {
      result.push({ id: `${kind}-stack:${id}:${id}`, kind, itemIds: [id], signature });
    }
  }
  return result;
}

export function buildStageStacks(project: ProjectGraph, scopes = buildProjectionScopes(project)): SemanticStack[] {
  const scopeById = new Map(scopes.map((scope) => [scope.id, scope]));
  return groupConsecutive(
    scopes,
    (scope) => scope.id,
    (scope) => scope.kind === 'group' ? getScopeSemanticSignature(project, scope) : null,
    (left, right) => directConnection(project, left.memberIds, right.memberIds),
    'stage',
  ).map((stack) => ({ ...stack, itemIds: stack.itemIds.filter((id) => scopeById.has(id)) }));
}

export function buildBlockStacks(project: ProjectGraph, scope: ProjectionScope): SemanticStack[] {
  const instancesById = new Map(project.modules?.instances.map((instance) => [instance.id, instance]) ?? []);
  const instances = scope.instanceIds
    .map((id) => instancesById.get(id))
    .filter((instance): instance is ModuleInstance => Boolean(instance));
  return groupConsecutive(
    instances,
    (instance) => instance.id,
    (instance) => getInstanceSemanticSignature(project, instance),
    (left, right) => directConnection(
      project,
      Object.values(left.nodeIdsByLocalId),
      Object.values(right.nodeIdsByLocalId),
    ),
    'block',
  );
}

function getDefinitionForInstance(project: ProjectGraph, instance: ModuleInstance | undefined): ModuleDefinition | undefined {
  return project.modules?.definitions.find((definition) => definition.id === instance?.definitionId);
}

function positionFor(view: ModuleViewState, itemId: string, fallback: Position): Position {
  const saved = view.compactPositions?.[itemId];
  return saved ? { ...saved } : fallback;
}

function scopeY(scope: ProjectionScope): number {
  return scope.layout.y + Math.max(0, (scope.layout.height - STAGE_HEIGHT) / 2);
}

function proxyNode(id: string, type: string, position: Position, label: string, data: Record<string, unknown>): GraphNode {
  return { id, type, position, data: { label, params: {}, ...data } };
}

function memberIdsForInstances(instances: ModuleInstance[]): string[] {
  return instances.flatMap((instance) => Object.values(instance.nodeIdsByLocalId));
}

function defaultInstancePositions(scopePosition: Position, instances: ModuleInstance[]): Record<string, Position> {
  return Object.fromEntries(instances.map((instance, index) => [
    instance.id,
    { x: scopePosition.x + index * (BLOCK_WIDTH + TOKEN_GAP), y: scopePosition.y + 58 },
  ]));
}

function instancePositionsFor(
  view: ModuleViewState,
  scopePosition: Position,
  instances: ModuleInstance[],
): Record<string, Position> {
  const defaults = defaultInstancePositions(scopePosition, instances);
  return Object.fromEntries(instances.map((instance) => [
    instance.id,
    positionFor(view, instance.id, defaults[instance.id]),
  ]));
}

function samePosition(left: Position | undefined, right: Position): boolean {
  return left?.x === right.x && left.y === right.y;
}

/**
 * Capture stable compact anchors for every semantic scope and module instance.
 * Existing anchors always win; missing anchors are generated once from the
 * current topology so later full-DAG layout refreshes cannot move neighbours.
 */
export function initializeCompactView(
  project: ProjectGraph,
  requestedView: ModuleViewState,
): ModuleViewState {
  const modules = project.modules;
  if (!modules) return requestedView;
  const scopes = buildProjectionScopes(project);
  if (scopes.length === 0) return requestedView;
  const instancesById = new Map(modules.instances.map((instance) => [instance.id, instance]));
  const compactPositions = { ...requestedView.compactPositions };
  let fallbackX = Math.min(...scopes.map((scope) => scope.layout.x));

  for (const scope of scopes) {
    const scopePosition = compactPositions[scope.id] ?? {
      x: fallbackX,
      y: scopeY(scope),
    };
    compactPositions[scope.id] = scopePosition;
    const instances = scope.instanceIds
      .map((instanceId) => instancesById.get(instanceId))
      .filter((instance): instance is ModuleInstance => Boolean(instance));
    const defaults = defaultInstancePositions(scopePosition, instances);
    for (const instance of instances) {
      compactPositions[instance.id] ??= defaults[instance.id];
    }
    fallbackX += STAGE_WIDTH + SCOPE_GAP;
  }

  const currentEntries = Object.entries(requestedView.compactPositions);
  const unchanged = currentEntries.length === Object.keys(compactPositions).length
    && Object.entries(compactPositions).every(([id, position]) => samePosition(requestedView.compactPositions[id], position));
  return unchanged ? requestedView : { ...requestedView, compactPositions };
}

export function initializeProjectCompactView(project: ProjectGraph): ProjectGraph {
  if (!project.modules) return project;
  const view = initializeCompactView(project, project.modules.view);
  return view === project.modules.view
    ? project
    : { ...project, modules: { ...project.modules, view } };
}

/**
 * Persist the projected positions of ordinary nodes that follow the final
 * module scope. Capturing every visible tail node before applying an update
 * prevents a dragged node from becoming a new layout baseline and shifting
 * all of its downstream neighbours.
 */
export function captureCompactNodePositions(
  view: ModuleViewState,
  projectedNodes: Iterable<GraphNode>,
  updatesByNodeId: Record<string, Position> = {},
): ModuleViewState {
  const compactPositions = { ...view.compactPositions };
  const compactKeyByNodeId = new Map<string, string>();

  for (const node of projectedNodes) {
    const compactPositionKey = node.data.compactPositionKey;
    if (typeof compactPositionKey !== 'string') continue;
    compactKeyByNodeId.set(node.id, compactPositionKey);
    compactPositions[compactPositionKey] ??= { ...node.position };
  }

  for (const [nodeId, position] of Object.entries(updatesByNodeId)) {
    const compactPositionKey = compactKeyByNodeId.get(nodeId);
    if (compactPositionKey) compactPositions[compactPositionKey] = { ...position };
  }

  return { ...view, compactPositions };
}

function dragData(
  memberIds: string[],
  itemOrigins: Record<string, Position>,
  projectionOrigin: Position,
): Record<string, unknown> {
  return {
    dragMemberIds: memberIds,
    dragItemOrigins: itemOrigins,
    projectionOrigin,
  };
}

export function translateCompactItems(
  project: ProjectGraph,
  memberIds: Iterable<string>,
  itemOrigins: Record<string, Position>,
  from: Position,
  to: Position,
): CompactTranslationResult | null {
  const modules = project.modules;
  if (!modules) return null;
  const members = new Set(memberIds);
  if (members.size === 0) return null;
  const dx = to.x - from.x;
  const dy = to.y - from.y;
  const nodes = project.nodes.map((node) => members.has(node.id)
    ? { ...node, position: { x: node.position.x + dx, y: node.position.y + dy } }
    : node);
  const compactPositions = { ...modules.view.compactPositions };
  for (const [itemId, origin] of Object.entries(itemOrigins)) {
    compactPositions[itemId] = { x: origin.x + dx, y: origin.y + dy };
  }
  return { nodes, view: { ...modules.view, compactPositions } };
}

function blockTokensForScope(
  project: ProjectGraph,
  scope: ProjectionScope,
  view: ModuleViewState,
): BlockToken[] {
  const instancesById = new Map(project.modules?.instances.map((instance) => [instance.id, instance]) ?? []);
  const stackRuns = buildBlockStacks(project, scope);
  const tokens: BlockToken[] = [];
  for (const run of stackRuns) {
    const instances = run.itemIds
      .map((id) => instancesById.get(id))
      .filter((instance): instance is ModuleInstance => Boolean(instance));
    if (instances.length <= 1) {
      tokens.push({ id: `projection-instance:${instances[0].id}`, kind: 'instance', instances, width: BLOCK_WIDTH });
      continue;
    }
    const expanded = view.expandedBlockStackId === run.id
      || (
        view.level === 'instance'
        && typeof view.focusedInstanceId === 'string'
        && run.itemIds.includes(view.focusedInstanceId)
      );
    if (!expanded) {
      tokens.push({ id: `projection-${run.id}`, kind: 'stack', instances, width: BLOCK_WIDTH, stackId: run.id });
      continue;
    }
    const first = instances[0];
    const last = instances[instances.length - 1];
    tokens.push({ id: `projection-instance:${first.id}`, kind: 'instance', instances: [first], width: BLOCK_WIDTH });
    if (instances.length > 2) {
      tokens.push({
        id: `projection-block-gap:${first.id}:${last.id}`,
        kind: 'gap',
        instances: instances.slice(1, -1),
        width: GAP_WIDTH,
      });
    }
    tokens.push({ id: `projection-instance:${last.id}`, kind: 'instance', instances: [last], width: BLOCK_WIDTH });
  }
  return tokens.map((token) => ({
    ...token,
    width: token.kind === 'instance'
      && view.level === 'instance'
      && token.instances[0]?.id === view.focusedInstanceId
      ? Math.max(FOCUSED_MIN_WIDTH, token.instances[0].layout.width)
      : token.width,
  }));
}

function tokenChainWidth(tokens: Array<{ width: number }>, gap = TOKEN_GAP + STACK_VISUAL_OUTSET): number {
  return tokens.reduce((sum, token) => sum + token.width, 0) + Math.max(0, tokens.length - 1) * gap;
}

function splitStack(stack: SemanticStack, activeId: string | null): Array<{ kind: 'stack' | 'item' | 'gap'; itemIds: string[]; id: string }> {
  if (activeId && stack.itemIds.includes(activeId)) {
    const index = stack.itemIds.indexOf(activeId);
    const result: Array<{ kind: 'stack' | 'item' | 'gap'; itemIds: string[]; id: string }> = [];
    const before = stack.itemIds.slice(0, index);
    const after = stack.itemIds.slice(index + 1);
    if (before.length > 0) result.push({ kind: 'stack', itemIds: before, id: `stage-stack:${before[0]}:${before[before.length - 1]}` });
    result.push({ kind: 'item', itemIds: [activeId], id: `stage-item:${activeId}` });
    if (after.length > 0) result.push({ kind: 'stack', itemIds: after, id: `stage-stack:${after[0]}:${after[after.length - 1]}` });
    return result;
  }
  if (stack.itemIds.length === 1) return [{ kind: 'item', itemIds: stack.itemIds, id: `stage-item:${stack.itemIds[0]}` }];
  return [{ kind: 'stack', itemIds: stack.itemIds, id: stack.id }];
}

function topTokensForView(
  project: ProjectGraph,
  scopes: ProjectionScope[],
  stageStacks: SemanticStack[],
  view: ModuleViewState,
): TopToken[] {
  const scopeById = new Map(scopes.map((scope) => [scope.id, scope]));
  const tokens: TopToken[] = [];
  for (const stack of stageStacks) {
    const activeId = view.level === 'blocks' || view.level === 'instance' ? view.scopeId : null;
    if (!activeId && stack.itemIds.length > 1 && view.expandedStageStackId === stack.id) {
      const first = scopeById.get(stack.itemIds[0]);
      const last = scopeById.get(stack.itemIds[stack.itemIds.length - 1]);
      if (first) tokens.push({ id: `projection-scope:${first.id}`, kind: 'scope', scopes: [first], width: STAGE_WIDTH });
      if (stack.itemIds.length > 2) {
        const middle = stack.itemIds.slice(1, -1).map((id) => scopeById.get(id)).filter((scope): scope is ProjectionScope => Boolean(scope));
        tokens.push({ id: `projection-stage-gap:${stack.id}`, kind: 'stage-gap', scopes: middle, width: GAP_WIDTH, stackId: stack.id });
      }
      if (last) tokens.push({ id: `projection-scope:${last.id}`, kind: 'scope', scopes: [last], width: STAGE_WIDTH });
      continue;
    }
    for (const segment of splitStack(stack, activeId)) {
      const segmentScopes = segment.itemIds.map((id) => scopeById.get(id)).filter((scope): scope is ProjectionScope => Boolean(scope));
      if (segment.kind === 'stack') {
        tokens.push({ id: `projection-${segment.id}`, kind: 'stage-stack', scopes: segmentScopes, width: STAGE_WIDTH, stackId: stack.id });
      } else if (segment.kind === 'item') {
        const scope = segmentScopes[0];
        if (!scope) continue;
        if (scope.id === activeId) {
          const blockTokens = blockTokensForScope(project, scope, view);
          tokens.push({
            id: `projection-active:${scope.id}`,
            kind: 'active-scope',
            scopes: [scope],
            width: Math.max(STAGE_WIDTH, tokenChainWidth(blockTokens)),
            blockTokens,
          });
        } else {
          tokens.push({ id: `projection-scope:${scope.id}`, kind: 'scope', scopes: [scope], width: STAGE_WIDTH });
        }
      }
    }
  }
  return tokens;
}

function moduleViewStructureKey(view: ModuleViewState): string {
  return [
    view.level,
    view.scopeId ?? '',
    view.focusedInstanceId ?? '',
    view.expandedStageStackId ?? '',
    view.expandedBlockStackId ?? '',
  ].join('|');
}

function shiftTokenAnchors(
  compactPositions: Record<string, Position>,
  token: TopToken,
  dx: number,
  dy: number,
  instancesById: Map<string, ModuleInstance>,
): void {
  if (dx === 0 && dy === 0) return;
  for (const scope of token.scopes) {
    const scopePosition = compactPositions[scope.id];
    if (scopePosition) {
      compactPositions[scope.id] = { x: scopePosition.x + dx, y: scopePosition.y + dy };
    }
    for (const instanceId of scope.instanceIds) {
      if (!instancesById.has(instanceId)) continue;
      const instancePosition = compactPositions[instanceId];
      if (instancePosition) {
        compactPositions[instanceId] = {
          x: instancePosition.x + dx,
          y: instancePosition.y + dy,
        };
      }
    }
  }
}

function reflowCompactView(project: ProjectGraph, requestedView: ModuleViewState): ModuleViewState {
  const modules = project.modules;
  if (!modules || requestedView.level === 'full') return requestedView;
  const scopes = buildProjectionScopes(project);
  const stageStacks = buildStageStacks(project, scopes);
  const topTokens = topTokensForView(project, scopes, stageStacks, requestedView);
  const instancesById = new Map(modules.instances.map((instance) => [instance.id, instance]));
  const compactPositions = { ...requestedView.compactPositions };
  let previousRight: number | null = null;

  for (const token of topTokens) {
    const representative = token.scopes[0];
    if (!representative) continue;
    const saved = compactPositions[representative.id] ?? {
      x: representative.layout.x,
      y: scopeY(representative),
    };
    const minimumX: number = previousRight === null ? saved.x : previousRight + SCOPE_GAP + STACK_VISUAL_OUTSET;
    const position: Position = token.kind === 'stage-gap'
      ? { x: minimumX, y: saved.y }
      : { x: Math.max(saved.x, minimumX), y: saved.y };

    if (token.kind !== 'stage-gap') {
      shiftTokenAnchors(compactPositions, token, position.x - saved.x, position.y - saved.y, instancesById);
    }

    if (token.kind === 'active-scope') {
      let blockX = position.x;
      const blockY = position.y + 58;
      for (const blockToken of token.blockTokens ?? []) {
        if (blockToken.kind !== 'gap') {
          const first = blockToken.instances[0];
          const firstSaved = compactPositions[first.id] ?? { x: blockX, y: blockY };
          const dx = blockX - firstSaved.x;
          const dy = blockY - firstSaved.y;
          for (const instance of blockToken.instances) {
            const instancePosition = compactPositions[instance.id] ?? firstSaved;
            compactPositions[instance.id] = {
              x: instancePosition.x + dx,
              y: instancePosition.y + dy,
            };
          }
        }
        blockX += blockToken.width + TOKEN_GAP + STACK_VISUAL_OUTSET;
      }
    }

    previousRight = position.x + token.width;
  }

  return { ...requestedView, compactPositions };
}

/** Apply the one-time collision reflow reserved for structural view changes. */
export function prepareModuleViewTransition(
  project: ProjectGraph,
  requestedView: ModuleViewState,
): ModuleViewState {
  const initialized = initializeCompactView(project, requestedView);
  const current = project.modules?.view;
  if (!current || moduleViewStructureKey(current) === moduleViewStructureKey(initialized)) {
    return initialized;
  }
  return reflowCompactView(project, initialized);
}

export function buildCanvasProjection(project: ProjectGraph, view: ModuleViewState): CanvasProjection {
  const scopes = buildProjectionScopes(project);
  const stageStacks = buildStageStacks(project, scopes);
  if (view.level === 'full' || scopes.length === 0 || !project.modules) {
    return {
      nodes: project.nodes.map((node) => ({ ...node, position: { ...node.position } })),
      edges: project.edges.map((edge) => ({ ...edge })),
      scopes,
      stageStacks,
      visibleActualNodeIds: new Set(project.nodes.map((node) => node.id)),
    };
  }

  const modules = project.modules;
  const layoutView = initializeCompactView(project, view);
  const instancesById = new Map(modules.instances.map((instance) => [instance.id, instance]));
  const seriesById = new Map(modules.series.map((series) => [series.id, series]));
  const nodeById = new Map(project.nodes.map((node) => [node.id, node]));
  const rankById = topologicalRanks(project);
  const memberToScope = new Map<string, ProjectionScope>();
  for (const scope of scopes) for (const memberId of scope.memberIds) memberToScope.set(memberId, scope);

  const topTokens = topTokensForView(project, scopes, stageStacks, layoutView);
  const displayByMember = new Map<string, string>();
  const visibleActualNodeIds = new Set<string>();
  const nodes: GraphNode[] = [];
  const topPositions = new Map<string, Position>();
  let previousTopRight: number | null = null;
  for (const token of topTokens) {
    const representative = token.scopes[0];
    const fallback = positionFor(layoutView, representative.id, {
      x: representative.layout.x,
      y: scopeY(representative),
    });
    const position: Position = token.kind === 'stage-gap'
      ? {
          x: previousTopRight === null ? fallback.x : previousTopRight + SCOPE_GAP + STACK_VISUAL_OUTSET,
          y: fallback.y,
        }
      : fallback;
    topPositions.set(token.id, position);
    previousTopRight = position.x + token.width;
  }

  for (const node of project.nodes) {
    if (memberToScope.has(node.id)) continue;
    visibleActualNodeIds.add(node.id);
    nodes.push({ ...node, position: { ...node.position }, data: { ...node.data, projectionOrigin: node.position } });
  }

  for (const token of topTokens) {
    const position = topPositions.get(token.id)!;
    const representative = token.scopes[0];
    if (token.kind === 'stage-gap') {
      nodes.push(proxyNode(token.id, 'ProjectionGap', { x: position.x, y: position.y + 58 }, '…', {
        gapKind: 'stage',
        count: token.scopes.length,
      }));
      for (const scope of token.scopes) for (const memberId of scope.memberIds) displayByMember.set(memberId, token.id);
      continue;
    }

    if (token.kind === 'stage-stack') {
      const allInstances = token.scopes.flatMap((scope) => scope.instanceIds.map((id) => instancesById.get(id)))
        .filter((instance): instance is ModuleInstance => Boolean(instance));
      const itemOrigins: Record<string, Position> = {};
      token.scopes.forEach((scope, scopeIndex) => {
        const scopeOrigin = positionFor(layoutView, scope.id, {
          x: position.x + scopeIndex * (STAGE_WIDTH + SCOPE_GAP),
          y: position.y,
        });
        itemOrigins[scope.id] = scopeOrigin;
        Object.assign(itemOrigins, instancePositionsFor(
          layoutView,
          scopeOrigin,
          scope.instanceIds.map((id) => instancesById.get(id)).filter((instance): instance is ModuleInstance => Boolean(instance)),
        ));
      });
      const firstInstance = allInstances[0];
      const definition = getDefinitionForInstance(project, firstInstance);
      const memberIds = token.scopes.flatMap((scope) => scope.memberIds);
      nodes.push(proxyNode(token.id, 'StageStack', position, representative.label, {
        stackId: token.stackId,
        scopeIds: token.scopes.map((scope) => scope.id),
        seriesId: representative.seriesIds[0] ?? '',
        seriesIds: token.scopes.flatMap((scope) => scope.seriesIds),
        repeatCount: token.scopes.length,
        firstLabel: token.scopes[0].label,
        lastLabel: token.scopes[token.scopes.length - 1].label,
        definition,
        errorCount: memberIds.reduce((sum, id) => sum + (nodeById.get(id)?.data.errors?.length ?? 0), 0),
        ...dragData(memberIds, itemOrigins, position),
      }));
      for (const memberId of memberIds) displayByMember.set(memberId, token.id);
      continue;
    }

    if (token.kind === 'scope') {
      const instances = representative.instanceIds.map((id) => instancesById.get(id))
        .filter((instance): instance is ModuleInstance => Boolean(instance));
      const firstInstance = instances[0];
      const definition = getDefinitionForInstance(project, firstInstance);
      const itemOrigins = {
        [representative.id]: position,
        ...instancePositionsFor(layoutView, position, instances),
      };
      nodes.push(proxyNode(token.id, 'StageSummary', position, representative.label, {
        scopeId: representative.id,
        seriesId: representative.seriesIds[0] ?? '',
        seriesIds: representative.seriesIds,
        repeatCount: representative.instanceIds.length,
        definitionId: definition?.id ?? '',
        definition,
        errorCount: representative.memberIds.reduce((sum, id) => sum + (nodeById.get(id)?.data.errors?.length ?? 0), 0),
        ...dragData(representative.memberIds, itemOrigins, position),
      }));
      for (const memberId of representative.memberIds) displayByMember.set(memberId, token.id);
      continue;
    }

    const blockTokens = token.blockTokens ?? [];
    const allScopeInstances = representative.instanceIds.map((id) => instancesById.get(id))
      .filter((instance): instance is ModuleInstance => Boolean(instance));
    const instanceDefaults = defaultInstancePositions(position, allScopeInstances);
    let blockFallbackX = position.x;
    for (const blockToken of blockTokens) {
      const first = blockToken.instances[0];
      const blockFallback = { x: blockFallbackX, y: position.y + 58 };
      const blockPosition = blockToken.kind === 'gap' ? blockFallback : positionFor(layoutView, first.id, blockFallback);
      blockFallbackX += blockToken.width + TOKEN_GAP + STACK_VISUAL_OUTSET;

      if (blockToken.kind === 'gap') {
        nodes.push(proxyNode(blockToken.id, 'ProjectionGap', blockPosition, '…', {
          scopeId: representative.id,
          gapKind: 'block',
          count: blockToken.instances.length,
        }));
        for (const memberId of memberIdsForInstances(blockToken.instances)) displayByMember.set(memberId, blockToken.id);
        continue;
      }

      if (blockToken.kind === 'stack') {
        const memberIds = memberIdsForInstances(blockToken.instances);
        const itemOrigins = Object.fromEntries(blockToken.instances.map((instance) => [
          instance.id,
          positionFor(layoutView, instance.id, instanceDefaults[instance.id]),
        ]));
        const definition = getDefinitionForInstance(project, first);
        const series = seriesById.get(first.seriesId);
        nodes.push(proxyNode(blockToken.id, 'BlockStack', blockPosition, definition?.name ?? series?.label ?? 'Block', {
          scopeId: representative.id,
          stackId: blockToken.stackId,
          instanceIds: blockToken.instances.map((instance) => instance.id),
          seriesId: first.seriesId,
          repeatCount: blockToken.instances.length,
          firstIndex: representative.instanceIds.indexOf(first.id),
          lastIndex: representative.instanceIds.indexOf(blockToken.instances[blockToken.instances.length - 1].id),
          overrideCount: blockToken.instances.reduce((sum, instance) => sum + Object.keys(instance.overrides).length, 0),
          errorCount: memberIds.reduce((sum, id) => sum + (nodeById.get(id)?.data.errors?.length ?? 0), 0),
          ...dragData(memberIds, itemOrigins, blockPosition),
        }));
        for (const memberId of memberIds) displayByMember.set(memberId, blockToken.id);
        continue;
      }

      const instance = first;
      const definition = getDefinitionForInstance(project, instance);
      const series = seriesById.get(instance.seriesId);
      const isFocused = layoutView.level === 'instance' && instance.id === layoutView.focusedInstanceId;
      if (isFocused) {
        for (const memberId of Object.values(instance.nodeIdsByLocalId)) {
          const member = nodeById.get(memberId);
          if (!member) continue;
          visibleActualNodeIds.add(memberId);
          displayByMember.set(memberId, memberId);
          nodes.push({
            ...member,
            position: {
              x: blockPosition.x + member.position.x - instance.layout.x,
              y: blockPosition.y + member.position.y - instance.layout.y,
            },
            data: {
              ...member.data,
              projectionOrigin: member.position,
              focusedInstanceId: instance.id,
              scopeId: representative.id,
            },
          });
        }
      } else {
        const memberIds = Object.values(instance.nodeIdsByLocalId);
        nodes.push(proxyNode(blockToken.id, 'BlockCard', blockPosition, definition?.name ?? series?.label ?? 'Block', {
          scopeId: representative.id,
          seriesId: instance.seriesId,
          instanceId: instance.id,
          instanceIds: [instance.id],
          instanceIndex: representative.instanceIds.indexOf(instance.id),
          repeatCount: representative.instanceIds.length,
          overrideCount: Object.keys(instance.overrides).length,
          errorCount: memberIds.reduce((sum, id) => sum + (nodeById.get(id)?.data.errors?.length ?? 0), 0),
          ...dragData(memberIds, { [instance.id]: positionFor(layoutView, instance.id, instanceDefaults[instance.id]) }, blockPosition),
        }));
        for (const memberId of memberIds) displayByMember.set(memberId, blockToken.id);
      }
    }
  }

  const memberRanks = [...memberToScope.keys()].map((id) => rankById.get(id) ?? -1);
  const minMemberRank = Math.min(...memberRanks);
  const maxMemberRank = Math.max(...memberRanks);
  const tailNodes = project.nodes.filter((node) =>
    !memberToScope.has(node.id)
    && !TRAINING_NODE_TYPES.has(node.type)
    && (rankById.get(node.id) ?? -1) > maxMemberRank,
  );
  if (tailNodes.length > 0) {
    const topLevelGap = SCOPE_GAP + STACK_VISUAL_OUTSET;
    const currentWidth = tokenChainWidth(topTokens.map((token) => ({ width: token.width })), topLevelGap);
    const headNodes = project.nodes.filter((node) =>
      !memberToScope.has(node.id)
      && !TRAINING_NODE_TYPES.has(node.type)
      && (rankById.get(node.id) ?? Number.MAX_SAFE_INTEGER) < minMemberRank,
    );
    const compactFlowStart = headNodes.length > 0
      ? Math.max(...headNodes.map((node) => node.position.x + 190)) + SCOPE_GAP
      : Math.min(...scopes.map((scope) => layoutView.compactPositions[scope.id]?.x ?? scope.layout.x));
    const minTailX = Math.min(...tailNodes.map((node) => node.position.x));
    const tailStart = compactFlowStart + currentWidth + SCOPE_GAP;
    const tailIds = new Set(tailNodes.map((node) => node.id));
    for (const node of nodes) {
      if (!tailIds.has(node.id)) continue;
      const compactPositionKey = `node:${node.id}`;
      const fallback = {
        x: tailStart + node.position.x - minTailX,
        y: node.position.y,
      };
      node.position = positionFor(layoutView, compactPositionKey, fallback);
      node.data = { ...node.data, compactPositionKey };
    }
  }

  const edgeKeys = new Set<string>();
  const edges: GraphEdge[] = [];
  for (const edge of project.edges) {
    const source = displayByMember.get(edge.source) ?? edge.source;
    const target = displayByMember.get(edge.target) ?? edge.target;
    if (source === target) continue;
    const sourceHandle = source !== edge.source ? 'output' : edge.sourceHandle ?? 'output';
    const targetHandle = target !== edge.target ? 'input' : edge.targetHandle ?? 'input';
    const key = `${source}|${sourceHandle}|${target}|${targetHandle}`;
    if (edgeKeys.has(key)) continue;
    edgeKeys.add(key);
    edges.push({ id: `projection-edge:${edges.length + 1}`, source, target, sourceHandle, targetHandle });
  }

  return { nodes, edges, scopes, stageStacks, visibleActualNodeIds };
}

export function getProjectionStructureKey(
  project: ProjectGraph,
  view: ModuleViewState,
  projection: CanvasProjection,
): string {
  return [
    project.metadata.createdAt,
    view.level,
    view.scopeId ?? '',
    view.focusedInstanceId ?? '',
    view.expandedStageStackId ?? '',
    view.expandedBlockStackId ?? '',
    projection.nodes.map((node) => `${node.id}:${node.type}`).join('|'),
    projection.edges.map((edge) => `${edge.source}>${edge.target}`).join('|'),
  ].join('::');
}
