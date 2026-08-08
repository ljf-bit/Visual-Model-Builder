import { getNodeBehavior } from '../registry';
import type { GraphEdge, GraphNode, ModuleGroup, ProjectGraph } from '../types';
import { getNextNodeId } from './graphUtils';
import { createEmptyProjectModules, organizeExistingModuleSeries } from './moduleOperations';

export type ProjectTemplateId = 'residual-cnn' | 'resnet-18' | 'stage-stack-demo';

type TemplateBuilder = {
  nodes: GraphNode[];
  edges: GraphEdge[];
  addNode: (type: string, x: number, y: number, params?: Record<string, unknown>) => string;
  connect: (source: string, target: string, targetHandle?: string) => void;
};

function createBuilder(idPrefix: string): TemplateBuilder {
  const nodes: GraphNode[] = [];
  const edges: GraphEdge[] = [];
  const nodeTypeCounts = new Map<string, number>();
  const addNode = (type: string, x: number, y: number, params: Record<string, unknown> = {}) => {
    const behavior = getNodeBehavior(type);
    if (!behavior) {
      throw new Error(`Unknown template node type: ${type}`);
    }
    const nextTypeCount = (nodeTypeCounts.get(type) ?? 0) + 1;
    nodeTypeCounts.set(type, nextTypeCount);
    // Project templates replace the whole canvas. Namespacing their IDs prevents
    // React Flow from reusing cached internals from the starter graph's Input_1,
    // Conv2d_1, and other same-named nodes during that replacement.
    const id = `${idPrefix}_${type}_${nextTypeCount}`;
    nodes.push({
      id,
      type,
      position: { x, y },
      data: {
        label: behavior.template.displayName,
        type,
        params: { ...behavior.defaultData(), ...params },
        inferredInputShape: null,
        inferredInputShapes: [],
        inferredOutputShape: null,
        errors: [],
      },
    });
    return id;
  };
  const connect = (source: string, target: string, targetHandle = 'input') => {
    edges.push({
      id: `e-${edges.length + 1}`,
      source,
      target,
      sourceHandle: 'output',
      targetHandle,
    });
  };
  return { nodes, edges, addNode, connect };
}

function appendTrainingPipeline(builder: TemplateBuilder, inputId: string, outputId: string, imageSize: number) {
  const { addNode, connect } = builder;
  const dataset = addNode('Dataset', 0, 560, {
    datasetMode: 'builtin',
    datasetName: 'FakeData',
    imageSize,
    colorMode: 'rgb',
    numClasses: 10,
    taskType: 'classification',
  });
  const dataloader = addNode('DataLoader', 230, 560, { batchSize: 16, shuffle: true, numWorkers: 0 });
  const loss = addNode('Loss', 1040, 560, { lossType: 'CrossEntropyLoss' });
  const optimizer = addNode('Optimizer', 800, 700, { optimizerType: 'Adam', lr: 0.001, weightDecay: 0 });
  const metric = addNode('Metric', 1040, 700, { metricType: 'AllClassificationMetrics' });
  const trainer = addNode('Trainer', 1280, 620, { epochs: 1, device: 'auto', logInterval: 1, validateEveryEpoch: true });
  connect(dataset, dataloader);
  connect(dataloader, inputId);
  connect(outputId, loss);
  connect(loss, trainer);
  connect(optimizer, trainer);
  connect(metric, trainer);
}

function finalizeProject(name: string, builder: TemplateBuilder): ProjectGraph {
  const now = new Date().toISOString();
  return {
    version: '3.3.0',
    metadata: { name, createdAt: now, updatedAt: now },
    nodes: builder.nodes,
    edges: builder.edges,
    modules: createEmptyProjectModules(),
  };
}

export function createResidualCnnProject(): ProjectGraph {
  const builder = createBuilder('ResidualCNN');
  const { addNode, connect } = builder;
  const input = addNode('Input', 0, 80, { inputShape: [3, 32, 32] });
  const stemConv = addNode('Conv2d', 210, 80, { in_channels: 3, out_channels: 16, kernel_size: 3, padding: 1 });
  const stemBn = addNode('BatchNorm2d', 420, 80, { num_features: 16 });
  const stemRelu = addNode('ReLU', 630, 80);
  const conv1 = addNode('Conv2d', 840, 0, { in_channels: 16, out_channels: 16, kernel_size: 3, padding: 1, bias: false });
  const bn1 = addNode('BatchNorm2d', 1050, 0, { num_features: 16 });
  const relu1 = addNode('ReLU', 1260, 0);
  const conv2 = addNode('Conv2d', 1470, 0, { in_channels: 16, out_channels: 16, kernel_size: 3, padding: 1, bias: false });
  const bn2 = addNode('BatchNorm2d', 1680, 0, { num_features: 16 });
  const add = addNode('Add', 1890, 100);
  const blockRelu = addNode('ReLU', 2100, 100);
  const pool = addNode('AdaptiveAvgPool2d', 2310, 100, { output_size: 1 });
  const flatten = addNode('Flatten', 2520, 100, { start_dim: 0, end_dim: -1 });
  const linear = addNode('Linear', 2730, 100, { in_features: 16, out_features: 10 });
  const output = addNode('Output', 2940, 100);

  connect(input, stemConv);
  connect(stemConv, stemBn);
  connect(stemBn, stemRelu);
  connect(stemRelu, conv1);
  connect(conv1, bn1);
  connect(bn1, relu1);
  connect(relu1, conv2);
  connect(conv2, bn2);
  connect(bn2, add, 'input-0');
  connect(stemRelu, add, 'input-1');
  connect(add, blockRelu);
  connect(blockRelu, pool);
  connect(pool, flatten);
  connect(flatten, linear);
  connect(linear, output);
  appendTrainingPipeline(builder, input, output, 32);
  const project = finalizeProject('Residual CNN Demo', builder);
  return organizeExistingModuleSeries(
    project,
    'BasicBlock',
    [[conv1, bn1, relu1, conv2, bn2, add, blockRelu]],
  ).project;
}

interface ResNetBlockRecord {
  stageIndex: number;
  blockIndex: number;
  isTransition: boolean;
  nodeIds: string[];
}

function normalizeStageCounts(stageCounts: number[]): [number, number, number, number] {
  return [0, 1, 2, 3].map((index) => {
    const value = Math.trunc(stageCounts[index] ?? 2);
    return Math.min(32, Math.max(1, value));
  }) as [number, number, number, number];
}

function boundsForInstanceLayouts(
  layouts: Array<{ x: number; y: number; width: number; height: number }>,
) {
  const padding = 72;
  const minX = Math.min(...layouts.map((layout) => layout.x));
  const minY = Math.min(...layouts.map((layout) => layout.y));
  const maxX = Math.max(...layouts.map((layout) => layout.x + layout.width));
  const maxY = Math.max(...layouts.map((layout) => layout.y + layout.height));
  return {
    x: minX - padding,
    y: minY - padding,
    width: maxX - minX + padding * 2,
    height: maxY - minY + padding * 2,
  };
}

export function createStageStackDemoProject(): ProjectGraph {
  const builder = createBuilder('StageStackDemo');
  const { addNode, connect } = builder;
  const blocks: ResNetBlockRecord[] = [];
  let x = 0;
  const input = addNode('Input', x, 120, { inputShape: [3, 32, 32] });
  x += 210;
  const stemConv = addNode('Conv2d', x, 120, {
    in_channels: 3,
    out_channels: 16,
    kernel_size: 3,
    padding: 1,
    bias: false,
  });
  x += 210;
  const stemBn = addNode('BatchNorm2d', x, 120, { num_features: 16 });
  x += 210;
  const stemRelu = addNode('ReLU', x, 120);
  connect(input, stemConv);
  connect(stemConv, stemBn);
  connect(stemBn, stemRelu);

  let previous = stemRelu;
  for (let stageIndex = 0; stageIndex < 4; stageIndex += 1) {
    for (let blockIndex = 0; blockIndex < 2; blockIndex += 1) {
      const blockInput = previous;
      const nodeIds: string[] = [];
      x += 210;
      const conv1 = addNode('Conv2d', x, 20, {
        in_channels: 16,
        out_channels: 16,
        kernel_size: 3,
        padding: 1,
        bias: false,
      });
      nodeIds.push(conv1);
      x += 210;
      const bn1 = addNode('BatchNorm2d', x, 20, { num_features: 16 });
      nodeIds.push(bn1);
      x += 210;
      const relu1 = addNode('ReLU', x, 20);
      nodeIds.push(relu1);
      x += 210;
      const conv2 = addNode('Conv2d', x, 20, {
        in_channels: 16,
        out_channels: 16,
        kernel_size: 3,
        padding: 1,
        bias: false,
      });
      nodeIds.push(conv2);
      x += 210;
      const bn2 = addNode('BatchNorm2d', x, 20, { num_features: 16 });
      nodeIds.push(bn2);
      x += 210;
      const add = addNode('Add', x, 130);
      nodeIds.push(add);
      x += 210;
      const blockRelu = addNode('ReLU', x, 130);
      nodeIds.push(blockRelu);

      connect(blockInput, conv1);
      connect(conv1, bn1);
      connect(bn1, relu1);
      connect(relu1, conv2);
      connect(conv2, bn2);
      connect(bn2, add, 'input-0');
      connect(blockInput, add, 'input-1');
      connect(add, blockRelu);
      blocks.push({ stageIndex, blockIndex, isTransition: false, nodeIds });
      previous = blockRelu;
    }
  }

  x += 210;
  const pool = addNode('AdaptiveAvgPool2d', x, 130, { output_size: 1 });
  x += 210;
  const flatten = addNode('Flatten', x, 130, { start_dim: 0, end_dim: -1 });
  x += 210;
  const linear = addNode('Linear', x, 130, { in_features: 16, out_features: 10 });
  x += 210;
  const output = addNode('Output', x, 130);
  connect(previous, pool);
  connect(pool, flatten);
  connect(flatten, linear);
  connect(linear, output);
  appendTrainingPipeline(builder, input, output, 32);

  let project = finalizeProject('Stage Stack Demo', builder);
  const groups: ModuleGroup[] = [];
  for (let stageIndex = 0; stageIndex < 4; stageIndex += 1) {
    const groupId = `StageStackDemo_Stage_${stageIndex + 1}`;
    const stageBlocks = blocks
      .filter((block) => block.stageIndex === stageIndex)
      .map((block) => block.nodeIds);
    const organized = organizeExistingModuleSeries(project, 'BasicBlock', stageBlocks, groupId);
    if (organized.errors.length > 0) {
      throw new Error(`Unable to build Stage Stack Demo: ${organized.errors.join(' ')}`);
    }
    project = organized.project;
    const instanceIds = new Set(
      project.modules?.series.find((series) => series.id === organized.seriesId)?.instanceIds ?? [],
    );
    const layouts = project.modules?.instances
      .filter((instance) => instanceIds.has(instance.id))
      .map((instance) => instance.layout) ?? [];
    groups.push({
      id: groupId,
      kind: 'resnet-stage',
      label: `Stage ${stageIndex + 1}`,
      seriesIds: [organized.seriesId],
      layout: boundsForInstanceLayouts(layouts),
      params: {
        templateId: 'stage-stack-demo',
        stageIndex,
        blockCount: 2,
        stageCounts: [2, 2, 2, 2],
      },
    });
  }

  return {
    ...project,
    modules: {
      ...(project.modules ?? createEmptyProjectModules()),
      groups,
    },
  };
}

export function createResNet18Project(
  requestedStageCounts: number[] = [2, 2, 2, 2],
): ProjectGraph {
  const stageCounts = normalizeStageCounts(requestedStageCounts);
  const builder = createBuilder('ResNet18');
  const { addNode, connect } = builder;
  const blocks: ResNetBlockRecord[] = [];
  let x = 0;
  const input = addNode('Input', x, 120, { inputShape: [3, 224, 224] });
  x += 210;
  const stemConv = addNode('Conv2d', x, 120, { in_channels: 3, out_channels: 64, kernel_size: 7, stride: 2, padding: 3, bias: false });
  x += 210;
  const stemBn = addNode('BatchNorm2d', x, 120, { num_features: 64 });
  x += 210;
  const stemRelu = addNode('ReLU', x, 120);
  x += 210;
  const stemPool = addNode('MaxPool2d', x, 120, { kernel_size: 3, stride: 2, padding: 1 });
  connect(input, stemConv);
  connect(stemConv, stemBn);
  connect(stemBn, stemRelu);
  connect(stemRelu, stemPool);

  let previous = stemPool;
  let channels = 64;
  for (const [stageIndex, outChannels] of [64, 128, 256, 512].entries()) {
    for (let blockIndex = 0; blockIndex < stageCounts[stageIndex]; blockIndex += 1) {
      const stride = stageIndex > 0 && blockIndex === 0 ? 2 : 1;
      const blockInput = previous;
      const blockNodeIds: string[] = [];
      x += 210;
      const conv1 = addNode('Conv2d', x, 20, {
        in_channels: channels,
        out_channels: outChannels,
        kernel_size: 3,
        stride,
        padding: 1,
        bias: false,
      });
      blockNodeIds.push(conv1);
      x += 210;
      const bn1 = addNode('BatchNorm2d', x, 20, { num_features: outChannels });
      blockNodeIds.push(bn1);
      x += 210;
      const relu1 = addNode('ReLU', x, 20);
      blockNodeIds.push(relu1);
      x += 210;
      const conv2 = addNode('Conv2d', x, 20, {
        in_channels: outChannels,
        out_channels: outChannels,
        kernel_size: 3,
        padding: 1,
        bias: false,
      });
      blockNodeIds.push(conv2);
      x += 210;
      const bn2 = addNode('BatchNorm2d', x, 20, { num_features: outChannels });
      blockNodeIds.push(bn2);
      const add = addNode('Add', x + 210, 130);
      blockNodeIds.push(add);
      connect(blockInput, conv1);
      connect(conv1, bn1);
      connect(bn1, relu1);
      connect(relu1, conv2);
      connect(conv2, bn2);
      connect(bn2, add, 'input-0');

      if (stride !== 1 || channels !== outChannels) {
        const skipConv = addNode('Conv2d', x - 210, 260, {
          in_channels: channels,
          out_channels: outChannels,
          kernel_size: 1,
          stride,
          padding: 0,
          bias: false,
        });
        const skipBn = addNode('BatchNorm2d', x, 260, { num_features: outChannels });
        blockNodeIds.push(skipConv, skipBn);
        connect(blockInput, skipConv);
        connect(skipConv, skipBn);
        connect(skipBn, add, 'input-1');
      } else {
        connect(blockInput, add, 'input-1');
      }

      x += 420;
      const blockRelu = addNode('ReLU', x, 130);
      blockNodeIds.push(blockRelu);
      connect(add, blockRelu);
      blocks.push({
        stageIndex,
        blockIndex,
        isTransition: stride !== 1 || channels !== outChannels,
        nodeIds: blockNodeIds,
      });
      previous = blockRelu;
      channels = outChannels;
    }
  }

  x += 210;
  const pool = addNode('AdaptiveAvgPool2d', x, 130, { output_size: 1 });
  x += 210;
  const flatten = addNode('Flatten', x, 130, { start_dim: 0, end_dim: -1 });
  x += 210;
  const linear = addNode('Linear', x, 130, { in_features: 512, out_features: 10 });
  x += 210;
  const output = addNode('Output', x, 130);
  connect(previous, pool);
  connect(pool, flatten);
  connect(flatten, linear);
  connect(linear, output);
  appendTrainingPipeline(builder, input, output, 224);
  let project = finalizeProject('ResNet-18', builder);
  const groups: ModuleGroup[] = [];

  for (let stageIndex = 0; stageIndex < 4; stageIndex += 1) {
    const groupId = `ResNet18_Stage_${stageIndex + 1}`;
    const stageBlocks = blocks.filter((block) => block.stageIndex === stageIndex);
    const seriesIds: string[] = [];
    const transitionBlocks = stageBlocks.filter((block) => block.isTransition);
    const identityBlocks = stageBlocks.filter((block) => !block.isTransition);

    if (transitionBlocks.length > 0) {
      const organized = organizeExistingModuleSeries(
        project,
        `Stage ${stageIndex + 1} TransitionBlock`,
        transitionBlocks.map((block) => block.nodeIds),
        groupId,
      );
      if (organized.errors.length === 0) {
        project = organized.project;
        seriesIds.push(organized.seriesId);
      }
    }
    if (identityBlocks.length > 0) {
      const organized = organizeExistingModuleSeries(
        project,
        `Stage ${stageIndex + 1} BasicBlock`,
        identityBlocks.map((block) => block.nodeIds),
        groupId,
      );
      if (organized.errors.length === 0) {
        project = organized.project;
        seriesIds.push(organized.seriesId);
      }
    }

    const instanceIds = new Set(
      project.modules?.series
        .filter((series) => seriesIds.includes(series.id))
        .flatMap((series) => series.instanceIds) ?? [],
    );
    const layouts = project.modules?.instances
      .filter((instance) => instanceIds.has(instance.id))
      .map((instance) => instance.layout) ?? [];
    if (layouts.length > 0) {
      groups.push({
        id: groupId,
        kind: 'resnet-stage',
        label: `Stage ${stageIndex + 1}`,
        seriesIds,
        layout: boundsForInstanceLayouts(layouts),
        params: {
          templateId: 'resnet-18',
          stageIndex,
          blockCount: stageCounts[stageIndex],
          stageCounts: [...stageCounts],
        },
      });
    }
  }

  return {
    ...project,
    modules: {
      ...(project.modules ?? createEmptyProjectModules()),
      groups,
    },
  };
}

export function createProjectTemplate(templateId: ProjectTemplateId): ProjectGraph {
  if (templateId === 'resnet-18') return createResNet18Project();
  if (templateId === 'stage-stack-demo') return createStageStackDemoProject();
  return createResidualCnnProject();
}

export function insertBasicResidualBlock(
  project: ProjectGraph,
  selectedNodeId: string,
): { project: ProjectGraph; terminalNodeId: string } | null {
  const selectedNode = project.nodes.find((node) => node.id === selectedNodeId);
  const shape = selectedNode?.data.inferredOutputShape;
  if (!selectedNode || selectedNode.type === 'Output' || !Array.isArray(shape) || shape.length !== 3) {
    return null;
  }
  const behavior = getNodeBehavior(selectedNode.type);
  if (!behavior || behavior.template.category === 'train') {
    return null;
  }
  const modelNodeIds = new Set(
    project.nodes
      .filter((node) => getNodeBehavior(node.type)?.template.category !== 'train')
      .map((node) => node.id),
  );
  const outgoingModelEdges = project.edges.filter(
    (edge) => edge.source === selectedNodeId && modelNodeIds.has(edge.target),
  );
  if (outgoingModelEdges.length > 1) {
    return null;
  }

  const nodes = project.nodes.map((node) => ({ ...node }));
  const channels = shape[0];
  const baseX = selectedNode.position.x + 230;
  const baseY = selectedNode.position.y - 100;
  const addedIds: string[] = [];
  const addNode = (type: string, offset: number, y: number, params: Record<string, unknown> = {}) => {
    const nodeBehavior = getNodeBehavior(type)!;
    const id = getNextNodeId(type, nodes);
    nodes.push({
      id,
      type,
      position: { x: baseX + offset * 210, y },
      data: { label: nodeBehavior.template.displayName, type, params: { ...nodeBehavior.defaultData(), ...params }, errors: [] },
    });
    addedIds.push(id);
    return id;
  };
  const conv1 = addNode('Conv2d', 0, baseY, { in_channels: channels, out_channels: channels, kernel_size: 3, padding: 1, bias: false });
  const bn1 = addNode('BatchNorm2d', 1, baseY, { num_features: channels });
  const relu1 = addNode('ReLU', 2, baseY);
  const conv2 = addNode('Conv2d', 3, baseY, { in_channels: channels, out_channels: channels, kernel_size: 3, padding: 1, bias: false });
  const bn2 = addNode('BatchNorm2d', 4, baseY, { num_features: channels });
  const add = addNode('Add', 5, selectedNode.position.y);
  const terminal = addNode('ReLU', 6, selectedNode.position.y);
  const retainedEdges = project.edges.filter((edge) => !outgoingModelEdges.includes(edge));
  const addedEdges: GraphEdge[] = [];
  const connect = (source: string, target: string, targetHandle = 'input') => {
    addedEdges.push({
      id: `e-block-${selectedNodeId}-${addedEdges.length + 1}-${addedIds.length}`,
      source,
      target,
      sourceHandle: 'output',
      targetHandle,
    });
  };
  connect(selectedNodeId, conv1);
  connect(conv1, bn1);
  connect(bn1, relu1);
  connect(relu1, conv2);
  connect(conv2, bn2);
  connect(bn2, add, 'input-0');
  connect(selectedNodeId, add, 'input-1');
  connect(add, terminal);
  for (const edge of outgoingModelEdges) {
    connect(terminal, edge.target, edge.targetHandle ?? 'input');
  }

  return {
    project: {
      ...project,
      version: '3.3.0',
      metadata: { ...project.metadata, updatedAt: new Date().toISOString() },
      nodes,
      edges: [...retainedEdges, ...addedEdges],
    },
    terminalNodeId: terminal,
  };
}
