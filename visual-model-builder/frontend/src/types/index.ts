/**
 * Core type definitions for Visual Model Builder
 * These types are shared across the frontend application.
 */

export type AppLanguage = 'en' | 'zh';

export interface LocalizedText {
  en: string;
  zh: string;
}

// ============================================================
// Parameter Types
// ============================================================

/** Supported parameter types in node configuration */
export type ParamType = 'int' | 'float' | 'bool' | 'select' | 'shape' | 'text' | 'float_list' | 'string_list';

/** Definition of a single configurable parameter */
export interface ParamSpec {
  key: string;
  label: string;
  type: ParamType;
  required: boolean;
  defaultValue: unknown;
  helpText?: string;
  options?: string[];
  placeholder?: string;
  visible?: (params: Record<string, unknown>) => boolean;
  disabled?: (params: Record<string, unknown>) => boolean;
}

// ============================================================
// Node Template (Registry Definition)
// ============================================================

/** Category for grouping nodes in the palette */
export type NodeCategory = 'io' | 'layer' | 'activation' | 'merge' | 'train';

/** Static definition of a node type, used by registry */
export interface NodeTemplate {
  type: string;
  displayName: string;
  category: NodeCategory;
  description?: string;
  inputPorts: number;
  outputPorts: number;
  inputPortIds?: string[];
  outputPortIds?: string[];
  params: ParamSpec[];
}

/** Behavior configuration for a registered node */
export interface NodeBehavior {
  template: NodeTemplate;
  defaultData: () => Record<string, unknown>;
}

// ============================================================
// Graph Data (Runtime Instances)
// ============================================================

/** Data payload attached to each node instance */
export interface GraphNodeData {
  [key: string]: unknown;
  label: string;
  params: Record<string, unknown>;
  inferredInputShape?: number[] | null;
  inferredInputShapes?: Array<number[] | null>;
  inferredOutputShape?: number[] | null;
  errors?: string[];
}

/** A node instance on the canvas */
export interface GraphNode {
  id: string;
  type: string;
  position: { x: number; y: number };
  data: GraphNodeData;
}

/** An edge connecting two nodes */
export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  sourceHandle?: string;
  targetHandle?: string;
}

// ============================================================
// Project Persistence
// ============================================================

export interface ModulePortBinding {
  nodeId: string;
  handle: string;
}

export interface ModuleDefinition {
  id: string;
  name: string;
  version: string;
  nodes: GraphNode[];
  edges: GraphEdge[];
  inputBindings: ModulePortBinding[];
  outputBinding: ModulePortBinding;
}

export interface ModuleInstanceLayout {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface ModuleInstance {
  id: string;
  definitionId: string;
  seriesId: string;
  index: number;
  nodeIdsByLocalId: Record<string, string>;
  overrides: Record<string, Record<string, unknown>>;
  layout: ModuleInstanceLayout;
  groupId?: string;
}

export interface ModuleSeries {
  id: string;
  label: string;
  definitionId: string;
  instanceIds: string[];
}

export interface ModuleGroup {
  id: string;
  kind: 'visual' | 'resnet-stage';
  label: string;
  seriesIds: string[];
  layout: ModuleInstanceLayout;
  params?: Record<string, unknown>;
}

export type ModuleViewLevel = 'overview' | 'blocks' | 'instance' | 'full';

export interface ModuleViewState {
  version: '1.1.0';
  level: ModuleViewLevel;
  scopeId: string | null;
  focusedInstanceId: string | null;
  cursorByScope: Record<string, number>;
  expandedStageStackId: string | null;
  expandedBlockStackId: string | null;
  compactPositions: Record<string, { x: number; y: number }>;
}

export interface ProjectModules {
  version: '1.2.0';
  definitions: ModuleDefinition[];
  instances: ModuleInstance[];
  series: ModuleSeries[];
  groups: ModuleGroup[];
  view: ModuleViewState;
}

export interface ModuleExportFile {
  format: 'visual-model-builder-module';
  version: '1.0.0';
  definition: ModuleDefinition;
}

/** Project metadata */
export interface ProjectMetadata {
  name: string;
  createdAt: string;
  updatedAt: string;
}

/** Full project graph (serializable) */
export interface ProjectGraph {
  version: string;
  metadata: ProjectMetadata;
  nodes: GraphNode[];
  edges: GraphEdge[];
  modules?: ProjectModules;
}

// ============================================================
// API Response Types
// ============================================================

/** Shape inference result for a single node */
export interface NodeShapeResult {
  inputShape: number[] | null;
  inputShapes: Array<number[] | null>;
  outputShape: number[] | null;
  errors: string[];
}

/** Response from /validate-graph */
export interface ValidateGraphResponse {
  ok: boolean;
  globalErrors: string[];
  nodeErrors: Record<string, string[]>;
  warnings: string[];
}

/** Response from /infer-shapes */
export interface InferShapesResponse {
  ok: boolean;
  nodes: Record<string, NodeShapeResult>;
}

/** Response from /generate-code */
export interface GenerateCodeResponse {
  ok: boolean;
  code: string;
  errors: string[];
}

/** Response from /inspect-dataset */
export interface InspectDatasetResponse {
  success: boolean;
  datasetMode: string;
  resolvedSplitMode: string;
  taskType: string;
  sampleCount: number;
  numClasses: number;
  classNames: string[];
  splits: Record<string, number>;
  inputShape: number[] | null;
  warnings: string[];
  errors: string[];
}

/** Code generation modes shown in the bottom panel */
export type GeneratedCodeMode = 'model' | 'training';

/** Metrics captured for a single training epoch */
export interface TrainingEpochLog {
  epoch: number;
  loss: number;
  accuracy: number | null;
  precision?: number | null;
  recall?: number | null;
  f1?: number | null;
  valLoss?: number | null;
  valAccuracy?: number | null;
  valPrecision?: number | null;
  valRecall?: number | null;
  valF1?: number | null;
}

export interface TrainingMetricSnapshot {
  loss: number | null;
  accuracy: number | null;
  precision: number | null;
  recall: number | null;
  f1: number | null;
}

export interface TrainingClassMetric {
  classIndex: number;
  className: string;
  support: number;
  precision: number;
  recall: number;
  f1: number;
}

export interface TrainingEvaluationSummary {
  finalTrain: TrainingMetricSnapshot;
  finalValidation: TrainingMetricSnapshot | null;
  finalTest: TrainingMetricSnapshot | null;
  bestValidation: TrainingMetricSnapshot | null;
  bestEpoch: number | null;
  primarySplit: string;
  confusionMatrix: number[][];
  classMetrics: TrainingClassMetric[];
  macroPrecision: number | null;
  macroRecall: number | null;
  macroF1: number | null;
  weightedF1: number | null;
  sampleCount: number;
  classNames: string[];
  seed: number;
  configHash: string;
}

/** Saved metadata and artifact locations for one training run */
export interface TrainingRunMetadata {
  runId: string;
  projectName: string;
  requestedDatasetName: string;
  datasetUsed: string;
  datasetSize: number;
  datasetMode: string;
  sampleCount: number;
  imageSize: number;
  numClasses: number;
  classNames: string[];
  splits: Record<string, number>;
  inputShape: number[];
  taskType: string;
  trainSplit: boolean;
  batchSize: number;
  shuffle: boolean;
  numWorkers: number;
  dropLast: boolean;
  pinMemory: boolean;
  persistentWorkers: boolean;
  prefetchFactor: number | null;
  collateFnType: string;
  epochs: number;
  device: string;
  lossType: string;
  optimizerType: string;
  learningRate: number;
  weightDecay: number;
  momentum: number | null;
  metricType: string | null;
  startedAt: string;
  completedAt: string;
  durationSeconds: number;
  runDirectory: string;
  weightsPath: string;
  logsPath: string;
  summaryPath: string;
}

/** Structural stats returned by training diagnostics */
export interface TrainingGraphStats {
  totalNodes: number;
  totalEdges: number;
  modelNodeCount: number;
  dataNodeCount: number;
  trainingNodeCount: number;
  learnableLayerCount: number;
  modelDepth: number;
  hasMetric: boolean;
  hasTrainer: boolean;
}

/** Model complexity stats returned by training diagnostics */
export interface TrainingModelStats {
  parameterCount: number;
  trainableParameterCount: number;
  learnableLayerCount: number;
  outputClasses: number;
  flattenFeatures: number | null;
  inputShape: number[];
  complexityLabel: string;
}

/** Training config summary returned by diagnostics */
export interface TrainingConfigStats {
  datasetName: string;
  estimatedDatasetSize: number;
  numClasses: number;
  batchSize: number;
  estimatedBatchesPerEpoch: number;
  epochs: number;
  optimizerType: string;
  learningRate: number;
  weightDecay: number;
  momentum: number | null;
  lossType: string;
  metricType: string | null;
  device: string;
}

/** Training diagnostics returned before a run starts */
export interface TrainingDiagnosticsResponse {
  ok: boolean;
  summary: string;
  warnings: string[];
  errors: string[];
  suggestions: string[];
  graphStats: TrainingGraphStats;
  modelStats: TrainingModelStats;
  trainingStats: TrainingConfigStats;
}

/** Post-run training explanation shown in the analysis view */
export interface TrainingInsightsResponse {
  configurationSummary: string;
  modelSummary: string;
  trendSummary: string;
  qualitySummary: string;
  failureExplanation: string | null;
  possibleCauses: string[];
  suggestedFixes: string[];
}

/** Response from /run-training */
export interface RunTrainingResponse {
  ok: boolean;
  status: string;
  logs: TrainingEpochLog[];
  errors: string[];
  diagnostics?: TrainingDiagnosticsResponse | null;
  insights?: TrainingInsightsResponse | null;
  evaluation?: TrainingEvaluationSummary | null;
  trainingMetadata?: TrainingRunMetadata | null;
}

/** Lifecycle states for asynchronous training jobs */
export type TrainingJobStatus = 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';

/** Response from /training-jobs endpoints */
export interface TrainingJobResponse {
  jobId: string;
  ok: boolean;
  status: TrainingJobStatus;
  progress: number;
  cancelRequested: boolean;
  logs: TrainingEpochLog[];
  errors: string[];
  diagnostics?: TrainingDiagnosticsResponse | null;
  insights?: TrainingInsightsResponse | null;
  evaluation?: TrainingEvaluationSummary | null;
  trainingMetadata?: TrainingRunMetadata | null;
  createdAt: string;
  updatedAt: string;
}

export interface TrainingRunRecord {
  runId: string;
  ok: boolean;
  status: string;
  projectName: string;
  createdAt: string;
  completedAt: string;
  datasetUsed: string;
  datasetMode: string;
  durationSeconds: number | null;
  finalLoss: number | null;
  finalAccuracy: number | null;
  macroF1: number | null;
  weightedF1: number | null;
  summaryPath: string;
}

export interface TrainingRunListResponse {
  ok: boolean;
  runs: TrainingRunRecord[];
}

export interface TrainingRunDetailResponse {
  ok: boolean;
  runId: string;
  summary: Record<string, unknown>;
}

// ============================================================
// Auto-Fix Types
// ============================================================

export type AutoFixActionKind = 'update_node_params' | 'add_edge' | 'insert_node_between';

export interface AutoFixAction {
  kind: AutoFixActionKind;
  nodeId?: string;
  params?: Record<string, unknown>;
  edge?: GraphEdge;
  sourceId?: string;
  targetId?: string;
  node?: GraphNode;
}

export interface AutoFixSuggestion {
  id: string;
  title: string;
  description: string;
  category: 'shape' | 'dataset' | 'training' | 'runtime';
  safe: boolean;
  targetNodeId?: string;
  actions: AutoFixAction[];
  previewLines: string[];
}

// ============================================================
// Experiment Compare Types
// ============================================================

export interface ExperimentMetricSummary {
  firstLoss: number | null;
  finalLoss: number | null;
  bestLoss: number | null;
  finalValLoss: number | null;
  finalAccuracy: number | null;
  bestAccuracy: number | null;
  finalValAccuracy: number | null;
  macroF1: number | null;
  weightedF1: number | null;
  epochCount: number;
}

export interface ExperimentRecord {
  id: string;
  projectName: string;
  createdAt: string;
  status: string;
  ok: boolean;
  datasetName: string;
  datasetMode: string;
  optimizerType: string;
  learningRate: number | null;
  batchSize: number | null;
  epochs: number | null;
  durationSeconds: number | null;
  graphSignature: string;
  metrics: ExperimentMetricSummary;
  logs: TrainingEpochLog[];
  evaluation?: TrainingEvaluationSummary | null;
  source?: 'local' | 'backend';
  diagnostics?: TrainingDiagnosticsResponse | null;
  insights?: TrainingInsightsResponse | null;
  trainingMetadata?: TrainingRunMetadata | null;
}

// ============================================================
// Dataset Wizard Types
// ============================================================

export type DatasetWizardStep = 'source' | 'preprocess' | 'split' | 'preview';

export interface DatasetWizardDraft {
  datasetMode: string;
  datasetName: string;
  trainSplit: boolean;
  rootPath: string;
  splitMode: string;
  trainRatio: number;
  valRatio: number;
  testRatio: number;
  shuffleBeforeSplit: boolean;
  csvPath: string;
  pathColumn: string;
  labelColumn: string;
  featureColumns: string[];
  taskType: string;
  imageSize: number;
  colorMode: string;
  normalize: boolean;
  mean: number[];
  std: number[];
  augmentationEnabled: boolean;
  numClasses: number;
}
