import React from 'react';
import { Handle, Position, type NodeProps } from '@xyflow/react';

import { useAppStore } from '../../store';
import type { ModuleDefinition, ModuleViewState } from '../../types';
import ModuleTopologyPreview from './ModuleTopologyPreview';

function nextView(patch: Partial<ModuleViewState>): ModuleViewState | null {
  const current = useAppStore.getState().project.modules?.view;
  return current ? { ...current, ...patch } : null;
}

function selectSeries(seriesId: string): void {
  if (seriesId) useAppStore.getState().setSelectedModuleSeriesId(seriesId);
}

export const StageSummaryNode: React.FC<NodeProps> = ({ data, selected }) => {
  const setModuleViewState = useAppStore((state) => state.setModuleViewState);
  const scopeId = String(data.scopeId ?? '');
  const seriesId = String(data.seriesId ?? '');
  const expand = () => {
    const view = nextView({
      level: 'blocks',
      scopeId,
      focusedInstanceId: null,
      expandedBlockStackId: null,
    });
    if (view) setModuleViewState(view);
    selectSeries(seriesId);
  };

  return (
    <div
      className={`stage-summary-node ${selected ? 'selected' : ''}`}
      onDoubleClick={expand}
      onClick={() => selectSeries(seriesId)}
    >
      <Handle type="target" position={Position.Left} id="input" />
      <div className="stage-summary-node__header">
        <div>
          <strong>{String(data.label)}</strong>
          <span>{String(data.repeatCount ?? 0)} blocks</span>
        </div>
        {Number(data.errorCount ?? 0) > 0 ? <b>{String(data.errorCount)} issues</b> : <em>Ready</em>}
      </div>
      <ModuleTopologyPreview definition={data.definition as ModuleDefinition | undefined} />
      <div className="stage-summary-node__footer">
        <span>Representative topology</span>
        <button type="button" className="nodrag" onClick={expand}>Show blocks</button>
      </div>
      <Handle type="source" position={Position.Right} id="output" />
    </div>
  );
};

export const StageStackNode: React.FC<NodeProps> = ({ data, selected }) => {
  const setModuleViewState = useAppStore((state) => state.setModuleViewState);
  const stackId = String(data.stackId ?? '');
  const seriesId = String(data.seriesId ?? '');
  const expand = () => {
    const current = useAppStore.getState().project.modules?.view;
    if (!current) return;
    setModuleViewState({
      ...current,
      level: 'overview',
      scopeId: null,
      focusedInstanceId: null,
      expandedStageStackId: current.expandedStageStackId === stackId ? null : stackId,
    });
    selectSeries(seriesId);
  };

  return (
    <div
      className={`stage-summary-node stage-stack-node ${selected ? 'selected' : ''}`}
      onDoubleClick={expand}
      onClick={() => selectSeries(seriesId)}
    >
      <span className="projection-stack-layer projection-stack-layer--back" aria-hidden="true" />
      <span className="projection-stack-layer projection-stack-layer--middle" aria-hidden="true" />
      <Handle type="target" position={Position.Left} id="input" />
      <div className="stage-summary-node__header">
        <div>
          <strong>{String(data.firstLabel)} – {String(data.lastLabel)}</strong>
          <span>{String(data.repeatCount ?? 0)} identical stages</span>
        </div>
        <mark>×{String(data.repeatCount ?? 0)}</mark>
      </div>
      <ModuleTopologyPreview definition={data.definition as ModuleDefinition | undefined} />
      <div className="stage-summary-node__footer">
        <span>Execution-equivalent stack</span>
        <button type="button" className="nodrag" onClick={expand}>Show first &amp; last</button>
      </div>
      <Handle type="source" position={Position.Right} id="output" />
    </div>
  );
};

export const BlockCardNode: React.FC<NodeProps> = ({ data, selected }) => {
  const setModuleViewState = useAppStore((state) => state.setModuleViewState);
  const scopeId = String(data.scopeId ?? '');
  const instanceId = String(data.instanceId ?? '');
  const seriesId = String(data.seriesId ?? '');
  const instanceIndex = Number(data.instanceIndex ?? 0);

  const select = () => {
    const current = useAppStore.getState().project.modules?.view;
    if (current) {
      setModuleViewState({
        ...current,
        cursorByScope: { ...current.cursorByScope, [scopeId]: instanceIndex },
      });
    }
    selectSeries(seriesId);
  };
  const focus = () => {
    const current = useAppStore.getState().project.modules?.view;
    if (current) {
      setModuleViewState({
        ...current,
        level: 'instance',
        scopeId,
        focusedInstanceId: instanceId,
        cursorByScope: { ...current.cursorByScope, [scopeId]: instanceIndex },
      });
    }
    selectSeries(seriesId);
  };

  return (
    <div
      className={`block-card-node ${selected ? 'selected' : ''}`}
      onClick={select}
      onDoubleClick={focus}
    >
      <Handle type="target" position={Position.Left} id="input" />
      <small>Block {instanceIndex + 1}/{String(data.repeatCount ?? 1)}</small>
      <strong>{String(data.label)}</strong>
      <div>
        <span>{String(data.overrideCount ?? 0)} overrides</span>
        <span>{String(data.errorCount ?? 0)} issues</span>
      </div>
      <button type="button" className="nodrag" onClick={focus}>Inspect internals</button>
      <Handle type="source" position={Position.Right} id="output" />
    </div>
  );
};

export const BlockStackNode: React.FC<NodeProps> = ({ data, selected }) => {
  const setModuleViewState = useAppStore((state) => state.setModuleViewState);
  const stackId = String(data.stackId ?? '');
  const seriesId = String(data.seriesId ?? '');
  const expand = () => {
    const current = useAppStore.getState().project.modules?.view;
    if (!current) return;
    setModuleViewState({
      ...current,
      expandedBlockStackId: current.expandedBlockStackId === stackId ? null : stackId,
      focusedInstanceId: null,
      level: 'blocks',
    });
    selectSeries(seriesId);
  };

  return (
    <div
      className={`block-card-node block-stack-node ${selected ? 'selected' : ''}`}
      onClick={() => selectSeries(seriesId)}
      onDoubleClick={expand}
    >
      <span className="projection-stack-layer projection-stack-layer--back" aria-hidden="true" />
      <span className="projection-stack-layer projection-stack-layer--middle" aria-hidden="true" />
      <Handle type="target" position={Position.Left} id="input" />
      <small>Blocks {Number(data.firstIndex ?? 0) + 1}–{Number(data.lastIndex ?? 0) + 1}</small>
      <strong>{String(data.label)} ×{String(data.repeatCount ?? 0)}</strong>
      <div>
        <span>{String(data.overrideCount ?? 0)} overrides</span>
        <span>{String(data.errorCount ?? 0)} issues</span>
      </div>
      <button type="button" className="nodrag" onClick={expand}>Show first &amp; last</button>
      <Handle type="source" position={Position.Right} id="output" />
    </div>
  );
};

export const ProjectionGapNode: React.FC<NodeProps> = ({ data }) => (
  <div className="projection-gap-node" title={`${String(data.count ?? 0)} hidden ${String(data.gapKind ?? 'items')}`}>
    <Handle type="target" position={Position.Left} id="input" />
    <strong>…</strong>
    <span>{String(data.count ?? 0)} hidden</span>
    <Handle type="source" position={Position.Right} id="output" />
  </div>
);
