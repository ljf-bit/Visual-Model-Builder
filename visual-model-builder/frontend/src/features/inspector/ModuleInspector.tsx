import React, { useMemo, useState } from 'react';
import { createPortal } from 'react-dom';

import {
  exportModuleDefinition,
  setModuleSeriesCount,
  ungroupModuleSeries,
} from '../../graph/moduleOperations';
import { createResNet18Project } from '../../graph/projectTemplates';
import { getNodeBehavior } from '../../registry';
import { useAppStore } from '../../store';
import type { ProjectGraph } from '../../types';
import ModuleDefinitionCanvas from './ModuleDefinitionCanvas';

function downloadJson(fileName: string, value: unknown) {
  const blob = new Blob([JSON.stringify(value, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = fileName;
  anchor.click();
  URL.revokeObjectURL(url);
}

function saveDefinition(
  project: ProjectGraph,
  definitionId: string,
  name: string,
  paramsByLocalId: Record<string, Record<string, unknown>>,
): ProjectGraph {
  const modules = structuredClone(project.modules);
  if (!modules) return project;
  const definition = modules.definitions.find((item) => item.id === definitionId);
  if (!definition) return project;
  definition.name = name.trim() || definition.name;

  const nodes = structuredClone(project.nodes);
  for (const definitionNode of definition.nodes) {
    const nextParams = paramsByLocalId[definitionNode.id] ?? definitionNode.data.params;
    definitionNode.data.params = nextParams;
    for (const instance of modules.instances.filter((item) => item.definitionId === definitionId)) {
      const concreteId = instance.nodeIdsByLocalId[definitionNode.id];
      const concreteNode = nodes.find((node) => node.id === concreteId);
      if (!concreteNode) continue;
      const overriddenKeys = new Set(Object.keys(instance.overrides[definitionNode.id] ?? {}));
      concreteNode.data.params = {
        ...concreteNode.data.params,
        ...Object.fromEntries(
          Object.entries(nextParams).filter(([key]) => !overriddenKeys.has(key)),
        ),
      };
    }
  }
  for (const series of modules.series.filter((item) => item.definitionId === definitionId)) {
    series.label = definition.name;
  }
  return {
    ...project,
    version: '3.3.0',
    metadata: { ...project.metadata, updatedAt: new Date().toISOString() },
    nodes,
    modules,
  };
}

function resetSeriesOverrides(project: ProjectGraph, seriesId: string): ProjectGraph {
  const modules = structuredClone(project.modules);
  if (!modules) return project;
  const series = modules.series.find((item) => item.id === seriesId);
  const definition = series && modules.definitions.find((item) => item.id === series.definitionId);
  if (!series || !definition) return project;
  const nodes = structuredClone(project.nodes);
  for (const instance of modules.instances.filter((item) => series.instanceIds.includes(item.id))) {
    for (const [localId, patch] of Object.entries(instance.overrides)) {
      const concreteNode = nodes.find((node) => node.id === instance.nodeIdsByLocalId[localId]);
      const definitionNode = definition.nodes.find((node) => node.id === localId);
      if (!concreteNode || !definitionNode) continue;
      concreteNode.data.params = {
        ...concreteNode.data.params,
        ...Object.fromEntries(Object.keys(patch).map((key) => [key, definitionNode.data.params[key]])),
      };
    }
    instance.overrides = {};
  }
  return {
    ...project,
    metadata: { ...project.metadata, updatedAt: new Date().toISOString() },
    nodes,
    modules,
  };
}

interface ModuleInspectorProps {
  seriesId: string;
}

const ModuleInspector: React.FC<ModuleInspectorProps> = ({ seriesId }) => {
  const project = useAppStore((state) => state.project);
  const applyGraphTransaction = useAppStore((state) => state.applyGraphTransaction);
  const setSelectedModuleSeriesId = useAppStore((state) => state.setSelectedModuleSeriesId);
  const setModuleViewState = useAppStore((state) => state.setModuleViewState);
  const [isEditing, setIsEditing] = useState(false);
  const [draftName, setDraftName] = useState('');
  const [draftParams, setDraftParams] = useState<Record<string, string>>({});
  const [error, setError] = useState('');
  const modules = project.modules;
  const series = modules?.series.find((item) => item.id === seriesId);
  const definition = series && modules?.definitions.find((item) => item.id === series.definitionId);
  const group = modules?.groups.find((item) => item.seriesIds.includes(seriesId));
  const repeatCount = group?.kind === 'resnet-stage'
    ? Number(group.params?.blockCount ?? series?.instanceIds.length ?? 1)
    : series?.instanceIds.length ?? 1;
  const overrideCount = useMemo(
    () => modules?.instances
      .filter((instance) => series?.instanceIds.includes(instance.id))
      .reduce((sum, instance) => sum + Object.keys(instance.overrides).length, 0) ?? 0,
    [modules?.instances, series?.instanceIds],
  );

  if (!series || !definition) {
    return (
      <aside className="inspector">
        <h2 className="inspector-title">Module</h2>
        <p className="inspector-empty">Module metadata is incomplete.</p>
      </aside>
    );
  }

  const handleCountChange = (value: number) => {
    const count = Math.min(32, Math.max(1, Math.trunc(value)));
    if (group?.kind === 'resnet-stage') {
      const counts = [2, 2, 2, 2];
      for (const candidate of modules?.groups ?? []) {
        if (candidate.kind !== 'resnet-stage') continue;
        const stageIndex = Number(candidate.params?.stageIndex ?? -1);
        if (stageIndex >= 0 && stageIndex < 4) {
          counts[stageIndex] = Number(candidate.params?.blockCount ?? 2);
        }
      }
      counts[Number(group.params?.stageIndex ?? 0)] = count;
      applyGraphTransaction(createResNet18Project(counts));
      return;
    }
    const result = setModuleSeriesCount(project, series.id, count);
    setError(result.errors.join(' '));
    if (result.errors.length === 0) {
      applyGraphTransaction(result.project);
    }
  };

  const openDefinitionEditor = () => {
    setDraftName(definition.name);
    setDraftParams(Object.fromEntries(
      definition.nodes.map((node) => [node.id, JSON.stringify(node.data.params, null, 2)]),
    ));
    setError('');
    setIsEditing(true);
  };

  const commitDefinition = () => {
    try {
      const parsed = Object.fromEntries(
        definition.nodes.map((node) => {
          const value = JSON.parse(draftParams[node.id] ?? '{}') as unknown;
          if (!value || typeof value !== 'object' || Array.isArray(value)) {
            throw new Error(`${node.id} params must be a JSON object.`);
          }
          return [node.id, value as Record<string, unknown>];
        }),
      );
      applyGraphTransaction(saveDefinition(project, definition.id, draftName, parsed));
      setIsEditing(false);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Invalid module parameters.');
    }
  };

  const exported = exportModuleDefinition(project, definition.id);

  return (
    <aside className="inspector">
      <h2 className="inspector-title">Module Inspector</h2>
      <div className="inspector-node-header">
        <span className="inspector-node-type">{group?.label ?? series.label}</span>
        <span className="inspector-node-id">×{repeatCount}</span>
      </div>

      {group && group.seriesIds.length > 1 ? (
        <div className="module-series-tabs" aria-label={`${group.label} module definitions`}>
          {group.seriesIds.map((candidateId) => {
            const candidate = modules?.series.find((item) => item.id === candidateId);
            return (
              <button
                key={candidateId}
                type="button"
                className={candidateId === series.id ? 'active' : ''}
                onClick={() => setSelectedModuleSeriesId(candidateId)}
              >
                {candidate?.label.replace(`${group.label} `, '') ?? candidateId}
              </button>
            );
          })}
        </div>
      ) : null}

      <div className="inspector-params">
        <div className="inspector-param">
          <label className="inspector-param-label" htmlFor="module-repeat-count">
            {group?.kind === 'resnet-stage' ? 'Stage blocks' : 'Repeat count'}
          </label>
          <input
            id="module-repeat-count"
            type="number"
            min={1}
            max={32}
            value={repeatCount}
            onChange={(event) => handleCountChange(Number(event.target.value))}
          />
        </div>
      </div>

      <div className="module-inspector-summary">
        <span>{definition.nodes.length} internal nodes</span>
        <span>{series.instanceIds.length} concrete instances</span>
        <span>{overrideCount} overridden nodes</span>
      </div>

      {error ? <p className="inspector-notice inspector-notice--error">{error}</p> : null}

      <div className="module-inspector-actions">
        <button
          type="button"
          onClick={() => {
            const view = project.modules?.view;
            if (!view) return;
            setModuleViewState({
              ...view,
              level: 'blocks',
              scopeId: group ? `group:${group.id}` : `series:${series.id}`,
              focusedInstanceId: null,
            });
          }}
        >
          Show on canvas
        </button>
        <button type="button" onClick={openDefinitionEditor}>Edit definition</button>
        <button
          type="button"
          onClick={() => exported && downloadJson(`${definition.name}.vmb-module.json`, exported)}
        >
          Export module
        </button>
        <button
          type="button"
          disabled={overrideCount === 0}
          onClick={() => applyGraphTransaction(resetSeriesOverrides(project, series.id))}
        >
          Reset overrides
        </button>
        <button
          type="button"
          onClick={() => {
            applyGraphTransaction(ungroupModuleSeries(project, series.id));
            setSelectedModuleSeriesId(null);
          }}
        >
          Ungroup
        </button>
      </div>

      {isEditing ? createPortal(
        <div className="module-definition-editor-backdrop">
          <div className="module-definition-editor" role="dialog" aria-modal="true" aria-label="Module definition editor">
            <div className="module-definition-editor__header">
              <h3>Edit definition</h3>
              <button type="button" onClick={() => setIsEditing(false)} aria-label="Close definition editor">×</button>
            </div>
            <label>
              Name
              <input value={draftName} onChange={(event) => setDraftName(event.target.value)} />
            </label>
            <ModuleDefinitionCanvas definition={definition} />
            <p>ModuleInput may fan out to several internal ports. Edit defaults below; instance overrides are preserved.</p>
            <div className="module-definition-editor__nodes">
              {definition.nodes.map((node) => (
                <label key={node.id}>
                  <span>{getNodeBehavior(node.type)?.template.displayName ?? node.type} · {node.id}</span>
                  <textarea
                    rows={5}
                    value={draftParams[node.id] ?? '{}'}
                    onChange={(event) => setDraftParams((current) => ({
                      ...current,
                      [node.id]: event.target.value,
                    }))}
                  />
                </label>
              ))}
            </div>
            <div className="module-definition-editor__footer">
              <button type="button" onClick={() => setIsEditing(false)}>Cancel</button>
              <button type="button" onClick={commitDefinition}>Save definition</button>
            </div>
          </div>
        </div>,
        document.body,
      ) : null}
    </aside>
  );
};

export default ModuleInspector;
