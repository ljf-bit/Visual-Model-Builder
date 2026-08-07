import React, { useRef } from 'react';

import { useLanguage } from '../../hooks/useLanguage';
import { getNodeDescription } from '../../i18n';
import { getNodesByCategory } from '../../registry';
import { useAppStore } from '../../store';
import {
  createProjectTemplate,
  insertBasicResidualBlock,
  type ProjectTemplateId,
} from '../../graph/projectTemplates';
import {
  importModuleDefinition,
  insertModuleDefinitionAfterNode,
} from '../../graph/moduleOperations';
import type { ModuleExportFile } from '../../types';

const Palette: React.FC = () => {
  const grouped = getNodesByCategory();
  const { language, t } = useLanguage();
  const isDirty = useAppStore((state) => state.isDirty);
  const project = useAppStore((state) => state.project);
  const selectedNodeId = useAppStore((state) => state.selectedNodeId);
  const applyGraphTransaction = useAppStore((state) => state.applyGraphTransaction);
  const setSelectedModuleSeriesId = useAppStore((state) => state.setSelectedModuleSeriesId);
  const moduleFileInputRef = useRef<HTMLInputElement>(null);

  const handleProjectTemplate = (templateId: ProjectTemplateId) => {
    if (isDirty && !window.confirm(t('palette.template.confirmReplace'))) {
      return;
    }
    applyGraphTransaction(createProjectTemplate(templateId));
  };

  const handleInsertBasicBlock = () => {
    if (!selectedNodeId) {
      window.alert(t('palette.template.blockUnavailable'));
      return;
    }
    const result = insertBasicResidualBlock(project, selectedNodeId);
    if (!result) {
      window.alert(t('palette.template.blockUnavailable'));
      return;
    }
    applyGraphTransaction(result.project, result.terminalNodeId);
  };

  const onDragStart = (event: React.DragEvent, nodeType: string) => {
    event.dataTransfer.setData('application/vmb-node-type', nodeType);
    event.dataTransfer.effectAllowed = 'move';
  };

  const insertDefinition = async (definitionId: string, sourceProject = project) => {
    if (!selectedNodeId) {
      window.alert('Select the upstream model node before inserting a module.');
      return;
    }
    const result = insertModuleDefinitionAfterNode(sourceProject, definitionId, selectedNodeId);
    if (result.errors.length > 0) {
      window.alert(result.errors.join('\n'));
      return;
    }
    applyGraphTransaction(result.project);
    setSelectedModuleSeriesId(result.seriesId);
  };

  const handleModuleFile = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    try {
      const parsed = JSON.parse(await file.text()) as ModuleExportFile;
      const result = importModuleDefinition(project, parsed);
      if (result.errors.length > 0) {
        window.alert(result.errors.join('\n'));
        return;
      }
      if (selectedNodeId) {
        await insertDefinition(result.definitionId, result.project);
      } else {
        applyGraphTransaction(result.project);
        window.alert('Module imported. Select an upstream node and use Insert.');
      }
    } catch {
      window.alert('The selected file is not a valid .vmb-module.json file.');
    }
  };

  return (
    <aside className="palette">
      <h2 className="palette-title">{t('palette.title')}</h2>
      <section className="palette-templates" aria-label={t('palette.templates')}>
        <h3 className="palette-category-title">{t('palette.templates')}</h3>
        <div className="palette-template-actions">
          <button type="button" onClick={() => void handleProjectTemplate('residual-cnn')}>
            {t('palette.template.residualCnn')}
          </button>
          <button type="button" onClick={() => void handleProjectTemplate('resnet-18')}>
            {t('palette.template.resnet18')}
          </button>
          <button type="button" onClick={() => void handleProjectTemplate('stage-stack-demo')}>
            {t('palette.template.stageStackDemo')}
          </button>
          <button type="button" onClick={() => void handleInsertBasicBlock()}>
            {t('palette.template.basicBlock')}
          </button>
        </div>
      </section>
      <section className="palette-templates" aria-label="Reusable modules">
        <h3 className="palette-category-title">Modules</h3>
        <div className="palette-template-actions">
          <button type="button" onClick={() => moduleFileInputRef.current?.click()}>
            Import .vmb-module.json
          </button>
          <input
            ref={moduleFileInputRef}
            type="file"
            accept=".json,.vmb-module.json,application/json"
            hidden
            onChange={(event) => void handleModuleFile(event)}
          />
          {project.modules?.definitions.map((definition) => (
            <button
              key={definition.id}
              type="button"
              onClick={() => void insertDefinition(definition.id)}
            >
              Insert {definition.name}
            </button>
          ))}
        </div>
      </section>
      {Object.entries(grouped).map(([category, behaviors]) => (
        <div key={category} className="palette-category">
          <h3 className="palette-category-title">{t(`palette.category.${category}`)}</h3>
          {category === 'train' ? (
            <div className="palette-guide">
              <div className="palette-guide-title">{t('palette.buildOrder')}</div>
              <div className="palette-guide-step">{t('palette.step.dataset')}</div>
              <div className="palette-guide-step">{t('palette.step.input')}</div>
              <div className="palette-guide-step">{t('palette.step.loss')}</div>
              <div className="palette-guide-step">{t('palette.step.trainer')}</div>
            </div>
          ) : null}
          <div className="palette-nodes">
            {behaviors.map((behavior) => (
              <div
                key={behavior.template.type}
                className={`palette-node palette-node--${category}`}
                draggable
                onDragStart={(event) => onDragStart(event, behavior.template.type)}
                title={getNodeDescription(behavior.template.type, behavior.template.description, language)}
              >
                <span className="palette-node-icon" aria-hidden="true" />
                <span>{behavior.template.displayName}</span>
              </div>
            ))}
          </div>
        </div>
      ))}
    </aside>
  );
};

export default Palette;
