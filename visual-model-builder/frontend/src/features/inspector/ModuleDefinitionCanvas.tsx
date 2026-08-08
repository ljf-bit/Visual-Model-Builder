import React, { useMemo } from 'react';
import {
  Background,
  Handle,
  Position,
  ReactFlow,
  ReactFlowProvider,
  type NodeProps,
} from '@xyflow/react';

import type { ModuleDefinition } from '../../types';
import { buildModuleDefinitionFlow } from './moduleDefinitionFlow';

function readPortIds(value: unknown): string[] {
  return Array.isArray(value) ? value.map(String) : [];
}

const DefinitionNode: React.FC<NodeProps> = ({ data }) => {
  const inputPortIds = readPortIds(data.inputPortIds);
  const outputPortIds = readPortIds(data.outputPortIds);
  return (
    <div className="module-definition-node">
      {inputPortIds.map((portId, index) => (
        <Handle
          key={portId}
          type="target"
          position={Position.Left}
          id={portId}
          title={portId}
          style={{ top: `${((index + 1) / (inputPortIds.length + 1)) * 100}%` }}
        />
      ))}
      <strong>{String(data.label)}</strong>
      <small>{String(data.localId)}</small>
      {outputPortIds.map((portId, index) => (
        <Handle
          key={portId}
          type="source"
          position={Position.Right}
          id={portId}
          title={portId}
          style={{ top: `${((index + 1) / (outputPortIds.length + 1)) * 100}%` }}
        />
      ))}
    </div>
  );
};

const BoundaryNode: React.FC<NodeProps> = ({ data }) => {
  const isInput = data.boundary === 'input';
  return (
    <div className="module-boundary-node">
      {!isInput ? <Handle type="target" position={Position.Left} id="input" /> : null}
      <strong>{String(data.label)}</strong>
      {isInput ? <Handle type="source" position={Position.Right} id="output" /> : null}
    </div>
  );
};

const nodeTypes = {
  DefinitionNode,
  ModuleBoundary: BoundaryNode,
};

interface ModuleDefinitionCanvasProps {
  definition: ModuleDefinition;
}

const ModuleDefinitionCanvas: React.FC<ModuleDefinitionCanvasProps> = ({ definition }) => {
  const { nodes, edges } = useMemo(() => buildModuleDefinitionFlow(definition), [definition]);

  return (
    <div className="module-definition-canvas">
      <ReactFlowProvider>
        <ReactFlow
          nodes={nodes}
          edges={edges}
          nodeTypes={nodeTypes}
          fitView
          nodesConnectable={false}
          elementsSelectable={false}
          panOnDrag
          zoomOnScroll
        >
          <Background />
        </ReactFlow>
      </ReactFlowProvider>
    </div>
  );
};

export default ModuleDefinitionCanvas;
