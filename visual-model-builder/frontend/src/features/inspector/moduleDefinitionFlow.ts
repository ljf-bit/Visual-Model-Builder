import type { Edge, Node } from '@xyflow/react';

import { getNodeBehavior } from '../../registry';
import type { ModuleDefinition } from '../../types';

function portIdsForNode(nodeType: string): { inputPortIds: string[]; outputPortIds: string[] } {
  const template = getNodeBehavior(nodeType)?.template;
  return {
    inputPortIds: template?.inputPortIds ?? (template?.inputPorts ? ['input'] : []),
    outputPortIds: template?.outputPortIds ?? (template?.outputPorts ? ['output'] : []),
  };
}

export function buildModuleDefinitionFlow(definition: ModuleDefinition): {
  nodes: Node[];
  edges: Edge[];
} {
  const xs = definition.nodes.map((node) => node.position.x);
  const ys = definition.nodes.map((node) => node.position.y);
  const minX = Math.min(...xs, 0);
  const maxX = Math.max(...xs, 0);
  const centerY = ys.length > 0 ? (Math.min(...ys) + Math.max(...ys)) / 2 : 0;
  const graphNodes: Node[] = [
    {
      id: '__module_input__',
      type: 'ModuleBoundary',
      position: { x: minX - 240, y: centerY },
      data: {
        label: 'ModuleInput',
        boundary: 'input',
        inputPortIds: [],
        outputPortIds: ['output'],
      },
      draggable: false,
    },
    ...definition.nodes.map((node) => ({
      id: node.id,
      type: 'DefinitionNode',
      position: node.position,
      data: {
        label: node.data.label,
        localId: node.id,
        nodeType: node.type,
        ...portIdsForNode(node.type),
      },
      draggable: false,
    })),
    {
      id: '__module_output__',
      type: 'ModuleBoundary',
      position: { x: maxX + 260, y: centerY },
      data: {
        label: 'ModuleOutput',
        boundary: 'output',
        inputPortIds: ['input'],
        outputPortIds: [],
      },
      draggable: false,
    },
  ];
  const graphEdges: Edge[] = [
    ...definition.edges.map((edge) => ({
      ...edge,
      sourceHandle: edge.sourceHandle ?? 'output',
      targetHandle: edge.targetHandle ?? 'input',
    })),
    ...definition.inputBindings.map((binding, index) => ({
      id: `module-input-${index}`,
      source: '__module_input__',
      target: binding.nodeId,
      sourceHandle: 'output',
      targetHandle: binding.handle,
      animated: true,
    })),
    {
      id: 'module-output',
      source: definition.outputBinding.nodeId,
      target: '__module_output__',
      sourceHandle: definition.outputBinding.handle,
      targetHandle: 'input',
      animated: true,
    },
  ];
  return { nodes: graphNodes, edges: graphEdges };
}
