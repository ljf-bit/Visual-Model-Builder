import React, { useMemo } from 'react';

import type { ModuleDefinition } from '../../types';

interface ModuleTopologyPreviewProps {
  definition?: ModuleDefinition;
}

const ModuleTopologyPreview: React.FC<ModuleTopologyPreviewProps> = ({ definition }) => {
  const preview = useMemo(() => {
    if (!definition || definition.nodes.length === 0) return null;
    const minX = Math.min(...definition.nodes.map((node) => node.position.x));
    const minY = Math.min(...definition.nodes.map((node) => node.position.y));
    const maxX = Math.max(...definition.nodes.map((node) => node.position.x));
    const maxY = Math.max(...definition.nodes.map((node) => node.position.y));
    const width = Math.max(1, maxX - minX);
    const height = Math.max(1, maxY - minY);
    const positions = new Map(definition.nodes.map((node) => [node.id, {
      x: 24 + ((node.position.x - minX) / width) * 252,
      y: 24 + ((node.position.y - minY) / height) * 62,
    }]));
    return { positions, nodes: definition.nodes, edges: definition.edges };
  }, [definition]);

  if (!preview) {
    return <div className="module-topology-preview module-topology-preview--empty">No preview</div>;
  }

  return (
    <svg
      className="module-topology-preview"
      viewBox="0 0 300 110"
      role="img"
      aria-label={`${definition?.name ?? 'Module'} topology preview`}
    >
      {preview.edges.map((edge) => {
        const source = preview.positions.get(edge.source);
        const target = preview.positions.get(edge.target);
        if (!source || !target) return null;
        const midX = (source.x + target.x) / 2;
        return (
          <path
            key={edge.id}
            className="module-topology-preview__edge"
            d={`M ${source.x + 9} ${source.y} C ${midX} ${source.y}, ${midX} ${target.y}, ${target.x - 9} ${target.y}`}
          />
        );
      })}
      {preview.nodes.map((node) => {
        const position = preview.positions.get(node.id)!;
        return (
          <g key={node.id} transform={`translate(${position.x - 9} ${position.y - 9})`}>
            <rect
              className={`module-topology-preview__node module-topology-preview__node--${node.type.toLowerCase()}`}
              width="18"
              height="18"
              rx="4"
            />
            <title>{node.data.label}</title>
          </g>
        );
      })}
    </svg>
  );
};

export default React.memo(ModuleTopologyPreview);
