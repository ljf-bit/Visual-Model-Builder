/**
 * API service for communicating with the FastAPI backend.
 *
 * All backend calls are centralized here.
 * Base URL is configurable via environment variable VITE_API_BASE_URL.
 */

import type {
  GenerateCodeResponse,
  InferShapesResponse,
  InspectDatasetResponse,
  ProjectGraph,
  TrainingDiagnosticsResponse,
  TrainingRunDetailResponse,
  TrainingRunListResponse,
  RunTrainingResponse,
  TrainingJobResponse,
  ValidateGraphResponse,
} from '../types';

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000';

async function getApiError(res: Response): Promise<Error> {
  let detail = '';

  try {
    const payload = await res.json() as { detail?: unknown };
    if (typeof payload.detail === 'string') {
      detail = payload.detail;
    }
  } catch {
    // The backend may return an empty or non-JSON error response.
  }

  return new Error(`API error ${res.status}: ${detail || res.statusText || 'Request failed'}`);
}

async function post<T>(path: string, body: unknown, signal?: AbortSignal): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok) {
    throw await getApiError(res);
  }
  return res.json() as Promise<T>;
}

async function get<T>(path: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, { signal });
  if (!res.ok) {
    throw await getApiError(res);
  }
  return res.json() as Promise<T>;
}

// ============================================================
// Public API
// ============================================================

/** Health check */
export async function healthCheck(): Promise<{ status: string }> {
  return get('/health');
}

/** Validate the project graph */
export async function validateGraph(project: ProjectGraph, signal?: AbortSignal): Promise<ValidateGraphResponse> {
  return post('/validate-graph', { project }, signal);
}

/** Infer shapes for all nodes */
export async function inferShapes(project: ProjectGraph, signal?: AbortSignal): Promise<InferShapesResponse> {
  return post('/infer-shapes', { project }, signal);
}

/** Generate PyTorch code from the graph */
export async function generateCode(project: ProjectGraph): Promise<GenerateCodeResponse> {
  return post('/generate-code', { project });
}

/** Validate a training graph */
export async function validateTrainingGraph(project: ProjectGraph, signal?: AbortSignal): Promise<ValidateGraphResponse> {
  return post('/validate-training-graph', { project }, signal);
}

/** Generate a training script from the graph */
export async function generateTrainingCode(project: ProjectGraph): Promise<GenerateCodeResponse> {
  return post('/generate-training-code', { project });
}

/** Execute the Phase 2 training loop */
export async function runTraining(project: ProjectGraph): Promise<RunTrainingResponse> {
  return post('/run-training', { project });
}

/** Create an asynchronous training job */
export async function createTrainingJob(project: ProjectGraph): Promise<TrainingJobResponse> {
  return post('/training-jobs', { project });
}

/** Poll an asynchronous training job */
export async function getTrainingJob(jobId: string, signal?: AbortSignal): Promise<TrainingJobResponse> {
  return get(`/training-jobs/${jobId}`, signal);
}

/** Request best-effort cancellation for an asynchronous training job */
export async function cancelTrainingJob(jobId: string): Promise<TrainingJobResponse> {
  return post(`/training-jobs/${jobId}/cancel`, {});
}

/** List persisted backend training runs */
export async function getTrainingRuns(limit = 50): Promise<TrainingRunListResponse> {
  return get(`/training-runs?limit=${encodeURIComponent(String(limit))}`);
}

/** Load one persisted backend training run summary */
export async function getTrainingRun(runId: string): Promise<TrainingRunDetailResponse> {
  return get(`/training-runs/${encodeURIComponent(runId)}`);
}

/** Diagnose a training graph before running it */
export async function diagnoseTrainingGraph(project: ProjectGraph): Promise<TrainingDiagnosticsResponse> {
  return post('/diagnose-training-graph', { project });
}

/** Inspect a dataset config before training */
export async function inspectDataset(config: Record<string, unknown>): Promise<InspectDatasetResponse> {
  return post('/inspect-dataset', { config });
}
