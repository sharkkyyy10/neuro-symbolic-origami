// Types of the committed data files and loaders.
import type { Node, ParamKind } from "./nso";

export interface ParamMeta {
  index: number;
  path: string;
  label: string;
  kind: ParamKind;
  value: number;
  min: number;
  max: number;
}

export interface ProgramEntry {
  id: string;
  title: string;
  seed: number;
  organic: boolean;
  bytes: number;
  bytes_unnamed: number;
  bytes_with_residual: number;
  nso_b64: string;
  n_params: number;
  n_primitives: number;
  params: ParamMeta[];
  tree: Node;
  glsl: string;
  iou_program: number;
  iou_residual: number;
  residual: { res: number; scale: number; nonzero: number; bytes: number; b64: string };
}

export interface ProgramsDoc {
  version: number;
  generated_by: string;
  residual_tau: number;
  programs: ProgramEntry[];
}

export interface MbbPoint {
  budget: number;
  quality: number;
  ci_low: number;
  ci_high: number;
  n: number;
}

export interface MbbDoc {
  protocol: string;
  task: string;
  quality_metric: string;
  budget_unit: string;
  runs: { method: string; points: MbbPoint[] }[];
  environment: Record<string, unknown>;
  generated_by: string;
}

export async function loadJson<T>(path: string): Promise<T> {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  return (await res.json()) as T;
}
