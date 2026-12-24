/**
 * Shared TypeScript types for Local AI Research Lab frontend.
 */

export type TabId =
  | 'journey'
  | 'datalab'
  | 'tokenizer'
  | 'tensor'
  | 'attention'
  | 'transformer'
  | 'minigpt'
  | 'training'
  | 'evaluation'
  | 'rag'
  | 'finetuning'
  | 'multimodal'
  | 'scaling'
  | 'atlas'
  | 'post_training'
  | 'serving'
  | 'simulator'
  | 'applications'
  | 'mlops'
  | 'security'
  | 'workspace';

export interface SystemInfo {
  python_version: string;
  os: string;
  arch: string;
  pytorch_installed: boolean;
  pytorch_version?: string;
  device: string;
  mps_available: boolean;
  cuda_available: boolean;
}

export interface JourneyStage {
  id: number;
  title: string;
  category: string;
  summary: string;
  formula: string;
  hardware: string;
  code_module: string;
  key_concepts: string[];
  difficulty: string;
}

export interface IngestedRecord {
  id: string;
  filename: string;
  relative_path: string;
  media_type: string;
  extension: string;
  sha256: string;
  size_bytes: number;
  created_at: string;
  source: string;
  dataset_version: string;
  parser_name: string;
  char_count: number;
  word_count: number;
  extracted_preview: string;
}

export interface CanonicalRecord {
  id: string;
  source_id: string;
  filename: string;
  text: string;
  char_count: number;
  word_count: number;
  sha256: string;
  cleaning_stats: any;
  pii_stats: any;
  metadata: any;
}

export interface IngestionPedagogy {
  what: string;
  why: string;
  lineage_step: string;
  hardware_aspect: string;
}

export interface AttentionResult {
  tokens: string[];
  d_k: number;
  weights: number[][];
  formula: string;
  pedagogy: {
    what: string;
    why: string;
    math_explanation: string;
    hardware_aspect: string;
  };
}

export interface TokenizerResult {
  text: string;
  char_level: { count: number; tokens: string[] };
  word_level: { count: number; tokens: string[] };
  subword_bpe_sim: { count: number; tokens: string[] };
  pedagogy: {
    what: string;
    why: string;
    math_explanation: string;
    hardware_aspect: string;
  };
}

export interface VramResult {
  total_vram_gb: number;
  model_weights_gb: number;
  gradients_gb: number;
  optimizer_states_gb: number;
  kv_cache_gb: number;
  fits_in_24gb: boolean;
  fits_in_80gb: boolean;
  pedagogy: {
    what: string;
    why: string;
    math_explanation: string;
    hardware_aspect: string;
  };
}
