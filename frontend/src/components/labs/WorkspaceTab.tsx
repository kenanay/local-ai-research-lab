'use client';

import React from 'react';
import {
  Database,
  Layers,
  Server,
  Target
} from 'lucide-react';

export function WorkspaceTab({ ctx }: { ctx: any }) {
  return (
          <div className="space-y-6">
            <div className="glass-panel rounded-2xl p-6 border border-slate-800 space-y-4">
              <div className="flex items-center justify-between">
                <div>
                  <h3 className="text-lg font-bold text-white flex items-center space-x-2">
                    <Server className="w-5 h-5 text-indigo-400" />
                    <span>Compute & Execution Target Yönetimi</span>
                  </h3>
                  <p className="text-xs text-slate-400">
                    &quot;Local-First ama Local-Only Değil&quot; ilkesi doğrultusunda aynı kodu farklı hedeflerde çalıştırma katmanı
                  </p>
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 pt-2">
                <div className="p-4 rounded-xl border glass-panel-glow border-indigo-500/50 space-y-2">
                  <div className="flex items-center justify-between text-xs">
                    <span className="px-2 py-0.5 rounded bg-indigo-500/20 text-indigo-300 font-mono font-bold">AKTİF HEDEF</span>
                    <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
                  </div>
                  <h4 className="font-bold text-white text-sm">Local CPU / MPS</h4>
                  <p className="text-xs text-slate-400">Apple Silicon M-Series Metal Acceleration</p>
                  <div className="text-[11px] font-mono text-slate-500 pt-2 border-t border-slate-800">
                    Core: 8 | Unified RAM: 16 GB
                  </div>
                </div>

                <div className="p-4 rounded-xl border glass-panel border-slate-800 space-y-2 opacity-80 hover:opacity-100 transition-opacity">
                  <div className="flex items-center justify-between text-xs">
                    <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-400 font-mono">KONFİGÜRE EDİLEBİLİR</span>
                    <span className="w-2 h-2 rounded-full bg-amber-400" />
                  </div>
                  <h4 className="font-bold text-white text-sm">Remote CUDA GPU</h4>
                  <p className="text-xs text-slate-400">SSH Server / Cloud VM (RunPod / Lambda)</p>
                  <div className="text-[11px] font-mono text-slate-500 pt-2 border-t border-slate-800">
                    Driver: CUDA 12.x Ready
                  </div>
                </div>

                <div className="p-4 rounded-xl border glass-panel border-slate-800 space-y-2 opacity-70">
                  <div className="flex items-center justify-between text-xs">
                    <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-400 font-mono">CLUSTER</span>
                    <span className="w-2 h-2 rounded-full bg-slate-600" />
                  </div>
                  <h4 className="font-bold text-white text-sm">Slurm / Multi-GPU</h4>
                  <p className="text-xs text-slate-400">Yüksek başarımlı akademik HPC kümeleri</p>
                  <div className="text-[11px] font-mono text-slate-500 pt-2 border-t border-slate-800">
                    DDP / FSDP Orchestration
                  </div>
                </div>

                <div className="p-4 rounded-xl border glass-panel border-slate-800 space-y-2 opacity-70">
                  <div className="flex items-center justify-between text-xs">
                    <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-400 font-mono">CONTAINER</span>
                    <span className="w-2 h-2 rounded-full bg-slate-600" />
                  </div>
                  <h4 className="font-bold text-white text-sm">Kubernetes AI Engine</h4>
                  <p className="text-xs text-slate-400">Bulut ölçeğinde worker pod yönetimi</p>
                  <div className="text-[11px] font-mono text-slate-500 pt-2 border-t border-slate-800">
                    KubeFlow / Ray Core
                  </div>
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              <div className="glass-panel rounded-2xl p-6 border border-slate-800 space-y-4">
                <div className="flex items-center justify-between">
                  <h4 className="font-bold text-white flex items-center space-x-2 text-sm">
                    <Database className="w-4 h-4 text-cyan-400" />
                    <span>Kayıtlı Datasetler (Data Lineage)</span>
                  </h4>
                  <span className="text-xs font-mono text-slate-500">datasets/</span>
                </div>
                <div className="space-y-2.5">
                  <div className="p-3 rounded-xl bg-slate-900/60 border border-slate-800 flex items-center justify-between">
                    <div>
                      <span className="font-semibold text-xs text-slate-200 block">AI Papers Canonical Corpus</span>
                      <span className="text-[11px] text-slate-500 font-mono">12,450 örnek • Parquet • 42.8 MB</span>
                    </div>
                    <span className="text-[10px] px-2 py-0.5 rounded bg-cyan-500/20 text-cyan-300 font-mono">
                      CANONICAL
                    </span>
                  </div>
                  <div className="p-3 rounded-xl bg-slate-900/60 border border-slate-800 flex items-center justify-between">
                    <div>
                      <span className="font-semibold text-xs text-slate-200 block">Mini-GPT Pretraining Tokenized</span>
                      <span className="text-[11px] text-slate-500 font-mono">85,000 sequence • JSONL • 115.2 MB</span>
                    </div>
                    <span className="text-[10px] px-2 py-0.5 rounded bg-indigo-500/20 text-indigo-300 font-mono">
                      COMPILED
                    </span>
                  </div>
                </div>
              </div>

              <div className="glass-panel rounded-2xl p-6 border border-slate-800 space-y-4">
                <div className="flex items-center justify-between">
                  <h4 className="font-bold text-white flex items-center space-x-2 text-sm">
                    <Layers className="w-4 h-4 text-emerald-400" />
                    <span>Model Mimarileri & Konfigürasyon</span>
                  </h4>
                  <span className="text-xs font-mono text-slate-500">configs/model_config.yaml</span>
                </div>
                <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800 space-y-3 font-mono text-xs">
                  <div className="flex justify-between">
                    <span className="text-slate-400">Model Tipi:</span>
                    <span className="text-white font-bold">Mini-GPT v0.1</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-400">Architecture:</span>
                    <span className="text-emerald-300">Causal Decoder Transformer</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-400">Context Window:</span>
                    <span className="text-slate-200">512 Tokens</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-400">Hidden Dim / Layers:</span>
                    <span className="text-slate-200">d_model: 256 | 6 Layers | 8 Heads</span>
                  </div>
                  <div className="flex justify-between pt-2 border-t border-slate-800">
                    <span className="text-slate-400">Parametre Sayısı:</span>
                    <span className="text-indigo-400 font-bold">~12.4 Milyon (M)</span>
                  </div>
                </div>
              </div>
            </div>
          </div>
  );
}
