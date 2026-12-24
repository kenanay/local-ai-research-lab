'use client';

import React from 'react';
import {
  Activity,
  Compass,
  Cpu,
  Layers,
  Network,
  Play,
  RefreshCw,
  Scale,
  Sparkles,
  Table
} from 'lucide-react';

export function ScalingTab({ ctx }: { ctx: any }) {
  const {
    advisorGpuMemoryGb,
    advisorGpusAvailable,
    advisorIsMoe,
    advisorLoading,
    advisorModelParamsB,
    advisorResult,
    advisorSeqLen,
    commActiveRingStep,
    commBenchLoading,
    commBenchResult,
    commDataSizeMb,
    commInterconnectKey,
    commPrimitive,
    commWorldSize,
    cpAlgorithm,
    cpLoading,
    cpResult,
    cpSeqLen,
    cpSize,
    meshCpSize,
    meshGpusPerNode,
    meshLoading,
    meshNodes,
    meshPpSize,
    meshResult,
    meshTpSize,
    moeCapacityFactor,
    moeEpSize,
    moeLoading,
    moeResult,
    moeTokensPerBatch,
    moeTopK,
    moeTotalExperts,
    parallelSimResult,
    precision,
    rooflineHardwareKey,
    rooflineResult,
    runAdviseDistributed,
    runCommBenchmark,
    runDecomposeMesh,
    runRooflineAnalysis,
    runScaleMemoryProfile,
    runSimulateCP,
    runSimulateMoE,
    runSimulateParallel,
    scaleBatchSize,
    scaleGradCkpt,
    scaleMemoryLoading,
    scaleMemoryProfile,
    scaleModelName,
    scaleOptimizer,
    scalePrecision,
    scalePresetsData,
    scaleSeqLen,
    scaleSubTab,
    scaleWorldSize,
    scaleZeroStage,
    setAdvisorGpuMemoryGb,
    setAdvisorGpusAvailable,
    setAdvisorIsMoe,
    setAdvisorModelParamsB,
    setAdvisorSeqLen,
    setCommActiveRingStep,
    setCommDataSizeMb,
    setCommInterconnectKey,
    setCommPrimitive,
    setCommWorldSize,
    setCpAlgorithm,
    setCpSeqLen,
    setCpSize,
    setMeshCpSize,
    setMeshGpusPerNode,
    setMeshNodes,
    setMeshPpSize,
    setMeshTpSize,
    setMoeCapacityFactor,
    setMoeEpSize,
    setMoeTokensPerBatch,
    setMoeTopK,
    setMoeTotalExperts,
    setRooflineHardwareKey,
    setScaleBatchSize,
    setScaleGradCkpt,
    setScaleModelName,
    setScaleOptimizer,
    setScalePrecision,
    setScaleSeqLen,
    setScaleSubTab,
    setScaleWorldSize,
    setScaleZeroStage,
  } = ctx;

  return (
          <div className="space-y-8 animate-in fade-in duration-500">
            {/* Header */}
            <div className="glass-panel p-6 sm:p-8 rounded-3xl border border-emerald-500/20 bg-gradient-to-br from-slate-900/90 via-slate-900/60 to-emerald-950/20 relative overflow-hidden">
              <div className="absolute top-0 right-0 w-96 h-96 bg-emerald-500/10 rounded-full blur-3xl -z-10 pointer-events-none" />
              <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
                <div className="space-y-2">
                  <div className="flex items-center space-x-3">
                    <span className="p-2.5 rounded-2xl bg-emerald-500/20 border border-emerald-500/30 text-emerald-400">
                      <Network className="w-6 h-6" />
                    </span>
                    <div>
                      <div className="flex items-center space-x-2">
                        <span className="text-xs font-mono font-bold px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">
                          Faz 13 & 18
                        </span>
                        <span className="text-xs text-slate-400 font-mono">Bölüm 42-45, 102 & 104</span>
                      </div>
                      <h2 className="text-2xl font-bold tracking-tight text-white mt-1">
                        Distributed AI Lab: Multi-Node Scaling, CP, MoE & 4D Mesh
                      </h2>
                    </div>
                  </div>
                  <p className="text-sm text-slate-400 max-w-3xl">
                    10M'dan 1 Milyar Parametreye Model Ölçekleme, VRAM Bütçeleme, DDP/FSDP/TP/PP/CP/EP Paralellik Stratejileri, Ring All-Reduce & All-to-All Halka Senkronizasyonu, Roofline Analizi, 4D Paralel Mesh ve Dağıtık Strateji Karar Ağacı.
                  </p>
                </div>

                <div className="flex flex-wrap md:flex-col items-end gap-2 text-xs font-mono">
                  <div className="px-3 py-1.5 rounded-lg bg-slate-900/80 border border-emerald-500/30 text-emerald-300">
                    <span className="text-slate-400">Ölçek:</span> {scaleModelName} ({scalePresetsData?.breakdowns?.[scaleModelName]?.total_params_million || '300'}M Params)
                  </div>
                  <div className="px-3 py-1.5 rounded-lg bg-slate-900/80 border border-cyan-500/30 text-cyan-300">
                    <span className="text-slate-400">Tahmini VRAM:</span> {scaleMemoryProfile?.memory_breakdown_gb?.total || 23.6} GB
                  </div>
                  <div className="px-3 py-1.5 rounded-lg bg-slate-900/80 border border-purple-500/30 text-purple-300">
                    <span className="text-slate-400">GPU Kümesi:</span> {scaleWorldSize}x GPU (DDP / FSDP / Mesh)
                  </div>
                </div>
              </div>

              {/* Subtab Navigation */}
              <div className="flex flex-wrap gap-2 mt-6 pt-6 border-t border-slate-800/80">
                <button
                  id="tab-scale-model"
                  onClick={() => setScaleSubTab('model_scaling')}
                  className={`flex items-center space-x-2 px-3.5 py-2 rounded-xl text-xs font-semibold transition-all ${
                    scaleSubTab === 'model_scaling'
                      ? 'bg-emerald-600 text-white shadow-lg shadow-emerald-600/30'
                      : 'bg-slate-900/60 text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 border border-slate-800'
                  }`}
                >
                  <Layers className="w-4 h-4" />
                  <span>1. Model Ölçekleme & VRAM</span>
                </button>
                <button
                  id="tab-scale-parallel"
                  onClick={() => setScaleSubTab('parallel_mesh')}
                  className={`flex items-center space-x-2 px-3.5 py-2 rounded-xl text-xs font-semibold transition-all ${
                    scaleSubTab === 'parallel_mesh'
                      ? 'bg-emerald-600 text-white shadow-lg shadow-emerald-600/30'
                      : 'bg-slate-900/60 text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 border border-slate-800'
                  }`}
                >
                  <Network className="w-4 h-4" />
                  <span>2. Dağıtık Stratejiler (DDP, FSDP, TP, PP)</span>
                </button>
                <button
                  id="tab-scale-comm"
                  onClick={() => setScaleSubTab('comm_simulator')}
                  className={`flex items-center space-x-2 px-3.5 py-2 rounded-xl text-xs font-semibold transition-all ${
                    scaleSubTab === 'comm_simulator'
                      ? 'bg-emerald-600 text-white shadow-lg shadow-emerald-600/30'
                      : 'bg-slate-900/60 text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 border border-slate-800'
                  }`}
                >
                  <Activity className="w-4 h-4" />
                  <span>3. Halka Senkronizasyonu</span>
                </button>
                <button
                  id="tab-scale-roofline"
                  onClick={() => setScaleSubTab('roofline_lab')}
                  className={`flex items-center space-x-2 px-3.5 py-2 rounded-xl text-xs font-semibold transition-all ${
                    scaleSubTab === 'roofline_lab'
                      ? 'bg-emerald-600 text-white shadow-lg shadow-emerald-600/30'
                      : 'bg-slate-900/60 text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 border border-slate-800'
                  }`}
                >
                  <Cpu className="w-4 h-4" />
                  <span>4. Roofline Modeli</span>
                </button>
                <button
                  id="tab-scale-cp"
                  onClick={() => {
                    setScaleSubTab('cp_lab');
                    if (!cpResult) runSimulateCP(scaleModelName, cpSize, cpSeqLen, cpAlgorithm);
                  }}
                  className={`flex items-center space-x-2 px-3.5 py-2 rounded-xl text-xs font-semibold transition-all ${
                    scaleSubTab === 'cp_lab'
                      ? 'bg-emerald-600 text-white shadow-lg shadow-emerald-600/30'
                      : 'bg-slate-900/60 text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 border border-slate-800'
                  }`}
                >
                  <Sparkles className="w-4 h-4 text-cyan-400" />
                  <span>5. Context Parallelism (Ring / Ulysses)</span>
                </button>
                <button
                  id="tab-scale-moe"
                  onClick={() => {
                    setScaleSubTab('moe_ep_lab');
                    if (!moeResult) runSimulateMoE(moeTotalExperts, moeTopK, moeEpSize, moeTokensPerBatch, moeCapacityFactor);
                  }}
                  className={`flex items-center space-x-2 px-3.5 py-2 rounded-xl text-xs font-semibold transition-all ${
                    scaleSubTab === 'moe_ep_lab'
                      ? 'bg-emerald-600 text-white shadow-lg shadow-emerald-600/30'
                      : 'bg-slate-900/60 text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 border border-slate-800'
                  }`}
                >
                  <Layers className="w-4 h-4 text-purple-400" />
                  <span>6. Expert Parallelism (MoE EP)</span>
                </button>
                <button
                  id="tab-scale-mesh"
                  onClick={() => {
                    setScaleSubTab('mesh_4d_lab');
                    if (!meshResult) runDecomposeMesh(meshNodes, meshGpusPerNode, meshTpSize, meshPpSize, meshCpSize);
                  }}
                  className={`flex items-center space-x-2 px-3.5 py-2 rounded-xl text-xs font-semibold transition-all ${
                    scaleSubTab === 'mesh_4d_lab'
                      ? 'bg-emerald-600 text-white shadow-lg shadow-emerald-600/30'
                      : 'bg-slate-900/60 text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 border border-slate-800'
                  }`}
                >
                  <Cpu className="w-4 h-4 text-amber-400" />
                  <span>7. 4D Parallel Mesh (DP×TP×PP×CP)</span>
                </button>
                <button
                  id="tab-scale-advisor"
                  onClick={() => {
                    setScaleSubTab('decision_tree_lab');
                    if (!advisorResult) runAdviseDistributed(advisorModelParamsB, advisorSeqLen, advisorIsMoe, advisorGpuMemoryGb, advisorGpusAvailable);
                  }}
                  className={`flex items-center space-x-2 px-3.5 py-2 rounded-xl text-xs font-semibold transition-all ${
                    scaleSubTab === 'decision_tree_lab'
                      ? 'bg-emerald-600 text-white shadow-lg shadow-emerald-600/30'
                      : 'bg-slate-900/60 text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 border border-slate-800'
                  }`}
                >
                  <Compass className="w-4 h-4 text-emerald-400" />
                  <span>8. Dağıtık Karar Ağacı Danışmanı</span>
                </button>
              </div>
            </div>

            {/* ================================================================= */}
            {/* SUBTAB 1: MODEL SCALING & VRAM BUDGET ESTIMATOR                    */}
            {/* ================================================================= */}
            {scaleSubTab === 'model_scaling' && (
              <div className="space-y-6">
                {/* Model Presets Cards */}
                <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-5 gap-3">
                  {['10M', '50M', '100M', '300M', '1B'].map((presetKey) => {
                    const preset = scalePresetsData?.presets?.[presetKey];
                    const breakdown = scalePresetsData?.breakdowns?.[presetKey];
                    const isSelected = scaleModelName === presetKey;
                    return (
                      <button
                        key={presetKey}
                        onClick={() => {
                          setScaleModelName(presetKey);
                          runScaleMemoryProfile(presetKey, scaleBatchSize, scaleSeqLen, scalePrecision, scaleOptimizer, scaleGradCkpt, scaleZeroStage, scaleWorldSize);
                          runSimulateParallel(presetKey, scaleWorldSize, 32, scaleSeqLen, scalePrecision);
                        }}
                        className={`p-4 rounded-2xl border text-left transition-all ${
                          isSelected
                            ? 'bg-emerald-950/40 border-emerald-500 shadow-lg shadow-emerald-500/20'
                            : 'bg-slate-900/40 border-slate-800 hover:bg-slate-800/30'
                        }`}
                      >
                        <div className="flex items-center justify-between">
                          <span className="text-xs font-mono font-bold text-emerald-400">{presetKey}</span>
                          {isSelected && <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />}
                        </div>
                        <div className="text-sm font-bold text-white mt-1">
                          {breakdown ? `${breakdown.total_params_million}M` : presetKey}
                        </div>
                        <div className="text-[11px] text-slate-400 font-mono mt-1 space-y-0.5">
                          <div>L={preset?.num_layers || '-'} • d={preset?.hidden_dim || '-'}</div>
                          <div>Heads={preset?.num_heads || '-'}</div>
                        </div>
                      </button>
                    );
                  })}
                </div>

                {/* Hyperparameters & Controls */}
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                  <div className="lg:col-span-5 space-y-6">
                    <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                      <h3 className="text-sm font-semibold text-white flex items-center justify-between">
                        <span>Eğitim & Çıkarım Konfigürasyonu</span>
                        <span className="text-xs text-emerald-400 font-mono">Bölüm 42</span>
                      </h3>

                      <div className="grid grid-cols-2 gap-3 text-xs">
                        <div className="space-y-1">
                          <span className="text-slate-400 font-medium">Batch Size (B):</span>
                          <select
                            value={scaleBatchSize}
                            onChange={(e) => setScaleBatchSize(Number(e.target.value))}
                            className="w-full px-3 py-2 rounded-lg bg-slate-900 border border-slate-800 text-white font-mono"
                          >
                            <option value={1}>1 (Micro-batch)</option>
                            <option value={2}>2</option>
                            <option value={4}>4 (Standart)</option>
                            <option value={8}>8</option>
                            <option value={16}>16</option>
                            <option value={32}>32 (Yüksek)</option>
                          </select>
                        </div>
                        <div className="space-y-1">
                          <span className="text-slate-400 font-medium">Bağlam Boyutu (Seq Len):</span>
                          <select
                            value={scaleSeqLen}
                            onChange={(e) => setScaleSeqLen(Number(e.target.value))}
                            className="w-full px-3 py-2 rounded-lg bg-slate-900 border border-slate-800 text-white font-mono"
                          >
                            <option value={512}>512 tokens</option>
                            <option value={1024}>1024 tokens</option>
                            <option value={2048}>2048 (Standart)</option>
                            <option value={4096}>4096 tokens</option>
                          </select>
                        </div>
                      </div>

                      <div className="grid grid-cols-2 gap-3 text-xs">
                        <div className="space-y-1">
                          <span className="text-slate-400 font-medium">Duyarlık (Precision):</span>
                          <select
                            value={scalePrecision}
                            onChange={(e) => setScalePrecision(e.target.value)}
                            className="w-full px-3 py-2 rounded-lg bg-slate-900 border border-slate-800 text-white font-mono"
                          >
                            <option value="bf16">BF16 / FP16 (2 byte/param)</option>
                            <option value="fp32">FP32 (4 byte/param)</option>
                            <option value="int8">INT8 (1 byte/param)</option>
                            <option value="int4">INT4 / NF4 (0.5 byte)</option>
                          </select>
                        </div>
                        <div className="space-y-1">
                          <span className="text-slate-400 font-medium">Optimizatör:</span>
                          <select
                            value={scaleOptimizer}
                            onChange={(e) => setScaleOptimizer(e.target.value)}
                            className="w-full px-3 py-2 rounded-lg bg-slate-900 border border-slate-800 text-white font-mono"
                          >
                            <option value="adamw">AdamW (12-16B / param)</option>
                            <option value="sgd">SGD + Momentum (8B / param)</option>
                            <option value="none">Yok (Sadece Çıkarım/Inference)</option>
                          </select>
                        </div>
                      </div>

                      {/* ZeRO Stage & Checkpointing */}
                      <div className="grid grid-cols-2 gap-3 text-xs pt-2">
                        <div className="space-y-1">
                          <span className="text-slate-400 font-medium">FSDP / ZeRO Stage:</span>
                          <select
                            value={scaleZeroStage}
                            onChange={(e) => setScaleZeroStage(Number(e.target.value))}
                            className="w-full px-3 py-2 rounded-lg bg-slate-900 border border-slate-800 text-white font-mono"
                          >
                            <option value={0}>ZeRO-0 (Klasik DDP)</option>
                            <option value={1}>ZeRO-1 (Optimizer Sharding)</option>
                            <option value={2}>ZeRO-2 (Grad + Opt Sharding)</option>
                            <option value={3}>ZeRO-3 / FSDP (Full Sharding)</option>
                          </select>
                        </div>
                        <div className="space-y-1">
                          <span className="text-slate-400 font-medium">GPU Sayısı (World Size):</span>
                          <select
                            value={scaleWorldSize}
                            onChange={(e) => setScaleWorldSize(Number(e.target.value))}
                            className="w-full px-3 py-2 rounded-lg bg-slate-900 border border-slate-800 text-white font-mono"
                          >
                            <option value={1}>1 GPU</option>
                            <option value={2}>2 GPU</option>
                            <option value={4}>4 GPU</option>
                            <option value={8}>8 GPU</option>
                            <option value={16}>16 GPU</option>
                          </select>
                        </div>
                      </div>

                      <div className="pt-2">
                        <label className="flex items-center space-x-2 text-xs text-slate-300 cursor-pointer">
                          <input
                            type="checkbox"
                            checked={scaleGradCkpt}
                            onChange={(e) => setScaleGradCkpt(e.target.checked)}
                            className="rounded bg-slate-900 border-slate-800 text-emerald-500 focus:ring-emerald-500"
                          />
                          <span>Gradient (Activation) Checkpointing Etkinleştir (~%65 bellek tasarrufu)</span>
                        </label>
                      </div>

                      <button
                        id="btn-calc-scale-memory"
                        onClick={() => runScaleMemoryProfile()}
                        disabled={scaleMemoryLoading}
                        className="w-full py-2.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white font-medium text-xs flex items-center justify-center space-x-2 shadow-lg shadow-emerald-600/30 transition-all disabled:opacity-50"
                      >
                        <Play className="w-4 h-4 fill-white" />
                        <span>VRAM & Donanım Uygunluğunu Yeniden Hesapla</span>
                      </button>
                    </div>

                    {/* Donanım Uyumluluk Önerisi */}
                    {scaleMemoryProfile?.hardware_recommendation && (
                      <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-3">
                        <div className="flex items-center justify-between">
                          <span className="text-xs font-semibold text-slate-300 font-mono flex items-center space-x-1.5">
                            <Cpu className="w-4 h-4 text-emerald-400" />
                            <span>Donanım & GPU Tavsiyesi</span>
                          </span>
                          <span className={`text-[10px] font-mono px-2 py-0.5 rounded font-bold ${
                            scaleMemoryProfile.hardware_recommendation.badge_color === 'emerald'
                              ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                              : scaleMemoryProfile.hardware_recommendation.badge_color === 'amber'
                              ? 'bg-amber-500/20 text-amber-300 border border-amber-500/30'
                              : 'bg-violet-500/20 text-violet-300 border border-violet-500/30'
                          }`}>
                            {scaleMemoryProfile.hardware_recommendation.feasibility}
                          </span>
                        </div>
                        <div className="p-3.5 rounded-xl bg-slate-950/80 border border-slate-800 space-y-1.5">
                          <div className="text-sm font-bold text-white">
                            {scaleMemoryProfile.hardware_recommendation.recommended_gpu}
                          </div>
                          <div className="text-xs text-slate-400 font-mono">
                            Minimum Gerekli VRAM: <span className="text-emerald-400 font-bold">{scaleMemoryProfile.hardware_recommendation.min_vram_gb} GB</span>
                          </div>
                        </div>
                      </div>
                    )}
                  </div>

                  {/* Sağ Kolon: VRAM Ayak İzi & Kırılım */}
                  <div className="lg:col-span-7 space-y-6">
                    {scaleMemoryProfile && (
                      <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-6">
                        <div className="flex items-center justify-between">
                          <div>
                            <h3 className="text-sm font-bold text-white font-mono">
                              VRAM Ayak İzi & Bellek Bütçesi Dağılımı
                            </h3>
                            <span className="text-xs text-slate-400">
                              {scaleMemoryProfile.model_name} • {scaleMemoryProfile.precision} • {scaleMemoryProfile.optimizer}
                            </span>
                          </div>
                          <div className="text-right font-mono">
                            <span className="text-[10px] text-slate-400 block">Toplam Bellek</span>
                            <span className="text-2xl font-bold text-emerald-400">
                              {scaleMemoryProfile.memory_breakdown_gb.total} GB
                            </span>
                          </div>
                        </div>

                        {/* VRAM Bütçe Çubuğu (Bar) */}
                        <div className="space-y-1.5">
                          <div className="h-6 w-full rounded-xl bg-slate-950 overflow-hidden flex border border-slate-800">
                            {scaleMemoryProfile.memory_breakdown_gb.weights > 0 && (
                              <div
                                style={{ width: `${Math.max(5, (scaleMemoryProfile.memory_breakdown_gb.weights / scaleMemoryProfile.memory_breakdown_gb.total) * 100)}%` }}
                                className="bg-indigo-600 hover:bg-indigo-500 transition-all flex items-center justify-center text-[10px] font-mono text-white font-bold"
                                title={`Ağırlıklar: ${scaleMemoryProfile.memory_breakdown_gb.weights} GB`}
                              >
                                W
                              </div>
                            )}
                            {scaleMemoryProfile.memory_breakdown_gb.gradients > 0 && (
                              <div
                                style={{ width: `${Math.max(5, (scaleMemoryProfile.memory_breakdown_gb.gradients / scaleMemoryProfile.memory_breakdown_gb.total) * 100)}%` }}
                                className="bg-purple-600 hover:bg-purple-500 transition-all flex items-center justify-center text-[10px] font-mono text-white font-bold"
                                title={`Gradyanlar: ${scaleMemoryProfile.memory_breakdown_gb.gradients} GB`}
                              >
                                G
                              </div>
                            )}
                            {scaleMemoryProfile.memory_breakdown_gb.optimizer > 0 && (
                              <div
                                style={{ width: `${Math.max(5, (scaleMemoryProfile.memory_breakdown_gb.optimizer / scaleMemoryProfile.memory_breakdown_gb.total) * 100)}%` }}
                                className="bg-amber-600 hover:bg-amber-500 transition-all flex items-center justify-center text-[10px] font-mono text-white font-bold"
                                title={`Optimizatör: ${scaleMemoryProfile.memory_breakdown_gb.optimizer} GB`}
                              >
                                Opt
                              </div>
                            )}
                            {scaleMemoryProfile.memory_breakdown_gb.activations > 0 && (
                              <div
                                style={{ width: `${Math.max(5, (scaleMemoryProfile.memory_breakdown_gb.activations / scaleMemoryProfile.memory_breakdown_gb.total) * 100)}%` }}
                                className="bg-cyan-600 hover:bg-cyan-500 transition-all flex items-center justify-center text-[10px] font-mono text-white font-bold"
                                title={`Aktivasyonlar: ${scaleMemoryProfile.memory_breakdown_gb.activations} GB`}
                              >
                                Act
                              </div>
                            )}
                            {scaleMemoryProfile.memory_breakdown_gb.cuda_overhead > 0 && (
                              <div
                                style={{ width: `${Math.max(2, (scaleMemoryProfile.memory_breakdown_gb.cuda_overhead / scaleMemoryProfile.memory_breakdown_gb.total) * 100)}%` }}
                                className="bg-slate-700 transition-all flex items-center justify-center text-[10px] font-mono text-slate-300"
                                title={`CUDA & PyTorch Context: ${scaleMemoryProfile.memory_breakdown_gb.cuda_overhead} GB`}
                              >
                                Cu
                              </div>
                            )}
                          </div>
                          <div className="flex flex-wrap items-center justify-between text-[11px] text-slate-400 font-mono pt-1">
                            <span className="flex items-center space-x-1.5"><span className="w-2.5 h-2.5 rounded bg-indigo-600" /><span>Ağırlıklar (W)</span></span>
                            <span className="flex items-center space-x-1.5"><span className="w-2.5 h-2.5 rounded bg-purple-600" /><span>Gradyanlar (G)</span></span>
                            <span className="flex items-center space-x-1.5"><span className="w-2.5 h-2.5 rounded bg-amber-600" /><span>Optimizatör (Opt)</span></span>
                            <span className="flex items-center space-x-1.5"><span className="w-2.5 h-2.5 rounded bg-cyan-600" /><span>Aktivasyonlar (Act)</span></span>
                            <span className="flex items-center space-x-1.5"><span className="w-2.5 h-2.5 rounded bg-slate-700" /><span>CUDA Overhead</span></span>
                          </div>
                        </div>

                        {/* Metrik Kartları */}
                        <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
                          <div className="p-3.5 rounded-xl bg-slate-900/60 border border-slate-800 font-mono">
                            <span className="text-[10px] text-indigo-400 block">Model Ağırlıkları</span>
                            <span className="text-base font-bold text-white">{scaleMemoryProfile.memory_breakdown_gb.weights} GB</span>
                            <span className="text-[10px] text-slate-500 block">P × Bytes</span>
                          </div>
                          <div className="p-3.5 rounded-xl bg-slate-900/60 border border-slate-800 font-mono">
                            <span className="text-[10px] text-purple-400 block">Gradyanlar (Grads)</span>
                            <span className="text-base font-bold text-white">{scaleMemoryProfile.memory_breakdown_gb.gradients} GB</span>
                            <span className="text-[10px] text-slate-500 block">Geri yayılım arabelleği</span>
                          </div>
                          <div className="p-3.5 rounded-xl bg-slate-900/60 border border-slate-800 font-mono">
                            <span className="text-[10px] text-amber-400 block">Optimizatör Durumu</span>
                            <span className="text-base font-bold text-white">{scaleMemoryProfile.memory_breakdown_gb.optimizer} GB</span>
                            <span className="text-[10px] text-slate-500 block">AdamW (12-16B / param)</span>
                          </div>
                          <div className="p-3.5 rounded-xl bg-slate-900/60 border border-slate-800 font-mono">
                            <span className="text-[10px] text-cyan-400 block">Aktivasyon Belleği</span>
                            <span className="text-base font-bold text-white">{scaleMemoryProfile.memory_breakdown_gb.activations} GB</span>
                            <span className="text-[10px] text-slate-500 block">{scaleGradCkpt ? 'Checkpointing Aktif' : 'Standart İleri Geçiş'}</span>
                          </div>
                          <div className="p-3.5 rounded-xl bg-slate-900/60 border border-slate-800 font-mono">
                            <span className="text-[10px] text-emerald-400 block">KV Cache (Çıkarım)</span>
                            <span className="text-base font-bold text-white">{scaleMemoryProfile.memory_breakdown_gb.kv_cache} GB</span>
                            <span className="text-[10px] text-slate-500 block">2 × B × L × H × D × S</span>
                          </div>
                          <div className="p-3.5 rounded-xl bg-slate-900/60 border border-slate-800 font-mono">
                            <span className="text-[10px] text-slate-400 block">CUDA & Driver</span>
                            <span className="text-base font-bold text-white">{scaleMemoryProfile.memory_breakdown_gb.cuda_overhead} GB</span>
                            <span className="text-[10px] text-slate-500 block">Context & PyTorch init</span>
                          </div>
                        </div>

                        {/* Mimari Parametre Dağılımı */}
                        {scalePresetsData?.breakdowns?.[scaleModelName] && (
                          <div className="p-4 rounded-xl bg-slate-950/60 border border-slate-800/80 space-y-3 font-mono text-xs">
                            <div className="text-emerald-400 font-bold flex items-center justify-between">
                              <span>Matematiksel Katman Kırılımı:</span>
                              <span>Eğitim FLOPs / Token: ~6P ({scalePresetsData.breakdowns[scaleModelName].flops.train_step_gflops} GFLOPs)</span>
                            </div>
                            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-slate-300">
                              <div className="p-2 rounded bg-slate-900/80">
                                <span className="text-slate-500 block text-[10px]">Embedding:</span>
                                <span>{(scalePresetsData.breakdowns[scaleModelName].embeddings.total / 1e6).toFixed(2)}M (%{scalePresetsData.breakdowns[scaleModelName].embeddings.pct})</span>
                              </div>
                              <div className="p-2 rounded bg-slate-900/80">
                                <span className="text-slate-500 block text-[10px]">Self-Attention:</span>
                                <span>{(scalePresetsData.breakdowns[scaleModelName].attention.total / 1e6).toFixed(2)}M (%{scalePresetsData.breakdowns[scaleModelName].attention.pct})</span>
                              </div>
                              <div className="p-2 rounded bg-slate-900/80">
                                <span className="text-slate-500 block text-[10px]">FFN / SwiGLU:</span>
                                <span>{(scalePresetsData.breakdowns[scaleModelName].ffn.total / 1e6).toFixed(2)}M (%{scalePresetsData.breakdowns[scaleModelName].ffn.pct})</span>
                              </div>
                              <div className="p-2 rounded bg-slate-900/80">
                                <span className="text-slate-500 block text-[10px]">LM Head:</span>
                                <span>{(scalePresetsData.breakdowns[scaleModelName].lm_head.total / 1e6).toFixed(2)}M (%{scalePresetsData.breakdowns[scaleModelName].lm_head.pct})</span>
                              </div>
                            </div>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                </div>
              </div>
            )}

            {/* ================================================================= */}
            {/* SUBTAB 2: DISTRIBUTED STRATEGIES & MULTI-GPU MESH                  */}
            {/* ================================================================= */}
            {scaleSubTab === 'parallel_mesh' && (
              <div className="space-y-6">
                {/* Cluster Visualizer Card */}
                <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    <div>
                      <h3 className="text-sm font-bold text-white font-mono flex items-center space-x-2">
                        <Network className="w-4 h-4 text-emerald-400" />
                        <span>Dağıtık GPU Küme Ağı (Simüle Edilen Donanım Düğümü)</span>
                      </h3>
                      <span className="text-xs text-slate-400">
                        {scaleWorldSize}x GPU • Model: {scaleModelName} • Global Batch: 32
                      </span>
                    </div>

                    <div className="flex items-center space-x-2">
                      <span className="text-xs text-slate-400 font-mono">GPU Küme Büyüklüğü:</span>
                      {[1, 2, 4, 8, 16].map((gCount) => (
                        <button
                          key={gCount}
                          onClick={() => {
                            setScaleWorldSize(gCount);
                            runSimulateParallel(scaleModelName, gCount, 32, scaleSeqLen, scalePrecision);
                          }}
                          className={`px-3 py-1 rounded-lg text-xs font-mono font-bold transition-all ${
                            scaleWorldSize === gCount
                              ? 'bg-emerald-600 text-white'
                              : 'bg-slate-900 text-slate-400 hover:bg-slate-800'
                          }`}
                        >
                          {gCount}x
                        </button>
                      ))}
                    </div>
                  </div>

                  {/* GPU Nodes Grid */}
                  <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-8 gap-3 pt-2">
                    {Array.from({ length: scaleWorldSize }).map((_, rankIdx) => (
                      <div
                        key={rankIdx}
                        className="p-3 rounded-xl bg-slate-950/80 border border-emerald-500/30 flex flex-col items-center justify-center space-y-1.5 font-mono"
                      >
                        <div className="flex items-center space-x-1.5">
                          <Cpu className="w-4 h-4 text-emerald-400" />
                          <span className="text-xs font-bold text-white">GPU-{rankIdx}</span>
                        </div>
                        <span className="text-[10px] text-emerald-300 bg-emerald-950/50 px-2 py-0.5 rounded border border-emerald-500/20">
                          Rank {rankIdx}
                        </span>
                        <div className="w-full bg-slate-900 rounded-full h-1.5 overflow-hidden">
                          <div className="bg-emerald-500 h-full animate-pulse" style={{ width: `${80 - rankIdx * 4}%` }} />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Strateji Karşılaştırma Matrisi */}
                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                  {parallelSimResult?.strategies?.map((strat: any, sIdx: number) => {
                    const isFsdp = strat.acronym.includes('FSDP') || strat.acronym.includes('ZeRO');
                    const isTp = strat.acronym.includes('TP');
                    const isPp = strat.acronym.includes('PP');
                    return (
                      <div
                        key={sIdx}
                        className={`glass-panel p-5 rounded-2xl border transition-all space-y-4 ${
                          isFsdp
                            ? 'border-emerald-500/40 bg-emerald-950/10'
                            : isTp
                            ? 'border-cyan-500/40 bg-cyan-950/10'
                            : isPp
                            ? 'border-purple-500/40 bg-purple-950/10'
                            : 'border-slate-800 bg-slate-900/40'
                        }`}
                      >
                        <div className="flex items-center justify-between">
                          <div>
                            <span className="text-xs font-mono font-bold text-white block">{strat.strategy}</span>
                            <span className="text-[10px] text-slate-400 font-mono">{strat.acronym}</span>
                          </div>
                          <span className="text-xs font-mono font-bold px-2 py-1 rounded bg-slate-900 border border-slate-700 text-emerald-400">
                            {strat.memory_per_gpu_gb} GB / GPU
                          </span>
                        </div>

                        {/* Metrikler */}
                        <div className="grid grid-cols-2 gap-2 text-xs font-mono">
                          <div className="p-2 rounded-lg bg-slate-950/80 border border-slate-800">
                            <span className="text-[10px] text-slate-400 block">Adım Başı Haberleşme:</span>
                            <span className="font-bold text-cyan-300">{strat.comm_volume_per_step_mb} MB</span>
                          </div>
                          <div className="p-2 rounded-lg bg-slate-950/80 border border-slate-800">
                            <span className="text-[10px] text-slate-400 block">Ölçekleme Verimi:</span>
                            <span className="font-bold text-emerald-400">%{strat.scaling_efficiency_pct}</span>
                          </div>
                        </div>

                        {strat.pipeline_bubble_pct > 0 && (
                          <div className="p-2 rounded-lg bg-purple-950/40 border border-purple-500/30 text-xs font-mono text-purple-300">
                            ⚠ Pipeline Balonu (Bubble): GPU'lar zamanın %{strat.pipeline_bubble_pct}'sinde boşta bekler.
                          </div>
                        )}

                        <div className="text-xs text-slate-300 leading-relaxed font-sans">
                          <span className="text-slate-400 block font-mono text-[11px] mb-1">Bölünen Bileşenler:</span>
                          {strat.sharded_components}
                        </div>

                        <div className="space-y-1.5 pt-1 text-xs">
                          <div className="text-[11px] font-mono text-emerald-400 font-semibold">Avantajlar:</div>
                          <ul className="space-y-1 text-slate-300 text-[11px] list-disc list-inside">
                            {strat.pros.map((p: string, pi: number) => (
                              <li key={pi}>{p}</li>
                            ))}
                          </ul>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            {/* ================================================================= */}
            {/* SUBTAB 3: RING ALL-REDUCE & HARDWARE INTERCONNECT BENCHMARK        */}
            {/* ================================================================= */}
            {scaleSubTab === 'comm_simulator' && (
              <div className="space-y-6">
                {/* Ayarlar ve Kontroller */}
                <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    <div>
                      <h3 className="text-sm font-bold text-white font-mono flex items-center space-x-2">
                        <Activity className="w-4 h-4 text-emerald-400" />
                        <span>Ring All-Reduce Matematiksel Modeli & Donanım Ara Bağlantı Testi</span>
                      </h3>
                      <span className="text-xs text-slate-400 font-mono">
                        Bölüm 44 & 102 • T_comm = 2(N-1)α + 2((N-1)/N)(S/β)
                      </span>
                    </div>

                    <button
                      id="btn-run-comm-bench"
                      onClick={() => runCommBenchmark()}
                      disabled={commBenchLoading}
                      className="px-4 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white font-medium text-xs flex items-center space-x-2 shadow-lg shadow-emerald-600/30 transition-all disabled:opacity-50"
                    >
                      <Play className="w-4 h-4 fill-white" />
                      <span>Haberleşmeyi Analiz Et</span>
                    </button>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-4 gap-3 text-xs">
                    <div className="space-y-1">
                      <span className="text-slate-400 font-medium">Veri Boyutu (MB):</span>
                      <input
                        type="number"
                        value={commDataSizeMb}
                        onChange={(e) => setCommDataSizeMb(Number(e.target.value))}
                        className="w-full px-3 py-2 rounded-lg bg-slate-900 border border-slate-800 text-white font-mono"
                      />
                    </div>
                    <div className="space-y-1">
                      <span className="text-slate-400 font-medium">GPU Sayısı (N):</span>
                      <select
                        value={commWorldSize}
                        onChange={(e) => setCommWorldSize(Number(e.target.value))}
                        className="w-full px-3 py-2 rounded-lg bg-slate-900 border border-slate-800 text-white font-mono"
                      >
                        <option value={2}>2 GPU</option>
                        <option value={4}>4 GPU (1 Düğüm)</option>
                        <option value={8}>8 GPU (A100/H100 Node)</option>
                        <option value={16}>16 GPU (2 Düğüm)</option>
                      </select>
                    </div>
                    <div className="space-y-1">
                      <span className="text-slate-400 font-medium">Haberleşme Primitifi:</span>
                      <select
                        value={commPrimitive}
                        onChange={(e) => setCommPrimitive(e.target.value)}
                        className="w-full px-3 py-2 rounded-lg bg-slate-900 border border-slate-800 text-white font-mono"
                      >
                        <option value="all_reduce">All-Reduce (Gradyan Senkronizasyonu)</option>
                        <option value="all_gather">All-Gather (FSDP Parametre Toplama)</option>
                        <option value="reduce_scatter">Reduce-Scatter (ZeRO-2 Gradyan İndirgeme)</option>
                        <option value="broadcast">Broadcast (Ağırlık Başlatma)</option>
                      </select>
                    </div>
                    <div className="space-y-1">
                      <span className="text-slate-400 font-medium">Ara Bağlantı (Interconnect):</span>
                      <select
                        value={commInterconnectKey}
                        onChange={(e) => setCommInterconnectKey(e.target.value)}
                        className="w-full px-3 py-2 rounded-lg bg-slate-900 border border-slate-800 text-white font-mono"
                      >
                        <option value="nvlink_4">NVIDIA NVLink 4 (900 GB/s - H100)</option>
                        <option value="nvlink_3">NVIDIA NVLink 3 (600 GB/s - A100)</option>
                        <option value="pcie_gen5">PCIe Gen5 x16 (63 GB/s)</option>
                        <option value="pcie_gen4">PCIe Gen4 x16 (31.5 GB/s)</option>
                        <option value="infiniband_ndr">InfiniBand NDR 800G (100 GB/s)</option>
                        <option value="roce_100g">100GbE RoCE v2 (12.5 GB/s)</option>
                        <option value="ethernet_10g">10 Gigabit Ethernet (1.25 GB/s)</option>
                      </select>
                    </div>
                  </div>
                </div>

                {/* Adım Adım Halka İzleyicisi (Ring Visualizer) */}
                {commBenchResult?.ring_trace && (
                  <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                    <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                      <div>
                        <h4 className="text-xs font-bold text-white font-mono flex items-center space-x-2">
                          <span>Ring All-Reduce Adım Adım Simülatörü</span>
                          <span className="text-emerald-400">
                            (Adım {commActiveRingStep} / {commBenchResult.ring_trace.total_steps})
                          </span>
                        </h4>
                        <span className="text-[11px] text-slate-400">
                          {commBenchResult.ring_trace.steps_trace[commActiveRingStep]?.phase} • {commBenchResult.ring_trace.steps_trace[commActiveRingStep]?.description}
                        </span>
                      </div>

                      <div className="flex items-center space-x-2">
                        <button
                          id="btn-step-ring-prev"
                          disabled={commActiveRingStep === 0}
                          onClick={() => setCommActiveRingStep((p: number) => Math.max(0, p - 1))}
                          className="px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-xs font-mono text-slate-300 hover:bg-slate-800 disabled:opacity-40"
                        >
                          ◀ Önceki Adım
                        </button>
                        <button
                          id="btn-step-ring-next"
                          disabled={commActiveRingStep >= commBenchResult.ring_trace.total_steps}
                          onClick={() => setCommActiveRingStep((p: number) => Math.min(commBenchResult.ring_trace.total_steps, p + 1))}
                          className="px-3 py-1.5 rounded-lg bg-emerald-600 text-xs font-mono text-white hover:bg-emerald-500 disabled:opacity-40"
                        >
                          Sonraki Adım ▶
                        </button>
                      </div>
                    </div>

                    {/* Ring Nodes & Chunk States */}
                    <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-3 pt-2">
                      {commBenchResult.ring_trace.steps_trace[commActiveRingStep]?.ranks_state?.map((rankChunks: string[], rIdx: number) => (
                        <div key={rIdx} className="p-4 rounded-xl bg-slate-950 border border-slate-800 space-y-2">
                          <div className="flex items-center justify-between">
                            <span className="text-xs font-mono font-bold text-emerald-400">Rank {rIdx}</span>
                            <span className="text-[10px] font-mono text-slate-500">→ Rank {(rIdx + 1) % commBenchResult.ring_trace.world_size}</span>
                          </div>
                          <div className="flex flex-wrap gap-1">
                            {rankChunks.map((chunkVal: string, cIdx: number) => (
                              <div
                                key={cIdx}
                                className={`px-2 py-1 rounded text-[10px] font-mono border ${
                                  chunkVal.includes('R_ALL')
                                    ? 'bg-emerald-500/20 border-emerald-500/40 text-emerald-300 font-bold'
                                    : chunkVal.includes('Σ')
                                    ? 'bg-amber-500/20 border-amber-500/40 text-amber-300'
                                    : 'bg-slate-900 border-slate-800 text-slate-400'
                                }`}
                              >
                                {chunkVal}
                              </div>
                            ))}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* Donanım Standartları Benchmark Tablosu */}
                {commBenchResult?.all_interconnects_benchmark && (
                  <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                    <h4 className="text-xs font-bold text-white font-mono flex items-center justify-between">
                      <span>Donanım Standartları Arası Haberleşme Süreleri Karşılaştırması</span>
                      <span className="text-slate-400">{commDataSizeMb} MB • {commWorldSize} GPU</span>
                    </h4>

                    <div className="overflow-x-auto">
                      <table className="w-full text-xs font-mono text-left">
                        <thead>
                          <tr className="border-b border-slate-800 text-slate-400">
                            <th className="py-2.5 px-3">Ara Bağlantı Standardı</th>
                            <th className="py-2.5 px-3">Kategori</th>
                            <th className="py-2.5 px-3">Teorik Bant Genişliği</th>
                            <th className="py-2.5 px-3">Etkin Hız</th>
                            <th className="py-2.5 px-3">Toplam Süre</th>
                            <th className="py-2.5 px-3">Gecikme Payı</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-800/60">
                          {commBenchResult.all_interconnects_benchmark.map((bench: any, bIdx: number) => (
                            <tr key={bIdx} className="hover:bg-slate-800/30 transition-all">
                              <td className="py-2.5 px-3 font-semibold text-white">{bench.interconnect}</td>
                              <td className="py-2.5 px-3">
                                <span className={`px-2 py-0.5 rounded text-[10px] ${
                                  bench.category === 'inter_gpu_nvlink'
                                    ? 'bg-emerald-500/20 text-emerald-300'
                                    : bench.category === 'pcie'
                                    ? 'bg-cyan-500/20 text-cyan-300'
                                    : 'bg-purple-500/20 text-purple-300'
                                }`}>
                                  {bench.category}
                                </span>
                              </td>
                              <td className="py-2.5 px-3 text-slate-300">{bench.peak_bandwidth_gbps} GB/s</td>
                              <td className="py-2.5 px-3 text-emerald-400 font-bold">{bench.effective_bandwidth_gbps} GB/s</td>
                              <td className="py-2.5 px-3 font-bold text-white">{bench.total_time_ms} ms</td>
                              <td className="py-2.5 px-3 text-slate-400">%{bench.latency_percentage}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* ================================================================= */}
            {/* SUBTAB 4: SYSTEMS ROOFLINE MODEL & PINNED MEMORY                   */}
            {/* ================================================================= */}
            {scaleSubTab === 'roofline_lab' && (
              <div className="space-y-6">
                {/* Donanım Seçici */}
                <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    <div>
                      <h3 className="text-sm font-bold text-white font-mono flex items-center space-x-2">
                        <Cpu className="w-4 h-4 text-emerald-400" />
                        <span>Roofline Modeli: Aritmetik Yoğunluk & Donanım Tavan Çizgisi</span>
                      </h3>
                      <span className="text-xs text-slate-400 font-mono">
                        Compute Bound vs Memory Bound Sınıflandırması • Eşik Değeri: I_ridge = Peak_TFLOPS / Bandwidth
                      </span>
                    </div>

                    <div className="flex items-center space-x-2">
                      <span className="text-xs text-slate-400 font-medium">Hedef GPU:</span>
                      <select
                        value={rooflineHardwareKey}
                        onChange={(e) => {
                          setRooflineHardwareKey(e.target.value);
                          runRooflineAnalysis(scaleBatchSize, scaleSeqLen, 1024, e.target.value);
                        }}
                        className="px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-white font-mono text-xs"
                      >
                        <option value="a100_80gb">NVIDIA A100 SXM4 (80GB HBM2e)</option>
                        <option value="h100_80gb">NVIDIA H100 SXM5 (80GB HBM3)</option>
                        <option value="rtx_4090">NVIDIA RTX 4090 (24GB GDDR6X)</option>
                        <option value="rtx_3060">NVIDIA RTX 3060 (12GB GDDR6)</option>
                        <option value="apple_m3_max">Apple M3 Max (Unified Memory)</option>
                      </select>
                    </div>
                  </div>
                </div>

                {/* Katman Bazlı Roofline Profili */}
                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                  {rooflineResult?.layers_profile?.map((layer: any, lIdx: number) => {
                    const isMem = layer.is_memory_bound;
                    return (
                      <div
                        key={lIdx}
                        className={`glass-panel p-5 rounded-2xl border transition-all space-y-3 ${
                          isMem
                            ? 'border-amber-500/40 bg-amber-950/10'
                            : 'border-emerald-500/40 bg-emerald-950/10'
                        }`}
                      >
                        <div className="flex items-center justify-between">
                          <span className="text-xs font-mono font-bold text-white">{layer.operation}</span>
                          <span className={`text-[10px] font-mono px-2 py-0.5 rounded font-bold ${
                            isMem
                              ? 'bg-amber-500/20 text-amber-300 border border-amber-500/30'
                              : 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                          }`}>
                            {isMem ? 'Memory Bound' : 'Compute Bound'}
                          </span>
                        </div>

                        <div className="grid grid-cols-2 gap-2 text-xs font-mono">
                          <div className="p-2 rounded bg-slate-950/80 border border-slate-800">
                            <span className="text-[10px] text-slate-400 block">Aritmetik Yoğunluk:</span>
                            <span className="font-bold text-cyan-300">{layer.arithmetic_intensity_flops_per_byte} FLOPs/B</span>
                          </div>
                          <div className="p-2 rounded bg-slate-950/80 border border-slate-800">
                            <span className="text-[10px] text-slate-400 block">Erişilebilir Hız:</span>
                            <span className="font-bold text-emerald-400">{layer.achievable_tflops} TFLOPS</span>
                          </div>
                        </div>

                        <div className="text-[11px] text-slate-400 font-mono">
                          Eşik Değeri (Ridge Point): <span className="text-white font-bold">{layer.hardware_ridge_point} FLOPs/B</span>
                        </div>

                        <div className="space-y-1 pt-1 text-xs">
                          <span className="text-[10px] font-mono text-slate-400 block">Öneri:</span>
                          <p className="text-[11px] text-slate-300 leading-relaxed font-sans">
                            {layer.recommendations[0]}
                          </p>
                        </div>
                      </div>
                    );
                  })}
                </div>

                {/* Pinned vs Paged Memory Karşılaştırması */}
                {rooflineResult?.pinned_memory_comparison && (
                  <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                    <h4 className="text-xs font-bold text-white font-mono flex items-center space-x-2">
                      <Cpu className="w-4 h-4 text-emerald-400" />
                      <span>Host-to-Device Bellek Aktarımı: Pinned (Page-Locked) vs Paged Memory</span>
                    </h4>

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                      {/* Pinned Memory */}
                      <div className="p-5 rounded-2xl bg-emerald-950/20 border border-emerald-500/30 space-y-3 font-mono text-xs">
                        <div className="flex items-center justify-between">
                          <span className="font-bold text-emerald-400">Sayfalanmayan (Pinned) Bellek</span>
                          <span className="text-[10px] px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 font-bold">
                            Hızlanma: {rooflineResult.pinned_memory_comparison.pinned.speedup_factor}x
                          </span>
                        </div>
                        <div className="grid grid-cols-2 gap-2">
                          <div className="p-2 rounded bg-slate-900/80">
                            <span className="text-[10px] text-slate-400 block">Aktarım Süresi:</span>
                            <span className="text-white font-bold">{rooflineResult.pinned_memory_comparison.pinned.total_latency_ms} ms</span>
                          </div>
                          <div className="p-2 rounded bg-slate-900/80">
                            <span className="text-[10px] text-slate-400 block">Staging Overhead:</span>
                            <span className="text-emerald-300 font-bold">0.0 ms (Sıfır Kopyalama)</span>
                          </div>
                        </div>
                        <p className="text-[11px] text-slate-300 leading-relaxed font-sans">
                          {rooflineResult.pinned_memory_comparison.pinned.explanation}
                        </p>
                      </div>

                      {/* Paged Memory */}
                      <div className="p-5 rounded-2xl bg-slate-950/60 border border-slate-800 space-y-3 font-mono text-xs">
                        <div className="flex items-center justify-between">
                          <span className="font-bold text-slate-400">Standart Sayfalanabilir (Paged) Bellek</span>
                          <span className="text-[10px] px-2 py-0.5 rounded bg-slate-800 text-slate-400 font-bold">
                            1.0x (Referans)
                          </span>
                        </div>
                        <div className="grid grid-cols-2 gap-2">
                          <div className="p-2 rounded bg-slate-900/80">
                            <span className="text-[10px] text-slate-400 block">Aktarım Süresi:</span>
                            <span className="text-rose-400 font-bold">{rooflineResult.pinned_memory_comparison.paged.total_latency_ms} ms</span>
                          </div>
                          <div className="p-2 rounded bg-slate-900/80">
                            <span className="text-[10px] text-slate-400 block">Staging Overhead:</span>
                            <span className="text-amber-400 font-bold">{rooflineResult.pinned_memory_comparison.paged.staging_copy_overhead_ms} ms</span>
                          </div>
                        </div>
                        <p className="text-[11px] text-slate-400 leading-relaxed font-sans">
                          {rooflineResult.pinned_memory_comparison.paged.explanation}
                        </p>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* ================================================================= */}
            {/* SUBTAB 5: CONTEXT PARALLELISM (RING ATTENTION & ULYSSES)          */}
            {/* ================================================================= */}
            {scaleSubTab === 'cp_lab' && (
              <div className="space-y-6">
                {/* Control Panel */}
                <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    <div>
                      <h3 className="text-base font-semibold text-white flex items-center space-x-2">
                        <Sparkles className="w-5 h-5 text-cyan-400" />
                        <span>Context Parallelism (CP) Simülatörü (32K - 1M Token)</span>
                      </h3>
                      <p className="text-xs text-slate-400 mt-1">
                        Ultra-uzun bağlam pencerelerinde (32K–1M) aktivasyon belleğini dizilim ekseninde GPU'lara paylaştırır.
                      </p>
                    </div>
                    <button
                      id="btn-run-cp"
                      onClick={() => runSimulateCP(scaleModelName, cpSize, cpSeqLen, cpAlgorithm)}
                      disabled={cpLoading}
                      className="px-5 py-2.5 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white font-medium text-xs flex items-center space-x-2 shadow-lg shadow-cyan-600/30 transition-all disabled:opacity-50"
                    >
                      {cpLoading ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
                      <span>CP Simüle Et</span>
                    </button>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-4 pt-2">
                    {/* Model Scale */}
                    <div className="space-y-1.5">
                      <label className="text-xs text-slate-400 font-mono">Model Ölçeği:</label>
                      <select
                        id="select-cp-model"
                        value={scaleModelName}
                        onChange={(e) => {
                          setScaleModelName(e.target.value);
                          runSimulateCP(e.target.value, cpSize, cpSeqLen, cpAlgorithm);
                        }}
                        className="w-full p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-xs text-white font-mono focus:outline-none focus:border-cyan-500/50"
                      >
                        {['100M', '300M', '1B'].map((m) => (
                          <option key={m} value={m}>{m} Model</option>
                        ))}
                      </select>
                    </div>

                    {/* CP Size */}
                    <div className="space-y-1.5">
                      <label className="text-xs text-slate-400 font-mono">Context Parallel Boyutu (CP):</label>
                      <select
                        id="select-cp-size"
                        value={cpSize}
                        onChange={(e) => {
                          const val = Number(e.target.value);
                          setCpSize(val);
                          runSimulateCP(scaleModelName, val, cpSeqLen, cpAlgorithm);
                        }}
                        className="w-full p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-xs text-white font-mono focus:outline-none focus:border-cyan-500/50"
                      >
                        {[1, 2, 4, 8, 16].map((cp) => (
                          <option key={cp} value={cp}>{cp}x GPU (CP={cp})</option>
                        ))}
                      </select>
                    </div>

                    {/* Sequence Length */}
                    <div className="space-y-1.5">
                      <label className="text-xs text-slate-400 font-mono">Toplam Dizilim (Sequence Length):</label>
                      <select
                        id="select-cp-seqlen"
                        value={cpSeqLen}
                        onChange={(e) => {
                          const val = Number(e.target.value);
                          setCpSeqLen(val);
                          runSimulateCP(scaleModelName, cpSize, val, cpAlgorithm);
                        }}
                        className="w-full p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-xs text-white font-mono focus:outline-none focus:border-cyan-500/50"
                      >
                        {[8192, 16384, 32768, 65536, 131072, 262144, 1048576].map((sl) => (
                          <option key={sl} value={sl}>
                            {sl >= 1048576 ? `${sl / 1048576}M (1024K)` : `${sl / 1024}K`} Token
                          </option>
                        ))}
                      </select>
                    </div>

                    {/* Algorithm */}
                    <div className="space-y-1.5">
                      <label className="text-xs text-slate-400 font-mono">CP Algoritması:</label>
                      <select
                        id="select-cp-alg"
                        value={cpAlgorithm}
                        onChange={(e) => {
                          setCpAlgorithm(e.target.value);
                          runSimulateCP(scaleModelName, cpSize, cpSeqLen, e.target.value);
                        }}
                        className="w-full p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-xs text-white font-mono focus:outline-none focus:border-cyan-500/50"
                      >
                        <option value="ring_attention">Ring Attention (P2P Ring KV Send/Recv)</option>
                        <option value="deepseek_ulysses">DeepSpeed Ulysses (Sequence ↔ Head All-to-All)</option>
                      </select>
                    </div>
                  </div>
                </div>

                {/* Results Display */}
                {cpResult && (
                  <div className="space-y-6">
                    {/* Key Metrics Cards */}
                    <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-3">
                      <div className="p-4 rounded-2xl bg-cyan-950/20 border border-cyan-500/30">
                        <span className="text-[10px] text-cyan-400 font-mono block">GPU Başına Token:</span>
                        <div className="text-xl font-bold text-cyan-300 mt-1 font-mono">
                          {cpResult.local_seq_len_per_gpu?.toLocaleString()}
                        </div>
                        <span className="text-[10px] text-slate-400">Toplam: {cpResult.global_seq_len?.toLocaleString()}</span>
                      </div>

                      <div className="p-4 rounded-2xl bg-emerald-950/20 border border-emerald-500/30">
                        <span className="text-[10px] text-emerald-400 font-mono block">Aktivasyon Bellek Tasarrufu:</span>
                        <div className="text-xl font-bold text-emerald-300 mt-1 font-mono">
                          %{cpResult.activation_memory_saved_pct}
                        </div>
                        <span className="text-[10px] text-slate-400">1/CP Faktörü ile Düşüş</span>
                      </div>

                      <div className="p-4 rounded-2xl bg-purple-950/20 border border-purple-500/30">
                        <span className="text-[10px] text-purple-400 font-mono block">GPU Başına Bellek:</span>
                        <div className="text-xl font-bold text-purple-300 mt-1 font-mono">
                          {cpResult.memory_per_gpu_gb} GB
                        </div>
                        <span className="text-[10px] text-slate-400">Tek GPU: {cpResult.baseline_vram_single_gpu_gb} GB</span>
                      </div>

                      <div className="p-4 rounded-2xl bg-amber-950/20 border border-amber-500/30">
                        <span className="text-[10px] text-amber-400 font-mono block">Haberleşme Hacmi / Adım:</span>
                        <div className="text-xl font-bold text-amber-300 mt-1 font-mono">
                          {cpResult.comm_volume_per_step_mb?.toLocaleString()} MB
                        </div>
                        <span className="text-[10px] text-slate-400">Katman Başına KV Transferi</span>
                      </div>

                      <div className="p-4 rounded-2xl bg-slate-900 border border-slate-800">
                        <span className="text-[10px] text-slate-400 font-mono block">Ölçekleme Verimliliği:</span>
                        <div className="text-xl font-bold text-slate-200 mt-1 font-mono">
                          %{cpResult.scaling_efficiency_pct}
                        </div>
                        <span className="text-[10px] text-emerald-400">NVLink Örtüştürmesiyle</span>
                      </div>
                    </div>

                    {/* Communication Primitive Banner */}
                    <div className="p-4 rounded-2xl bg-slate-900/80 border border-cyan-500/30 space-y-2">
                      <div className="flex items-center space-x-2 text-cyan-400 font-mono text-xs font-bold">
                        <Activity className="w-4 h-4" />
                        <span>Kolektif Haberleşme Primitifi:</span>
                      </div>
                      <p className="text-xs text-slate-300 font-mono">
                        {cpResult.communication_primitive}
                      </p>
                    </div>

                    {/* Pros and Cons */}
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-4 font-sans">
                      <div className="p-5 rounded-2xl bg-slate-950/60 border border-emerald-500/30 space-y-3">
                        <span className="font-bold text-xs text-emerald-400 uppercase tracking-wider block">
                          Avantajlar (Pedagojik Çıkarımlar)
                        </span>
                        <ul className="space-y-2 text-xs text-slate-300">
                          {cpResult.pros?.map((pro: string, i: number) => (
                            <li key={i} className="flex items-start space-x-2">
                              <span className="text-emerald-400 mt-0.5">✓</span>
                              <span>{pro}</span>
                            </li>
                          ))}
                        </ul>
                      </div>

                      <div className="p-5 rounded-2xl bg-slate-950/60 border border-rose-500/30 space-y-3">
                        <span className="font-bold text-xs text-rose-400 uppercase tracking-wider block">
                          Zorluklar ve Donanım Kısıtları
                        </span>
                        <ul className="space-y-2 text-xs text-slate-300">
                          {cpResult.cons?.map((con: string, i: number) => (
                            <li key={i} className="flex items-start space-x-2">
                              <span className="text-rose-400 mt-0.5">⚠</span>
                              <span>{con}</span>
                            </li>
                          ))}
                        </ul>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* ================================================================= */}
            {/* SUBTAB 6: EXPERT PARALLELISM (MIXTURE-OF-EXPERTS MOE EP)          */}
            {/* ================================================================= */}
            {scaleSubTab === 'moe_ep_lab' && (
              <div className="space-y-6">
                {/* Control Panel */}
                <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    <div>
                      <h3 className="text-base font-semibold text-white flex items-center space-x-2">
                        <Layers className="w-5 h-5 text-purple-400" />
                        <span>Expert Parallelism (MoE EP) Simülatörü</span>
                      </h3>
                      <p className="text-xs text-slate-400 mt-1">
                        Sparse Mixture-of-Experts mimarilerinde (Mixtral 8x7B, DeepSeek-V3) uzman FFN'leri GPU'lara paylaştırır ve All-to-All yönlendirmesini simüle eder.
                      </p>
                    </div>
                    <button
                      id="btn-run-moe"
                      onClick={() => runSimulateMoE(moeTotalExperts, moeTopK, moeEpSize, moeTokensPerBatch, moeCapacityFactor)}
                      disabled={moeLoading}
                      className="px-5 py-2.5 rounded-xl bg-purple-600 hover:bg-purple-500 text-white font-medium text-xs flex items-center space-x-2 shadow-lg shadow-purple-600/30 transition-all disabled:opacity-50"
                    >
                      {moeLoading ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
                      <span>MoE EP Simüle Et</span>
                    </button>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-5 gap-4 pt-2">
                    {/* Total Experts */}
                    <div className="space-y-1.5">
                      <label className="text-xs text-slate-400 font-mono">Toplam Uzman Sayısı (E):</label>
                      <select
                        id="select-moe-total-experts"
                        value={moeTotalExperts}
                        onChange={(e) => {
                          const val = Number(e.target.value);
                          setMoeTotalExperts(val);
                          runSimulateMoE(val, moeTopK, moeEpSize, moeTokensPerBatch, moeCapacityFactor);
                        }}
                        className="w-full p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-xs text-white font-mono focus:outline-none focus:border-purple-500/50"
                      >
                        {[4, 8, 16, 32, 64].map((eCount) => (
                          <option key={eCount} value={eCount}>{eCount} Uzman ({eCount} Experts)</option>
                        ))}
                      </select>
                    </div>

                    {/* Active Top-K */}
                    <div className="space-y-1.5">
                      <label className="text-xs text-slate-400 font-mono">Aktif Uzman (Top-K):</label>
                      <select
                        id="select-moe-topk"
                        value={moeTopK}
                        onChange={(e) => {
                          const val = Number(e.target.value);
                          setMoeTopK(val);
                          runSimulateMoE(moeTotalExperts, val, moeEpSize, moeTokensPerBatch, moeCapacityFactor);
                        }}
                        className="w-full p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-xs text-white font-mono focus:outline-none focus:border-purple-500/50"
                      >
                        {[1, 2, 4].map((k) => (
                          <option key={k} value={k}>Top-{k} Seçimi</option>
                        ))}
                      </select>
                    </div>

                    {/* EP Size */}
                    <div className="space-y-1.5">
                      <label className="text-xs text-slate-400 font-mono">Expert Parallel Boyutu (EP):</label>
                      <select
                        id="select-moe-epsize"
                        value={moeEpSize}
                        onChange={(e) => {
                          const val = Number(e.target.value);
                          setMoeEpSize(val);
                          runSimulateMoE(moeTotalExperts, moeTopK, val, moeTokensPerBatch, moeCapacityFactor);
                        }}
                        className="w-full p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-xs text-white font-mono focus:outline-none focus:border-purple-500/50"
                      >
                        {[1, 2, 4, 8, 16].map((ep) => (
                          <option key={ep} value={ep}>{ep}x GPU (EP={ep})</option>
                        ))}
                      </select>
                    </div>

                    {/* Tokens per Batch */}
                    <div className="space-y-1.5">
                      <label className="text-xs text-slate-400 font-mono">Adım Başına Token:</label>
                      <select
                        id="select-moe-tokens"
                        value={moeTokensPerBatch}
                        onChange={(e) => {
                          const val = Number(e.target.value);
                          setMoeTokensPerBatch(val);
                          runSimulateMoE(moeTotalExperts, moeTopK, moeEpSize, val, moeCapacityFactor);
                        }}
                        className="w-full p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-xs text-white font-mono focus:outline-none focus:border-purple-500/50"
                      >
                        {[1024, 2048, 4096, 8192].map((t) => (
                          <option key={t} value={t}>{t} Token / Step</option>
                        ))}
                      </select>
                    </div>

                    {/* Capacity Factor */}
                    <div className="space-y-1.5">
                      <label className="text-xs text-slate-400 font-mono">Kapasite Faktörü (Slack):</label>
                      <select
                        id="select-moe-capacity"
                        value={moeCapacityFactor}
                        onChange={(e) => {
                          const val = Number(e.target.value);
                          setMoeCapacityFactor(val);
                          runSimulateMoE(moeTotalExperts, moeTopK, moeEpSize, moeTokensPerBatch, val);
                        }}
                        className="w-full p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-xs text-white font-mono focus:outline-none focus:border-purple-500/50"
                      >
                        <option value={1.0}>1.0x (Sıkı - Token Dropping Riski)</option>
                        <option value={1.1}>1.1x (Dengeli)</option>
                        <option value={1.25}>1.25x (Standart Önerilen)</option>
                        <option value={1.5}>1.5x (Yüksek Güvenlik)</option>
                      </select>
                    </div>
                  </div>
                </div>

                {/* MoE Results Display */}
                {moeResult && (
                  <div className="space-y-6">
                    {/* Key Metrics Cards */}
                    <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-3">
                      <div className="p-4 rounded-2xl bg-purple-950/20 border border-purple-500/30">
                        <span className="text-[10px] text-purple-400 font-mono block">GPU Başına Uzman:</span>
                        <div className="text-xl font-bold text-purple-300 mt-1 font-mono">
                          {moeResult.experts_per_gpu} Uzman
                        </div>
                        <span className="text-[10px] text-slate-400">Toplam: {moeResult.total_experts} FFN</span>
                      </div>

                      <div className="p-4 rounded-2xl bg-cyan-950/20 border border-cyan-500/30">
                        <span className="text-[10px] text-cyan-400 font-mono block">Uzman Başına Tampon:</span>
                        <div className="text-xl font-bold text-cyan-300 mt-1 font-mono">
                          {moeResult.tokens_per_expert_buffer}
                        </div>
                        <span className="text-[10px] text-slate-400">Tokens / Expert</span>
                      </div>

                      <div className="p-4 rounded-2xl bg-emerald-950/20 border border-emerald-500/30">
                        <span className="text-[10px] text-emerald-400 font-mono block">Uzman VRAM / GPU:</span>
                        <div className="text-xl font-bold text-emerald-300 mt-1 font-mono">
                          {moeResult.expert_vram_per_gpu_gb} GB
                        </div>
                        <span className="text-[10px] text-slate-400">Tasarruf: %{moeResult.memory_saving_vs_all_experts_pct}</span>
                      </div>

                      <div className="p-4 rounded-2xl bg-amber-950/20 border border-amber-500/30">
                        <span className="text-[10px] text-amber-400 font-mono block">Haberleşme / MoE Katmanı:</span>
                        <div className="text-xl font-bold text-amber-300 mt-1 font-mono">
                          {moeResult.comm_volume_per_layer_mb} MB
                        </div>
                        <span className="text-[10px] text-slate-400">2x All-to-All</span>
                      </div>

                      <div className={`p-4 rounded-2xl border ${
                        moeResult.load_imbalance_risk?.includes('YÜKSEK')
                          ? 'bg-rose-950/20 border-rose-500/30 text-rose-300'
                          : moeResult.load_imbalance_risk?.includes('ORTA')
                          ? 'bg-amber-950/20 border-amber-500/30 text-amber-300'
                          : 'bg-emerald-950/20 border-emerald-500/30 text-emerald-300'
                      }`}>
                        <span className="text-[10px] text-slate-400 font-mono block">Yük Dengesizliği Riski:</span>
                        <div className="text-lg font-bold mt-1 font-mono">
                          {moeResult.load_imbalance_risk}
                        </div>
                        <span className="text-[10px] text-slate-400">CF={moeResult.capacity_factor}x</span>
                      </div>
                    </div>

                    {/* All-to-All Flow Diagram Banner */}
                    <div className="p-5 rounded-2xl bg-slate-900/80 border border-purple-500/30 space-y-3 font-mono">
                      <div className="flex items-center space-x-2 text-purple-400 text-xs font-bold">
                        <Activity className="w-4 h-4" />
                        <span>2 Aşamalı All-to-All Kolektif İletişim Döngüsü</span>
                      </div>
                      <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
                        <div className="p-3 rounded-xl bg-slate-950/60 border border-slate-800">
                          <span className="text-cyan-400 font-bold block mb-1">1. Aşama: Token Dispatch (All-to-All)</span>
                          <p className="text-slate-300 text-[11px] leading-relaxed">
                            Her token router tarafından Top-{moeResult.top_k_active_experts} uzmanına atanır. Token tensörleri All-to-All ile uzmanların barındığı hedef GPU'lara dağıtılır.
                          </p>
                        </div>
                        <div className="p-3 rounded-xl bg-slate-950/60 border border-slate-800">
                          <span className="text-emerald-400 font-bold block mb-1">2. Aşama: Output Combine (All-to-All)</span>
                          <p className="text-slate-300 text-[11px] leading-relaxed">
                            FFN işlemi tamamlanan uzman çıktıları, ağırlıklı toplam (gate probability) için başlangıç token sıralarına geri All-to-All ile toplanır.
                          </p>
                        </div>
                      </div>
                    </div>

                    {/* Pros and Cons */}
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-4 font-sans">
                      <div className="p-5 rounded-2xl bg-slate-950/60 border border-emerald-500/30 space-y-3">
                        <span className="font-bold text-xs text-emerald-400 uppercase tracking-wider block">
                          MoE EP Avantajları
                        </span>
                        <ul className="space-y-2 text-xs text-slate-300">
                          {moeResult.pros?.map((pro: string, i: number) => (
                            <li key={i} className="flex items-start space-x-2">
                              <span className="text-emerald-400 mt-0.5">✓</span>
                              <span>{pro}</span>
                            </li>
                          ))}
                        </ul>
                      </div>

                      <div className="p-5 rounded-2xl bg-slate-950/60 border border-rose-500/30 space-y-3">
                        <span className="font-bold text-xs text-rose-400 uppercase tracking-wider block">
                          Haberleşme & Yük Dağılımı Zorlukları
                        </span>
                        <ul className="space-y-2 text-xs text-slate-300">
                          {moeResult.cons?.map((con: string, i: number) => (
                            <li key={i} className="flex items-start space-x-2">
                              <span className="text-rose-400 mt-0.5">⚠</span>
                              <span>{con}</span>
                            </li>
                          ))}
                        </ul>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* ================================================================= */}
            {/* SUBTAB 7: MULTI-NODE 4D PARALLEL MESH ORCHESTRATOR                */}
            {/* ================================================================= */}
            {scaleSubTab === 'mesh_4d_lab' && (
              <div className="space-y-6">
                {/* Control Panel */}
                <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    <div>
                      <h3 className="text-base font-semibold text-white flex items-center space-x-2">
                        <Cpu className="w-5 h-5 text-amber-400" />
                        <span>Çok Düğümlü 4D Paralel Mesh Orkestratörü</span>
                      </h3>
                      <p className="text-xs text-slate-400 mt-1">
                        DP × TP × PP × CP = World Size hiyerarşik küme ayrışımı ve NVLink vs InfiniBand ara bağlantı optimizasyonu.
                      </p>
                    </div>
                    <button
                      id="btn-run-mesh"
                      onClick={() => runDecomposeMesh(meshNodes, meshGpusPerNode, meshTpSize, meshPpSize, meshCpSize)}
                      disabled={meshLoading}
                      className="px-5 py-2.5 rounded-xl bg-amber-600 hover:bg-amber-500 text-white font-medium text-xs flex items-center space-x-2 shadow-lg shadow-amber-600/30 transition-all disabled:opacity-50"
                    >
                      {meshLoading ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
                      <span>4D Mesh Ayrıştır</span>
                    </button>
                  </div>

                  <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-4 pt-2">
                    {/* Nodes */}
                    <div className="space-y-1.5">
                      <label className="text-xs text-slate-400 font-mono">Düğüm Sayısı (Nodes):</label>
                      <select
                        id="select-mesh-nodes"
                        value={meshNodes}
                        onChange={(e) => {
                          const val = Number(e.target.value);
                          setMeshNodes(val);
                          runDecomposeMesh(val, meshGpusPerNode, meshTpSize, meshPpSize, meshCpSize);
                        }}
                        className="w-full p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-xs text-white font-mono focus:outline-none focus:border-amber-500/50"
                      >
                        {[1, 2, 4, 8, 16, 32].map((n) => (
                          <option key={n} value={n}>{n} Düğüm ({n} Nodes)</option>
                        ))}
                      </select>
                    </div>

                    {/* GPUs per Node */}
                    <div className="space-y-1.5">
                      <label className="text-xs text-slate-400 font-mono">Düğüm Başına GPU:</label>
                      <select
                        id="select-mesh-gpus-node"
                        value={meshGpusPerNode}
                        onChange={(e) => {
                          const val = Number(e.target.value);
                          setMeshGpusPerNode(val);
                          runDecomposeMesh(meshNodes, val, meshTpSize, meshPpSize, meshCpSize);
                        }}
                        className="w-full p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-xs text-white font-mono focus:outline-none focus:border-amber-500/50"
                      >
                        <option value={4}>4x GPU / Node</option>
                        <option value={8}>8x GPU / Node (HGX/DGX)</option>
                      </select>
                    </div>

                    {/* TP Size */}
                    <div className="space-y-1.5">
                      <label className="text-xs text-slate-400 font-mono">Tensor Parallel (TP):</label>
                      <select
                        id="select-mesh-tp"
                        value={meshTpSize}
                        onChange={(e) => {
                          const val = Number(e.target.value);
                          setMeshTpSize(val);
                          runDecomposeMesh(meshNodes, meshGpusPerNode, val, meshPpSize, meshCpSize);
                        }}
                        className="w-full p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-xs text-white font-mono focus:outline-none focus:border-amber-500/50"
                      >
                        {[1, 2, 4, 8].map((tp) => (
                          <option key={tp} value={tp}>TP={tp}</option>
                        ))}
                      </select>
                    </div>

                    {/* PP Size */}
                    <div className="space-y-1.5">
                      <label className="text-xs text-slate-400 font-mono">Pipeline Parallel (PP):</label>
                      <select
                        id="select-mesh-pp"
                        value={meshPpSize}
                        onChange={(e) => {
                          const val = Number(e.target.value);
                          setMeshPpSize(val);
                          runDecomposeMesh(meshNodes, meshGpusPerNode, meshTpSize, val, meshCpSize);
                        }}
                        className="w-full p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-xs text-white font-mono focus:outline-none focus:border-amber-500/50"
                      >
                        {[1, 2, 4, 8].map((pp) => (
                          <option key={pp} value={pp}>PP={pp}</option>
                        ))}
                      </select>
                    </div>

                    {/* CP Size */}
                    <div className="space-y-1.5">
                      <label className="text-xs text-slate-400 font-mono">Context Parallel (CP):</label>
                      <select
                        id="select-mesh-cp"
                        value={meshCpSize}
                        onChange={(e) => {
                          const val = Number(e.target.value);
                          setMeshCpSize(val);
                          runDecomposeMesh(meshNodes, meshGpusPerNode, meshTpSize, meshPpSize, val);
                        }}
                        className="w-full p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-xs text-white font-mono focus:outline-none focus:border-amber-500/50"
                      >
                        {[1, 2, 4].map((cp) => (
                          <option key={cp} value={cp}>CP={cp}</option>
                        ))}
                      </select>
                    </div>
                  </div>
                </div>

                {/* Mesh Results Display */}
                {meshResult && (
                  <div className="space-y-6">
                    {/* Mesh Dimensions Banner */}
                    <div className="p-5 rounded-2xl bg-slate-950/80 border border-slate-800 space-y-4 font-mono">
                      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-slate-800">
                        <div className="flex items-center space-x-2">
                          <span className="text-xs text-slate-400">4D Paralel Mesh Ayrışımı:</span>
                          <span className="text-sm font-bold text-amber-300">
                            DP({meshResult.parallel_4d_mesh.dp_size}) × TP({meshResult.parallel_4d_mesh.tp_size}) × PP({meshResult.parallel_4d_mesh.pp_size}) × CP({meshResult.parallel_4d_mesh.cp_size})
                          </span>
                        </div>
                        <div className="flex items-center space-x-2 text-xs">
                          <span className="text-slate-400">Toplam GPU:</span>
                          <span className="font-bold text-white">{meshResult.cluster_specs.total_gpus_world_size}x GPU</span>
                          {meshResult.parallel_4d_mesh.is_valid_mesh ? (
                            <span className="px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 font-bold">✓ Tam Uyumlu</span>
                          ) : (
                            <span className="px-2 py-0.5 rounded bg-rose-500/20 text-rose-300 font-bold">⚠ Uyumsuz Boyut</span>
                          )}
                        </div>
                      </div>

                      {/* NVLink Status & Topology Notes */}
                      <div className="space-y-2">
                        <div className="flex items-center space-x-2">
                          <span className="text-xs text-slate-400">Hiyerarşik Ağ Uyumu (NVLink):</span>
                          {meshResult.is_nvlink_friendly ? (
                            <span className="text-xs px-2.5 py-0.5 rounded-full bg-emerald-500/20 text-emerald-300 border border-emerald-500/30 font-bold">
                              ✓ NVLink Uyumlu (TP×CP ≤ Düğüm GPU Sayısı)
                            </span>
                          ) : (
                            <span className="text-xs px-2.5 py-0.5 rounded-full bg-rose-500/20 text-rose-300 border border-rose-500/30 font-bold">
                              ⚠ NVLink Aşımı! TP/CP Düğümler Arasına Taşıyor
                            </span>
                          )}
                        </div>
                        <div className="space-y-1 pt-1">
                          {meshResult.topology_notes?.map((note: string, idx: number) => (
                            <div key={idx} className="text-xs text-slate-300 flex items-start space-x-2">
                              <span className="text-amber-400">✦</span>
                              <span>{note}</span>
                            </div>
                          ))}
                        </div>
                      </div>
                    </div>

                    {/* Rank Mapping Table */}
                    <div className="p-5 rounded-2xl bg-slate-900/60 border border-slate-800 space-y-3 font-mono">
                      <div className="flex items-center justify-between">
                        <h4 className="text-xs font-bold text-slate-300 uppercase tracking-wider">
                          Sanal Sıra Haritası (Rank Mapping Table - İlk 16 GPU)
                        </h4>
                        <span className="text-[10px] text-slate-500">World Size = {meshResult.cluster_specs.total_gpus_world_size}</span>
                      </div>

                      <div className="overflow-x-auto">
                        <table className="w-full text-xs text-left border-collapse">
                          <thead>
                            <tr className="border-b border-slate-800 text-slate-400 text-[11px]">
                              <th className="py-2 px-3">Global Rank</th>
                              <th className="py-2 px-3">Node ID</th>
                              <th className="py-2 px-3">Local Rank</th>
                              <th className="py-2 px-3 text-cyan-400">DP Rank</th>
                              <th className="py-2 px-3 text-purple-400">TP Rank</th>
                              <th className="py-2 px-3 text-amber-400">PP Rank</th>
                              <th className="py-2 px-3 text-emerald-400">CP Rank</th>
                              <th className="py-2 px-3">Rol</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-800/60">
                            {meshResult.sample_rank_mappings?.map((rm: any) => (
                              <tr key={rm.global_rank} className={`hover:bg-slate-800/30 ${rm.is_master ? 'bg-amber-500/10' : ''}`}>
                                <td className="py-2 px-3 font-bold text-white">Rank {rm.global_rank}</td>
                                <td className="py-2 px-3 text-slate-300">Düğüm {rm.node_id}</td>
                                <td className="py-2 px-3 text-slate-400">cuda:{rm.local_rank}</td>
                                <td className="py-2 px-3 text-cyan-300 font-bold">{rm.dp_rank}</td>
                                <td className="py-2 px-3 text-purple-300 font-bold">{rm.tp_rank}</td>
                                <td className="py-2 px-3 text-amber-300 font-bold">{rm.pp_rank}</td>
                                <td className="py-2 px-3 text-emerald-300 font-bold">{rm.cp_rank}</td>
                                <td className="py-2 px-3">
                                  {rm.is_master ? (
                                    <span className="px-2 py-0.5 rounded bg-amber-500/20 text-amber-300 text-[10px] font-bold">
                                      MASTER (Rank 0)
                                    </span>
                                  ) : (
                                    <span className="text-[10px] text-slate-500">Worker</span>
                                  )}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>

                    {/* PyTorch NCCL Init Template */}
                    <div className="p-5 rounded-2xl bg-slate-950 border border-slate-800 space-y-2 font-mono">
                      <span className="text-xs text-slate-400 font-bold">PyTorch Çok Düğümlü Başlatma Şablonu:</span>
                      <pre className="p-4 rounded-xl bg-slate-900/90 text-xs text-emerald-300 overflow-x-auto leading-relaxed border border-slate-800">
                        {meshResult.pytorch_initialization_template}
                      </pre>
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* ================================================================= */}
            {/* SUBTAB 8: DISTRIBUTED STRATEGY DECISION ADVISOR (BÖLÜM 104)       */}
            {/* ================================================================= */}
            {scaleSubTab === 'decision_tree_lab' && (
              <div className="space-y-6">
                {/* Control Panel */}
                <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    <div>
                      <h3 className="text-base font-semibold text-white flex items-center space-x-2">
                        <Compass className="w-5 h-5 text-emerald-400" />
                        <span>Dağıtık Strateji Karar Ağacı Danışmanı (Bölüm 104)</span>
                      </h3>
                      <p className="text-xs text-slate-400 mt-1">
                        Model parametresi, bağlam uzunluğu ve GPU bellek kısıtlarına göre en optimum paralel stratejiyi otomatik belirler.
                      </p>
                    </div>
                    <button
                      id="btn-run-advisor"
                      onClick={() => runAdviseDistributed(advisorModelParamsB, advisorSeqLen, advisorIsMoe, advisorGpuMemoryGb, advisorGpusAvailable)}
                      disabled={advisorLoading}
                      className="px-5 py-2.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white font-medium text-xs flex items-center space-x-2 shadow-lg shadow-emerald-600/30 transition-all disabled:opacity-50"
                    >
                      {advisorLoading ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
                      <span>Strateji Tavsiyesi Al</span>
                    </button>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-5 gap-4 pt-2">
                    {/* Model Params */}
                    <div className="space-y-1.5">
                      <label className="text-xs text-slate-400 font-mono">Model Parametresi (Milyar):</label>
                      <select
                        id="select-advisor-params"
                        value={advisorModelParamsB}
                        onChange={(e) => {
                          const val = Number(e.target.value);
                          setAdvisorModelParamsB(val);
                          runAdviseDistributed(val, advisorSeqLen, advisorIsMoe, advisorGpuMemoryGb, advisorGpusAvailable);
                        }}
                        className="w-full p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-xs text-white font-mono focus:outline-none focus:border-emerald-500/50"
                      >
                        {[0.5, 1.0, 3.0, 7.0, 14.0, 30.0, 70.0, 405.0].map((p) => (
                          <option key={p} value={p}>{p}B Parametre</option>
                        ))}
                      </select>
                    </div>

                    {/* Sequence Length */}
                    <div className="space-y-1.5">
                      <label className="text-xs text-slate-400 font-mono">Bağlam (Seq Len):</label>
                      <select
                        id="select-advisor-seqlen"
                        value={advisorSeqLen}
                        onChange={(e) => {
                          const val = Number(e.target.value);
                          setAdvisorSeqLen(val);
                          runAdviseDistributed(advisorModelParamsB, val, advisorIsMoe, advisorGpuMemoryGb, advisorGpusAvailable);
                        }}
                        className="w-full p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-xs text-white font-mono focus:outline-none focus:border-emerald-500/50"
                      >
                        {[2048, 4096, 8192, 16384, 32768, 65536, 131072].map((sl) => (
                          <option key={sl} value={sl}>{sl / 1024}K Token</option>
                        ))}
                      </select>
                    </div>

                    {/* MoE Toggle */}
                    <div className="space-y-1.5">
                      <label className="text-xs text-slate-400 font-mono">Mimari Türü:</label>
                      <select
                        id="select-advisor-moe"
                        value={advisorIsMoe ? 'moe' : 'dense'}
                        onChange={(e) => {
                          const isMoe = (e.target.value === 'moe');
                          setAdvisorIsMoe(isMoe);
                          runAdviseDistributed(advisorModelParamsB, advisorSeqLen, isMoe, advisorGpuMemoryGb, advisorGpusAvailable);
                        }}
                        className="w-full p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-xs text-white font-mono focus:outline-none focus:border-emerald-500/50"
                      >
                        <option value="dense">Dense Transformer</option>
                        <option value="moe">Sparse MoE (Mixture of Experts)</option>
                      </select>
                    </div>

                    {/* GPU Memory */}
                    <div className="space-y-1.5">
                      <label className="text-xs text-slate-400 font-mono">GPU Belleği (VRAM):</label>
                      <select
                        id="select-advisor-gpumem"
                        value={advisorGpuMemoryGb}
                        onChange={(e) => {
                          const val = Number(e.target.value);
                          setAdvisorGpuMemoryGb(val);
                          runAdviseDistributed(advisorModelParamsB, advisorSeqLen, advisorIsMoe, val, advisorGpusAvailable);
                        }}
                        className="w-full p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-xs text-white font-mono focus:outline-none focus:border-emerald-500/50"
                      >
                        <option value={16.0}>16 GB (RTX 4080 / T4)</option>
                        <option value={24.0}>24 GB (RTX 3090 / 4090)</option>
                        <option value={48.0}>48 GB (A40 / RTX 6000)</option>
                        <option value={80.0}>80 GB (A100 / H100)</option>
                        <option value={128.0}>128 GB (Apple M3 Max / H200)</option>
                      </select>
                    </div>

                    {/* GPUs Available */}
                    <div className="space-y-1.5">
                      <label className="text-xs text-slate-400 font-mono">Kullanılabilir GPU Sayısı:</label>
                      <select
                        id="select-advisor-gpus"
                        value={advisorGpusAvailable}
                        onChange={(e) => {
                          const val = Number(e.target.value);
                          setAdvisorGpusAvailable(val);
                          runAdviseDistributed(advisorModelParamsB, advisorSeqLen, advisorIsMoe, advisorGpuMemoryGb, val);
                        }}
                        className="w-full p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-xs text-white font-mono focus:outline-none focus:border-emerald-500/50"
                      >
                        {[1, 2, 4, 8, 16, 32, 64].map((g) => (
                          <option key={g} value={g}>{g}x GPU</option>
                        ))}
                      </select>
                    </div>
                  </div>
                </div>

                {/* Advisor Results Display */}
                {advisorResult && (
                  <div className="space-y-6">
                    {/* Recommendation Hero Banner */}
                    <div className="glass-panel p-6 rounded-3xl border border-emerald-500/30 bg-gradient-to-r from-emerald-950/40 via-slate-900 to-cyan-950/30 space-y-3">
                      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                        <div className="flex items-center space-x-2">
                          <span className="text-xs font-mono uppercase tracking-wider text-emerald-400 font-bold">
                            Tavsiye Edilen Dağıtık Strateji:
                          </span>
                        </div>
                        <span className="text-xs font-mono px-3 py-1 rounded-full bg-emerald-500/20 text-emerald-300 border border-emerald-500/30 font-bold">
                          {advisorResult.decision_path}
                        </span>
                      </div>
                      <div className="text-2xl font-bold text-white tracking-tight">
                        {advisorResult.recommended_strategy}
                      </div>
                      <p className="text-xs text-slate-300 leading-relaxed font-sans max-w-3xl">
                        {advisorResult.rationale}
                      </p>
                    </div>

                    {/* Step-by-Step Flowchart Checkpoints */}
                    <div className="p-5 rounded-2xl bg-slate-900/60 border border-slate-800 space-y-3 font-mono">
                      <h4 className="text-xs font-bold text-slate-300 uppercase tracking-wider">
                        Bölüm 104 Karar Ağacı Mantık Adımları:
                      </h4>
                      <div className="space-y-2">
                        {advisorResult.decision_flowchart?.map((step: string, idx: number) => (
                          <div key={idx} className="p-3 rounded-xl bg-slate-950/70 border border-slate-800/80 text-xs flex items-center justify-between">
                            <span className="text-slate-300">{step}</span>
                            <span className="text-emerald-400 font-bold">Adım {idx + 1}</span>
                          </div>
                        ))}
                      </div>
                    </div>

                    {/* Distributed Engineering Rules of Thumb Table */}
                    <div className="p-5 rounded-2xl bg-slate-950/60 border border-slate-800 space-y-3 font-sans text-xs">
                      <h4 className="font-bold text-slate-300 uppercase tracking-wider">
                        Dağıtık Eğitim Mühendisliği Kural Tablosu (Rules of Thumb)
                      </h4>
                      <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                        <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800 space-y-1">
                          <span className="font-bold text-emerald-400 block font-mono">DDP & FSDP:</span>
                          <p className="text-slate-400 text-[11px] leading-relaxed">
                            Model tek GPU'ya sığmıyorsa ilk tercih her zaman FSDP (ZeRO-3) olmalıdır. Kurulumu basittir ve InfiniBand üzerinde iyi ölçeklenir.
                          </p>
                        </div>
                        <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800 space-y-1">
                          <span className="font-bold text-purple-400 block font-mono">Tensor Parallel (TP):</span>
                          <p className="text-slate-400 text-[11px] leading-relaxed">
                            TP katman içi All-Reduce gerektirdiğinden yalnızca aynı sunucu içi NVLink (600-900 GB/s) üzerinde çalıştırılmalıdır. Asla Ethernet/IB üzerine taşınmamalıdır.
                          </p>
                        </div>
                        <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800 space-y-1">
                          <span className="font-bold text-cyan-400 block font-mono">Context Parallel (CP):</span>
                          <p className="text-slate-400 text-[11px] leading-relaxed">
                            FlashAttention'a rağmen 32K+ token aktivasyonları GPU'yu patlatır. Ring Attention ile dizilim GPU'lara paylaştırılır.
                          </p>
                        </div>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
  );
}
