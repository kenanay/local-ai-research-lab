'use client';

import React from 'react';
import {
  Binary,
  Cpu,
  Database,
  Gauge,
  HardDrive,
  Layers,
  Play,
  Scale,
  Table
} from 'lucide-react';

export function SimulatorTab({ ctx }: { ctx: any }) {
  const {
    attnCompLoading,
    attnCompResult,
    memoryTiers,
    pipeAsyncStream,
    pipeBatchSizeMB,
    pipeInterconnect,
    pipeNumWorkers,
    pipePinnedMem,
    pipelineSimLoading,
    pipelineSimResult,
    quantCompareResult,
    quantFormats,
    quantModelParamsB,
    ragSimChunkOverlap,
    ragSimChunkSize,
    ragSimIndexType,
    ragSimLoading,
    ragSimResult,
    ragSimTopK,
    runAttentionComplexitySim,
    runPipelineSim,
    runQuantizationCompare,
    runRagSimulate,
    runTrainingScaleSim,
    runVramEstimateSim,
    scaleCustomMfu,
    scaleDTokensB,
    scaleGpuCount,
    scaleGpuType,
    scaleNParamsB,
    setPipeAsyncStream,
    setPipeBatchSizeMB,
    setPipeInterconnect,
    setPipeNumWorkers,
    setPipePinnedMem,
    setQuantModelParamsB,
    setRagSimChunkOverlap,
    setRagSimChunkSize,
    setRagSimIndexType,
    setRagSimTopK,
    setScaleCustomMfu,
    setScaleDTokensB,
    setScaleGpuCount,
    setScaleGpuType,
    setScaleNParamsB,
    setSimSubTab,
    setVramActivationCheckpointing,
    setVramIsTraining,
    setVramModelParamsB,
    setVramOptimizer,
    setVramPrecision,
    simSubTab,
    trainingScaleLoading,
    trainingScaleResult,
    vramActivationCheckpointing,
    vramIsTraining,
    vramModelParamsB,
    vramOptimizer,
    vramPrecision,
    vramSimLoading,
    vramSimResult,
  } = ctx;

  return (
          <div className="space-y-6">
            {/* Header Banner */}
            <div className="glass-panel p-6 rounded-2xl border border-slate-800 bg-gradient-to-r from-emerald-950/20 via-slate-900 to-indigo-950/20">
              <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
                <div className="space-y-1">
                  <div className="flex items-center space-x-3">
                    <div className="p-2 rounded-xl bg-emerald-500/10 border border-emerald-500/20 text-emerald-400">
                      <Cpu className="w-6 h-6" />
                    </div>
                    <div>
                      <h2 className="text-xl font-bold text-white tracking-tight flex items-center space-x-2">
                        <span>Systems & Simulation Lab</span>
                        <span className="text-xs px-2 py-0.5 rounded-full bg-emerald-500/20 text-emerald-300 font-mono border border-emerald-500/30">
                          Faz 17 • Bölüm 102 & 103
                        </span>
                      </h2>
                      <p className="text-xs text-slate-400">
                        Donanım Veri Yolu (CPU/GPU Memory Path), Megatron-LM VRAM Simülatörü, FlashAttention Karmaşıklığı, Kuantizasyon Spektrumu, Chinchilla Ölçekleme Yasaları ve RAG Ödünleşimleri.
                      </p>
                    </div>
                  </div>
                </div>

                <div className="flex items-center space-x-2 text-xs font-mono">
                  <span className="px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-slate-300 flex items-center space-x-1.5">
                    <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
                    <span>Hardware Simulator Engine: Aktif</span>
                  </span>
                </div>
              </div>

              {/* Subtab Navigation */}
              <div className="flex items-center space-x-2 border-t border-slate-800/80 pt-4 mt-4 overflow-x-auto pb-1">
                <button
                  id="tab-sim-mpath"
                  onClick={() => setSimSubTab('memory_path')}
                  className={`flex items-center space-x-2 px-3.5 py-2 rounded-xl text-xs font-medium transition-all shrink-0 ${
                    simSubTab === 'memory_path'
                      ? 'bg-emerald-600 text-white shadow-lg shadow-emerald-600/30'
                      : 'text-slate-400 hover:text-white hover:bg-slate-900'
                  }`}
                >
                  <Cpu className="w-3.5 h-3.5" />
                  <span>1. Memory Path & Dataflow</span>
                  <span className="text-[10px] px-1 py-0.2 rounded bg-black/30 font-mono">102</span>
                </button>

                <button
                  id="tab-sim-vram"
                  onClick={() => setSimSubTab('vram_deep')}
                  className={`flex items-center space-x-2 px-3.5 py-2 rounded-xl text-xs font-medium transition-all shrink-0 ${
                    simSubTab === 'vram_deep'
                      ? 'bg-emerald-600 text-white shadow-lg shadow-emerald-600/30'
                      : 'text-slate-400 hover:text-white hover:bg-slate-900'
                  }`}
                >
                  <HardDrive className="w-3.5 h-3.5" />
                  <span>2. GPU VRAM Simulator</span>
                  <span className="text-[10px] px-1 py-0.2 rounded bg-black/30 font-mono">103.1</span>
                </button>

                <button
                  id="tab-sim-attn"
                  onClick={() => setSimSubTab('attention_complexity')}
                  className={`flex items-center space-x-2 px-3.5 py-2 rounded-xl text-xs font-medium transition-all shrink-0 ${
                    simSubTab === 'attention_complexity'
                      ? 'bg-emerald-600 text-white shadow-lg shadow-emerald-600/30'
                      : 'text-slate-400 hover:text-white hover:bg-slate-900'
                  }`}
                >
                  <Layers className="w-3.5 h-3.5" />
                  <span>3. Attention Complexity</span>
                  <span className="text-[10px] px-1 py-0.2 rounded bg-black/30 font-mono">103.2</span>
                </button>

                <button
                  id="tab-sim-quant"
                  onClick={() => setSimSubTab('quantization')}
                  className={`flex items-center space-x-2 px-3.5 py-2 rounded-xl text-xs font-medium transition-all shrink-0 ${
                    simSubTab === 'quantization'
                      ? 'bg-emerald-600 text-white shadow-lg shadow-emerald-600/30'
                      : 'text-slate-400 hover:text-white hover:bg-slate-900'
                  }`}
                >
                  <Binary className="w-3.5 h-3.5" />
                  <span>4. Quantization Simulator</span>
                  <span className="text-[10px] px-1 py-0.2 rounded bg-black/30 font-mono">103.3</span>
                </button>

                <button
                  id="tab-sim-scale"
                  onClick={() => setSimSubTab('training_scale')}
                  className={`flex items-center space-x-2 px-3.5 py-2 rounded-xl text-xs font-medium transition-all shrink-0 ${
                    simSubTab === 'training_scale'
                      ? 'bg-emerald-600 text-white shadow-lg shadow-emerald-600/30'
                      : 'text-slate-400 hover:text-white hover:bg-slate-900'
                  }`}
                >
                  <Gauge className="w-3.5 h-3.5" />
                  <span>5. Training Scale & Chinchilla</span>
                  <span className="text-[10px] px-1 py-0.2 rounded bg-black/30 font-mono">103.5</span>
                </button>

                <button
                  id="tab-sim-rag"
                  onClick={() => setSimSubTab('rag_tradeoff')}
                  className={`flex items-center space-x-2 px-3.5 py-2 rounded-xl text-xs font-medium transition-all shrink-0 ${
                    simSubTab === 'rag_tradeoff'
                      ? 'bg-emerald-600 text-white shadow-lg shadow-emerald-600/30'
                      : 'text-slate-400 hover:text-white hover:bg-slate-900'
                  }`}
                >
                  <Database className="w-3.5 h-3.5" />
                  <span>6. RAG Retrieval Simulator</span>
                  <span className="text-[10px] px-1 py-0.2 rounded bg-black/30 font-mono">103.4</span>
                </button>
              </div>
            </div>

            {/* ========================================================= */}
            {/* SUBTAB 1: MEMORY PATH & HARDWARE DATAFLOW (BÖLÜM 102) */}
            {/* ========================================================= */}
            {simSubTab === 'memory_path' && (
              <div className="space-y-6">
                {/* Dataflow Pipeline Interactive Simulator */}
                <div className="glass-panel p-5 rounded-xl border border-slate-800 space-y-4">
                  <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
                    <div className="flex items-center space-x-2">
                      <Cpu className="w-4 h-4 text-emerald-400" />
                      <h3 className="text-sm font-semibold text-white">
                        CPU / GPU Uçtan Uca Veri Hattı Simülatörü (DataLoader → PCIe → VRAM)
                      </h3>
                    </div>

                    <div className="flex items-center space-x-2">
                      <button
                        id="btn-run-pipeline-sim"
                        onClick={() => runPipelineSim()}
                        disabled={pipelineSimLoading}
                        className="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium flex items-center space-x-1.5 shadow-md shadow-emerald-600/20 transition-all disabled:opacity-50"
                      >
                        <Play className="w-3.5 h-3.5 fill-white" />
                        <span>{pipelineSimLoading ? 'Hesaplanıyor...' : 'Hattı Simüle Et'}</span>
                      </button>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-4 gap-4 p-4 rounded-xl bg-slate-900/60 border border-slate-800 text-xs">
                    <div>
                      <label className="text-slate-400 block mb-1">Batch Boyutu: <span className="text-white font-mono font-bold">{pipeBatchSizeMB} MB</span></label>
                      <input
                        type="range"
                        min="16"
                        max="512"
                        step="16"
                        value={pipeBatchSizeMB}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          setPipeBatchSizeMB(v);
                          runPipelineSim(v);
                        }}
                        className="w-full accent-emerald-500 cursor-pointer"
                      />
                    </div>

                    <div>
                      <label className="text-slate-400 block mb-1">Veri Yolu (Interconnect)</label>
                      <select
                        value={pipeInterconnect}
                        onChange={(e) => {
                          setPipeInterconnect(e.target.value);
                          runPipelineSim(undefined, e.target.value);
                        }}
                        className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-200 focus:outline-none focus:border-emerald-500"
                      >
                        <option value="pcie_gen4_x16">PCIe Gen4 x16 (31.5 GB/s)</option>
                        <option value="pcie_gen5_x16">PCIe Gen5 x16 (63.0 GB/s)</option>
                        <option value="apple_unified_bus">Apple Silicon Unified (400 GB/s - Zero Copy)</option>
                        <option value="nvlink4">NVLink 4.0 (900 GB/s)</option>
                      </select>
                    </div>

                    <div>
                      <label className="text-slate-400 block mb-1">CPU DataLoader Workers: <span className="text-white font-mono font-bold">{pipeNumWorkers}</span></label>
                      <input
                        type="range"
                        min="1"
                        max="16"
                        step="1"
                        value={pipeNumWorkers}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          setPipeNumWorkers(v);
                          runPipelineSim(undefined, undefined, undefined, undefined, v);
                        }}
                        className="w-full accent-emerald-500 cursor-pointer"
                      />
                    </div>

                    <div className="flex flex-col justify-center space-y-2">
                      <label className="flex items-center space-x-2 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={pipePinnedMem}
                          onChange={(e) => {
                            setPipePinnedMem(e.target.checked);
                            runPipelineSim(undefined, undefined, e.target.checked);
                          }}
                          className="rounded bg-slate-800 border-slate-700 text-emerald-500 focus:ring-0"
                        />
                        <span className="text-slate-300">Pinned Memory (DMA Doğrudan Aktarım)</span>
                      </label>

                      <label className="flex items-center space-x-2 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={pipeAsyncStream}
                          onChange={(e) => {
                            setPipeAsyncStream(e.target.checked);
                            runPipelineSim(undefined, undefined, undefined, e.target.checked);
                          }}
                          className="rounded bg-slate-800 border-slate-700 text-emerald-500 focus:ring-0"
                        />
                        <span className="text-slate-300">Asenkron CUDA Akışı (Stream Overlap)</span>
                      </label>
                    </div>
                  </div>

                  {/* Pipeline Simulation Telemetry Cards */}
                  {pipelineSimResult && (
                    <div className="space-y-4">
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                        <div className="p-3 rounded-lg bg-slate-900/80 border border-slate-800">
                          <span className="text-[11px] text-slate-400 block">Adım Süresi (Step Time)</span>
                          <span className="text-base font-bold text-white font-mono">
                            {pipelineSimResult.total_step_time_ms} ms
                          </span>
                        </div>
                        <div className="p-3 rounded-lg bg-slate-900/80 border border-slate-800">
                          <span className="text-[11px] text-slate-400 block">Eğitim Verimi</span>
                          <span className="text-base font-bold text-emerald-400 font-mono">
                            {pipelineSimResult.throughput_batches_per_sec} batch/s
                          </span>
                        </div>
                        <div className="p-3 rounded-lg bg-slate-900/80 border border-slate-800">
                          <span className="text-[11px] text-slate-400 block">Hesaplama Örtüşmesi (Overlap)</span>
                          <span className="text-base font-bold text-cyan-400 font-mono">
                            %{pipelineSimResult.overlap_efficiency_pct}
                          </span>
                        </div>
                        <div className="p-3 rounded-lg bg-slate-900/80 border border-slate-800">
                          <span className="text-[11px] text-slate-400 block">Baskın Darboğaz</span>
                          <span className="text-xs font-bold text-amber-300 truncate block">
                            {pipelineSimResult.dominant_bottleneck}
                          </span>
                        </div>
                      </div>

                      {/* Visual Pipeline Latency Breakdown */}
                      <div className="p-4 rounded-xl bg-black/40 border border-slate-800 space-y-2">
                        <span className="text-xs text-slate-400 block">Aşama Bazlı Süre Dağılımı:</span>
                        <div className="grid grid-cols-3 gap-2 text-center text-xs font-mono">
                          <div className="p-2 rounded bg-indigo-950/40 border border-indigo-800/40 text-indigo-300">
                            <span>CPU DataLoader</span>
                            <span className="block font-bold text-sm">{pipelineSimResult.cpu_time_ms} ms</span>
                          </div>
                          <div className="p-2 rounded bg-amber-950/40 border border-amber-800/40 text-amber-300">
                            <span>PCIe/Bus Transfer</span>
                            <span className="block font-bold text-sm">{pipelineSimResult.bus_transfer_ms} ms</span>
                          </div>
                          <div className="p-2 rounded bg-emerald-950/40 border border-emerald-800/40 text-emerald-300">
                            <span>GPU Compute</span>
                            <span className="block font-bold text-sm">{pipelineSimResult.gpu_compute_ms} ms</span>
                          </div>
                        </div>

                        {pipelineSimResult.recommendations?.length > 0 && (
                          <div className="p-3 rounded-lg bg-emerald-950/20 border border-emerald-800/30 text-xs text-emerald-300 space-y-1 mt-2">
                            <span className="font-semibold block">Sistem Optimizasyon Tavsiyesi:</span>
                            {pipelineSimResult.recommendations.map((rec: string, i: number) => (
                              <p key={i} className="text-slate-300 flex items-start space-x-1.5">
                                <span className="text-emerald-400">•</span>
                                <span>{rec}</span>
                              </p>
                            ))}
                          </div>
                        )}
                      </div>
                    </div>
                  )}
                </div>

                {/* Tiered Physical Memory Hierarchy Catalog */}
                <div className="glass-panel p-5 rounded-xl border border-slate-800 space-y-4">
                  <div className="flex items-center space-x-2">
                    <Layers className="w-4 h-4 text-emerald-400" />
                    <h3 className="text-sm font-semibold text-white">
                      Fiziksel Bellek Katmanları Hiyerarşisi (Disk'ten Tensor Çekirdeklerine)
                    </h3>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
                    {memoryTiers.map((tier: any) => (
                      <div key={tier.tier_key} className="p-3.5 rounded-xl bg-slate-900/70 border border-slate-800 space-y-2">
                        <div className="flex items-center justify-between">
                          <span className="text-xs font-bold text-white">{tier.name}</span>
                          <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 uppercase">
                            {tier.category}
                          </span>
                        </div>
                        <div className="flex justify-between text-xs font-mono text-slate-300 border-t border-slate-800/60 pt-2">
                          <span className="text-slate-400">Bant Genişliği:</span>
                          <span className="text-emerald-300 font-bold">{tier.bandwidth_gbps >= 1000 ? `${(tier.bandwidth_gbps/1000).toFixed(1)} TB/s` : `${tier.bandwidth_gbps} GB/s`}</span>
                        </div>
                        <div className="flex justify-between text-xs font-mono text-slate-300">
                          <span className="text-slate-400">Gecikme:</span>
                          <span className="text-cyan-300">{tier.latency_ns >= 1000 ? `${tier.latency_us} µs` : `${tier.latency_ns} ns`}</span>
                        </div>
                        <p className="text-[11px] text-slate-400 leading-relaxed pt-1">
                          {tier.description}
                        </p>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}

            {/* ========================================================= */}
            {/* SUBTAB 2: GPU VRAM SIMULATOR (BÖLÜM 103.1) */}
            {/* ========================================================= */}
            {simSubTab === 'vram_deep' && (
              <div className="space-y-6">
                <div className="glass-panel p-5 rounded-xl border border-slate-800 space-y-4">
                  <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
                    <div className="flex items-center space-x-2">
                      <HardDrive className="w-4 h-4 text-emerald-400" />
                      <h3 className="text-sm font-semibold text-white">
                        GPU / VRAM Memory Simulator (Megatron-LM Aktivasyon & Optimizer Analizi)
                      </h3>
                      <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-amber-500/20 text-amber-300 border border-amber-500/30">
                        ESTIMATION
                      </span>
                    </div>

                    <div className="flex items-center space-x-2">
                      <button
                        id="btn-run-vram-est"
                        onClick={() => runVramEstimateSim()}
                        disabled={vramSimLoading}
                        className="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium flex items-center space-x-1.5 shadow-md shadow-emerald-600/20 transition-all disabled:opacity-50"
                      >
                        <Play className="w-3.5 h-3.5 fill-white" />
                        <span>{vramSimLoading ? 'Hesaplanıyor...' : 'VRAM Ayak İzini Hesapla'}</span>
                      </button>
                    </div>
                  </div>

                  {/* Input Controls */}
                  <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-4 p-4 rounded-xl bg-slate-900/60 border border-slate-800 text-xs">
                    <div>
                      <label className="text-slate-400 block mb-1">Model Boyutu: <span className="text-white font-mono font-bold">{vramModelParamsB}B</span></label>
                      <select
                        value={vramModelParamsB}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          setVramModelParamsB(v);
                          runVramEstimateSim(v);
                        }}
                        className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-200 focus:outline-none focus:border-emerald-500 font-mono"
                      >
                        <option value="0.125">125M (Mini-GPT / Small)</option>
                        <option value="1.1">1.1B (TinyLlama)</option>
                        <option value="7.0">7B (Llama-2/3 8B scale)</option>
                        <option value="13.0">13B (Mid-scale LLM)</option>
                        <option value="70.0">70B (Enterprise LLM)</option>
                      </select>
                    </div>

                    <div>
                      <label className="text-slate-400 block mb-1">Hassasiyet (Precision)</label>
                      <select
                        value={vramPrecision}
                        onChange={(e) => {
                          setVramPrecision(e.target.value);
                          runVramEstimateSim(undefined, e.target.value);
                        }}
                        className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-200 focus:outline-none focus:border-emerald-500 font-mono"
                      >
                        <option value="fp32">FP32 (4.0 B/param)</option>
                        <option value="bf16">BF16 / FP16 (2.0 B/param)</option>
                        <option value="int8">INT8 (1.0 B/param)</option>
                        <option value="int4">INT4 (0.5 B/param)</option>
                      </select>
                    </div>

                    <div>
                      <label className="text-slate-400 block mb-1">Çalışma Modu & Optimizer</label>
                      <select
                        value={vramIsTraining ? vramOptimizer : 'none'}
                        onChange={(e) => {
                          const val = e.target.value;
                          if (val === 'none') {
                            setVramIsTraining(false);
                            setVramOptimizer('none');
                            runVramEstimateSim(undefined, undefined, 'none', undefined, undefined, undefined, false, true);
                          } else {
                            setVramIsTraining(true);
                            setVramOptimizer(val);
                            runVramEstimateSim(undefined, undefined, val, undefined, undefined, undefined, true, false);
                          }
                        }}
                        className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-200 focus:outline-none focus:border-emerald-500 font-mono"
                      >
                        <option value="adamw_fp32">Eğitim: AdamW FP32 (8 B/param)</option>
                        <option value="adamw_8bit">Eğitim: AdamW 8-bit (2 B/param)</option>
                        <option value="sgd">Eğitim: SGD (0 B/param)</option>
                        <option value="none">Çıkarım (Inference): Optimizer Yok</option>
                      </select>
                    </div>

                    <div>
                      <label className="text-slate-400 block mb-1">Aktivasyon Yeniden Hesaplama</label>
                      <select
                        value={vramActivationCheckpointing}
                        onChange={(e) => {
                          setVramActivationCheckpointing(e.target.value);
                          runVramEstimateSim(undefined, undefined, undefined, undefined, undefined, e.target.value);
                        }}
                        className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-200 focus:outline-none focus:border-emerald-500"
                      >
                        <option value="none">Checkpointing Yok (Hepsini Sakla)</option>
                        <option value="selective">Selective (Dikkat Matrisini Checkpoint Et)</option>
                        <option value="full">Full Checkpointing (Tüm Katmanları Recompute Et)</option>
                      </select>
                    </div>
                  </div>

                  {/* VRAM Breakdown Results */}
                  {vramSimResult && (
                    <div className="space-y-4">
                      {/* Stacked Memory Progress Bar */}
                      <div className="p-4 rounded-xl bg-black/40 border border-slate-800 space-y-3">
                        <div className="flex justify-between items-center text-xs font-mono">
                          <span className="text-slate-300">Toplam Tahmini VRAM Ayak İzi:</span>
                          <span className="text-xl font-extrabold text-emerald-400">{vramSimResult.breakdown_gb.total} GB</span>
                        </div>

                        <div className="w-full h-4 rounded-full bg-slate-800 overflow-hidden flex">
                          <div style={{ width: `${vramSimResult.percentages.weights_pct}%` }} className="bg-indigo-500" title={`Ağırlıklar: ${vramSimResult.breakdown_gb.weights} GB`} />
                          <div style={{ width: `${vramSimResult.percentages.gradients_pct}%` }} className="bg-cyan-500" title={`Gradyanlar: ${vramSimResult.breakdown_gb.gradients} GB`} />
                          <div style={{ width: `${vramSimResult.percentages.optimizer_pct}%` }} className="bg-amber-500" title={`Optimizer: ${vramSimResult.breakdown_gb.optimizer_states} GB`} />
                          <div style={{ width: `${vramSimResult.percentages.activations_pct}%` }} className="bg-rose-500" title={`Aktivasyonlar: ${vramSimResult.breakdown_gb.activations} GB`} />
                          <div style={{ width: `${vramSimResult.percentages.kv_cache_pct}%` }} className="bg-purple-500" title={`KV Cache: ${vramSimResult.breakdown_gb.kv_cache} GB`} />
                          <div style={{ width: `${vramSimResult.percentages.cuda_overhead_pct}%` }} className="bg-slate-600" title={`CUDA: ${vramSimResult.breakdown_gb.cuda_overhead} GB`} />
                        </div>

                        <div className="grid grid-cols-2 sm:grid-cols-6 gap-2 text-[11px] font-mono">
                          <div className="p-2 rounded bg-indigo-950/30 border border-indigo-800/30 text-indigo-300">
                            <span className="block text-slate-400">Ağırlıklar:</span>
                            <span className="font-bold">{vramSimResult.breakdown_gb.weights} GB ({vramSimResult.percentages.weights_pct}%)</span>
                          </div>
                          <div className="p-2 rounded bg-cyan-950/30 border border-cyan-800/30 text-cyan-300">
                            <span className="block text-slate-400">Gradyanlar:</span>
                            <span className="font-bold">{vramSimResult.breakdown_gb.gradients} GB ({vramSimResult.percentages.gradients_pct}%)</span>
                          </div>
                          <div className="p-2 rounded bg-amber-950/30 border border-amber-800/30 text-amber-300">
                            <span className="block text-slate-400">Optimizer:</span>
                            <span className="font-bold">{vramSimResult.breakdown_gb.optimizer_states} GB ({vramSimResult.percentages.optimizer_pct}%)</span>
                          </div>
                          <div className="p-2 rounded bg-rose-950/30 border border-rose-800/30 text-rose-300">
                            <span className="block text-slate-400">Aktivasyonlar:</span>
                            <span className="font-bold">{vramSimResult.breakdown_gb.activations} GB ({vramSimResult.percentages.activations_pct}%)</span>
                          </div>
                          <div className="p-2 rounded bg-purple-950/30 border border-purple-800/30 text-purple-300">
                            <span className="block text-slate-400">KV Cache:</span>
                            <span className="font-bold">{vramSimResult.breakdown_gb.kv_cache} GB ({vramSimResult.percentages.kv_cache_pct}%)</span>
                          </div>
                          <div className="p-2 rounded bg-slate-900 border border-slate-700 text-slate-300">
                            <span className="block text-slate-400">CUDA Buffers:</span>
                            <span className="font-bold">{vramSimResult.breakdown_gb.cuda_overhead} GB</span>
                          </div>
                        </div>
                      </div>

                      {/* Hardware Compatibility Grid */}
                      <div className="space-y-2">
                        <span className="text-xs font-semibold text-white block">Donanım Uyumluluk ve OOM Analizi:</span>
                        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
                          {Object.entries(vramSimResult.hardware_fits).map(([key, hw]: [string, any]) => (
                            <div
                              key={key}
                              className={`p-3 rounded-xl border text-xs space-y-2 ${
                                hw.fits
                                  ? 'bg-emerald-950/20 border-emerald-500/40 text-emerald-300'
                                  : 'bg-rose-950/20 border-rose-500/40 text-rose-300'
                              }`}
                            >
                              <div className="flex items-center justify-between">
                                <span className="font-bold">{hw.name}</span>
                                <span className="text-base">{hw.fits ? '✅' : '❌'}</span>
                              </div>
                              <div className="flex justify-between font-mono text-[11px]">
                                <span>Kapasite:</span>
                                <span>{hw.capacity_gb} GB</span>
                              </div>
                              <div className="flex justify-between font-mono text-[11px]">
                                <span>Doluluk:</span>
                                <span className="font-bold">%{hw.utilization_pct}</span>
                              </div>
                              <span className="block text-[10px] font-mono opacity-80">
                                {hw.fits ? `+${hw.headroom_gb} GB boş alan` : `OOM! +${Math.abs(hw.headroom_gb)} GB aşım`}
                              </span>
                            </div>
                          ))}
                        </div>
                      </div>

                      {vramSimResult.recommendations?.length > 0 && (
                        <div className="p-3.5 rounded-xl bg-amber-950/20 border border-amber-800/30 text-xs text-amber-300 space-y-1">
                          <span className="font-semibold block">VRAM Tasarruf Tavsiyeleri:</span>
                          {vramSimResult.recommendations.map((rec: string, i: number) => (
                            <p key={i} className="text-slate-300 flex items-start space-x-1.5">
                              <span className="text-amber-400">•</span>
                              <span>{rec}</span>
                            </p>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* ========================================================= */}
            {/* SUBTAB 3: ATTENTION COMPLEXITY SIMULATOR (BÖLÜM 103.2) */}
            {/* ========================================================= */}
            {simSubTab === 'attention_complexity' && (
              <div className="space-y-6">
                <div className="glass-panel p-5 rounded-xl border border-slate-800 space-y-4">
                  <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
                    <div className="flex items-center space-x-2">
                      <Layers className="w-4 h-4 text-emerald-400" />
                      <h3 className="text-sm font-semibold text-white">
                        Attention Complexity Simulator: O(N²) vs FlashAttention vs Linear Attention
                      </h3>
                    </div>

                    <div className="flex items-center space-x-2">
                      <button
                        id="btn-run-attn-comp"
                        onClick={() => runAttentionComplexitySim()}
                        disabled={attnCompLoading}
                        className="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium flex items-center space-x-1.5 shadow-md shadow-emerald-600/20 transition-all disabled:opacity-50"
                      >
                        <Play className="w-3.5 h-3.5 fill-white" />
                        <span>{attnCompLoading ? 'Hesaplanıyor...' : 'Dizilim Ölçeğini Tara (128 → 131K)'}</span>
                      </button>
                    </div>
                  </div>

                  <p className="text-xs text-slate-400 leading-relaxed">
                    Standart Attention matrisi bağlam uzunluğuyla karesel olarak büyür: <code className="text-emerald-300 font-mono">Bellek ~ S²</code>. 
                    FlashAttention ara softmax matrisini GPU HBM belleğinde tutmayıp SRAM üzerinde bloklar halinde işleyerek bellek ihtiyacını <code className="text-cyan-300 font-mono">O(N)</code>'ye düşürür.
                  </p>

                  {attnCompResult && (
                    <div className="space-y-4">
                      <div className="overflow-x-auto">
                        <table className="w-full text-left text-xs font-mono border-collapse">
                          <thead>
                            <tr className="border-b border-slate-800 text-slate-400 bg-slate-900/50">
                              <th className="py-2.5 px-3">Context (N)</th>
                              <th className="py-2.5 px-3">Tek Matris (MB)</th>
                              <th className="py-2.5 px-3">Standart MHA VRAM</th>
                              <th className="py-2.5 px-3">FlashAttention VRAM</th>
                              <th className="py-2.5 px-3">Linear / SSM VRAM</th>
                              <th className="py-2.5 px-3">Tasarruf %</th>
                              <th className="py-2.5 px-3">24GB Durumu</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-800/60">
                            {attnCompResult.scaling_table.map((row: any) => (
                              <tr key={row.sequence_length} className="hover:bg-slate-900/30 transition-colors">
                                <td className="py-2.5 px-3 font-bold text-white">{row.sequence_length.toLocaleString()} tok</td>
                                <td className="py-2.5 px-3 text-slate-300">{row.single_matrix_mb} MB</td>
                                <td className="py-2.5 px-3 text-rose-300 font-bold">{row.standard_mha_vram_gb} GB</td>
                                <td className="py-2.5 px-3 text-emerald-300 font-bold">{row.flash_attention_vram_gb} GB</td>
                                <td className="py-2.5 px-3 text-cyan-300 font-bold">{row.linear_attention_vram_gb} GB</td>
                                <td className="py-2.5 px-3 text-emerald-400">%{row.vram_savings_flash_pct}</td>
                                <td className="py-2.5 px-3">
                                  {row.standard_oom_on_24gb ? (
                                    <span className="px-2 py-0.5 rounded bg-rose-500/20 text-rose-300 border border-rose-500/30 text-[10px]">
                                      OOM (24GB+)
                                    </span>
                                  ) : (
                                    <span className="px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-500/30 text-[10px]">
                                      Sığıyor
                                    </span>
                                  )}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>

                      <div className="p-3.5 rounded-xl bg-slate-900/80 border border-slate-800 text-xs text-slate-300">
                        <span className="text-emerald-400 font-semibold block mb-1">Pedagojik Çıkarım:</span>
                        <p>{attnCompResult.key_takeaway}</p>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* ========================================================= */}
            {/* SUBTAB 4: QUANTIZATION SIMULATOR (BÖLÜM 103.3) */}
            {/* ========================================================= */}
            {simSubTab === 'quantization' && (
              <div className="space-y-6">
                <div className="glass-panel p-5 rounded-xl border border-slate-800 space-y-4">
                  <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
                    <div className="flex items-center space-x-2">
                      <Binary className="w-4 h-4 text-emerald-400" />
                      <h3 className="text-sm font-semibold text-white">
                        Sayısal Format & Kuantizasyon Simülatörü (FP32 → NF4/INT4)
                      </h3>
                    </div>

                    <div className="flex items-center space-x-3">
                      <span className="text-xs text-slate-400">Model Büyüklüğü:</span>
                      <select
                        value={quantModelParamsB}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          setQuantModelParamsB(v);
                          runQuantizationCompare(v);
                        }}
                        className="bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1 text-xs text-slate-200 font-mono"
                      >
                        <option value="1.1">1.1B Model</option>
                        <option value="7.0">7.0B Model</option>
                        <option value="13.0">13.0B Model</option>
                        <option value="70.0">70.0B Model</option>
                      </select>
                    </div>
                  </div>

                  {quantCompareResult && (
                    <div className="space-y-4">
                      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
                        {quantCompareResult.comparison.map((item: any) => (
                          <div key={item.format_key} className="p-3.5 rounded-xl bg-slate-900/70 border border-slate-800 space-y-2">
                            <div className="flex items-center justify-between">
                              <span className="text-xs font-bold text-white font-mono">{item.name}</span>
                              <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-800 text-slate-300">
                                {item.bits}-bit
                              </span>
                            </div>

                            <div className="flex justify-between text-xs font-mono border-t border-slate-800/60 pt-2">
                              <span className="text-slate-400">Ağırlık VRAM:</span>
                              <span className="text-emerald-300 font-bold">{item.weight_vram_gb} GB</span>
                            </div>

                            <div className="flex justify-between text-xs font-mono">
                              <span className="text-slate-400">Sıkıştırma:</span>
                              <span className="text-cyan-300">{item.compression_ratio_vs_fp16} ({item.memory_saved_pct}%)</span>
                            </div>

                            <div className="flex justify-between text-xs font-mono">
                              <span className="text-slate-400">Decode Hızlanması:</span>
                              <span className="text-amber-300">{item.decode_bandwidth_speedup}</span>
                            </div>

                            <div className="flex justify-between text-xs font-mono">
                              <span className="text-slate-400">SQNR Kalite:</span>
                              <span className="text-slate-300">{item.sqnr_db} dB ({item.quality_tier})</span>
                            </div>
                          </div>
                        ))}
                      </div>

                      <div className="p-3.5 rounded-xl bg-slate-900/80 border border-slate-800 text-xs text-slate-300">
                        <span className="text-emerald-400 font-semibold block mb-1">Özet Değerlendirme:</span>
                        <p>{quantCompareResult.takeaway}</p>
                      </div>
                    </div>
                  )}
                </div>

                {/* Formats Catalog Details */}
                <div className="glass-panel p-5 rounded-xl border border-slate-800 space-y-4">
                  <div className="flex items-center space-x-2">
                    <Table className="w-4 h-4 text-emerald-400" />
                    <h3 className="text-sm font-semibold text-white">
                      Bit Seviyesinde Sayısal Mimari Kataloğu
                    </h3>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
                    {quantFormats.map((fmt: any) => (
                      <div key={fmt.key} className="p-3 rounded-lg bg-slate-900/50 border border-slate-800 space-y-1.5 font-mono">
                        <span className="font-bold text-emerald-300 block">{fmt.name}</span>
                        <div className="text-[11px] text-slate-400 space-y-0.5">
                          <div>Bit Dağılımı: {fmt.sign_bits} işaret + {fmt.exponent_bits} üs + {fmt.mantissa_bits} mantis</div>
                          <div>Dinamik Aralık: {fmt.dynamic_range}</div>
                          <div>Destek: {fmt.min_cuda_arch}</div>
                        </div>
                        <p className="text-[10px] text-slate-300 font-sans pt-1 border-t border-slate-800/60">
                          {fmt.target_usage}
                        </p>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}

            {/* ========================================================= */}
            {/* SUBTAB 5: TRAINING SCALE & CHINCHILLA (BÖLÜM 103.5) */}
            {/* ========================================================= */}
            {simSubTab === 'training_scale' && (
              <div className="space-y-6">
                <div className="glass-panel p-5 rounded-xl border border-slate-800 space-y-4">
                  <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
                    <div className="flex items-center space-x-2">
                      <Gauge className="w-4 h-4 text-emerald-400" />
                      <h3 className="text-sm font-semibold text-white">
                        Hesaplama Bütçesi & Chinchilla Ölçekleme Yasası Simülatörü (C = 6ND)
                      </h3>
                    </div>

                    <div className="flex items-center space-x-2">
                      <button
                        id="btn-run-scale-sim"
                        onClick={() => runTrainingScaleSim()}
                        disabled={trainingScaleLoading}
                        className="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium flex items-center space-x-1.5 shadow-md shadow-emerald-600/20 transition-all disabled:opacity-50"
                      >
                        <Play className="w-3.5 h-3.5 fill-white" />
                        <span>{trainingScaleLoading ? 'Hesaplanıyor...' : 'Eğitim Süresi & Maliyet Hesapla'}</span>
                      </button>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-5 gap-4 p-4 rounded-xl bg-slate-900/60 border border-slate-800 text-xs">
                    <div>
                      <label className="text-slate-400 block mb-1">Model Parametreleri (N): <span className="text-white font-mono font-bold">{scaleNParamsB}B</span></label>
                      <input
                        type="number"
                        min="0.5"
                        max="500"
                        step="0.5"
                        value={scaleNParamsB}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          setScaleNParamsB(v);
                          runTrainingScaleSim(v);
                        }}
                        className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-200 font-mono"
                      />
                    </div>

                    <div>
                      <label className="text-slate-400 block mb-1">Eğitim Tokenları (D): <span className="text-white font-mono font-bold">{scaleDTokensB}B</span></label>
                      <input
                        type="number"
                        min="10"
                        max="10000"
                        step="50"
                        value={scaleDTokensB}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          setScaleDTokensB(v);
                          runTrainingScaleSim(undefined, v);
                        }}
                        className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-200 font-mono"
                      />
                    </div>

                    <div>
                      <label className="text-slate-400 block mb-1">GPU Türü</label>
                      <select
                        value={scaleGpuType}
                        onChange={(e) => {
                          setScaleGpuType(e.target.value);
                          runTrainingScaleSim(undefined, undefined, e.target.value);
                        }}
                        className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-200 font-mono"
                      >
                        <option value="h100_80gb">NVIDIA H100 SXM5 (989 TFLOPS)</option>
                        <option value="a100_80gb">NVIDIA A100 SXM4 (312 TFLOPS)</option>
                        <option value="h200_141gb">NVIDIA H200 SXM5 (989 TFLOPS)</option>
                        <option value="rtx_4090">NVIDIA RTX 4090 (165 TFLOPS)</option>
                      </select>
                    </div>

                    <div>
                      <label className="text-slate-400 block mb-1">Küme GPU Sayısı: <span className="text-white font-mono font-bold">{scaleGpuCount}</span></label>
                      <select
                        value={scaleGpuCount}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          setScaleGpuCount(v);
                          runTrainingScaleSim(undefined, undefined, undefined, v);
                        }}
                        className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-200 font-mono"
                      >
                        <option value="8">8x GPU (Tek Node)</option>
                        <option value="32">32x GPU (4 Node)</option>
                        <option value="64">64x GPU (8 Node)</option>
                        <option value="512">512x GPU (64 Node Cluster)</option>
                      </select>
                    </div>

                    <div>
                      <label className="text-slate-400 block mb-1">Model FLOPs Util (MFU): <span className="text-white font-mono font-bold">%{scaleCustomMfu}</span></label>
                      <input
                        type="range"
                        min="25"
                        max="60"
                        step="1"
                        value={scaleCustomMfu}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          setScaleCustomMfu(v);
                          runTrainingScaleSim(undefined, undefined, undefined, undefined, v);
                        }}
                        className="w-full accent-emerald-500 cursor-pointer"
                      />
                    </div>
                  </div>

                  {trainingScaleResult && (
                    <div className="space-y-4">
                      {/* Scale Highlights */}
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                        <div className="p-3 rounded-lg bg-slate-900/80 border border-slate-800">
                          <span className="text-[11px] text-slate-400 block">Toplam Hesaplama (C = 6ND)</span>
                          <span className="text-base font-bold text-white font-mono">
                            {trainingScaleResult.total_petaflops_days} PFLOPs-Gün
                          </span>
                        </div>
                        <div className="p-3 rounded-lg bg-slate-900/80 border border-slate-800">
                          <span className="text-[11px] text-slate-400 block">Eğitim Süresi</span>
                          <span className="text-base font-bold text-emerald-400 font-mono">
                            {trainingScaleResult.duration.total_days} Gün ({trainingScaleResult.duration.total_hours} saat)
                          </span>
                        </div>
                        <div className="p-3 rounded-lg bg-slate-900/80 border border-slate-800">
                          <span className="text-[11px] text-slate-400 block">Tahmini Bulut Maliyeti</span>
                          <span className="text-base font-bold text-amber-300 font-mono">
                            ${trainingScaleResult.economics.estimated_cost_usd.toLocaleString()}
                          </span>
                        </div>
                        <div className="p-3 rounded-lg bg-slate-900/80 border border-slate-800">
                          <span className="text-[11px] text-slate-400 block">Enerji Tüketimi</span>
                          <span className="text-base font-bold text-cyan-400 font-mono">
                            {trainingScaleResult.economics.total_energy_mwh} MWh
                          </span>
                        </div>
                      </div>

                      {/* Chinchilla Optimality Banner */}
                      <div className="p-4 rounded-xl bg-black/40 border border-slate-800 space-y-2">
                        <div className="flex items-center justify-between">
                          <span className="text-xs font-semibold text-white">Chinchilla Ölçekleme Durumu:</span>
                          <span className="text-xs font-mono font-bold px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">
                            {trainingScaleResult.chinchilla_analysis.status}
                          </span>
                        </div>
                        <p className="text-xs text-slate-300 leading-relaxed">
                          {trainingScaleResult.chinchilla_analysis.comment}
                        </p>
                        <div className="flex justify-between text-[11px] font-mono text-slate-400 border-t border-slate-800/60 pt-2">
                          <span>Optimal Token (20N): {trainingScaleResult.chinchilla_analysis.chinchilla_optimal_tokens_b}B</span>
                          <span>Parametre Başına Token: {trainingScaleResult.chinchilla_analysis.actual_tokens_per_param} tok/param</span>
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* ========================================================= */}
            {/* SUBTAB 6: RAG RETRIEVAL SIMULATOR (BÖLÜM 103.4) */}
            {/* ========================================================= */}
            {simSubTab === 'rag_tradeoff' && (
              <div className="space-y-6">
                <div className="glass-panel p-5 rounded-xl border border-slate-800 space-y-4">
                  <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
                    <div className="flex items-center space-x-2">
                      <Database className="w-4 h-4 text-emerald-400" />
                      <h3 className="text-sm font-semibold text-white">
                        RAG Mimari Ödünleşim Simülatörü (Chunking, Top-K & Context Budget)
                      </h3>
                    </div>

                    <div className="flex items-center space-x-2">
                      <button
                        id="btn-run-rag-tradeoff"
                        onClick={() => runRagSimulate()}
                        disabled={ragSimLoading}
                        className="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium flex items-center space-x-1.5 shadow-md shadow-emerald-600/20 transition-all disabled:opacity-50"
                      >
                        <Play className="w-3.5 h-3.5 fill-white" />
                        <span>{ragSimLoading ? 'Hesaplanıyor...' : 'RAG Ödünleşimlerini Hesapla'}</span>
                      </button>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-4 p-4 rounded-xl bg-slate-900/60 border border-slate-800 text-xs">
                    <div>
                      <label className="text-slate-400 block mb-1">Chunk Boyutu: <span className="text-white font-mono font-bold">{ragSimChunkSize} tok</span></label>
                      <input
                        type="range"
                        min="128"
                        max="1024"
                        step="64"
                        value={ragSimChunkSize}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          setRagSimChunkSize(v);
                          runRagSimulate(undefined, v);
                        }}
                        className="w-full accent-emerald-500 cursor-pointer"
                      />
                    </div>

                    <div>
                      <label className="text-slate-400 block mb-1">Chunk Overlap: <span className="text-white font-mono font-bold">{ragSimChunkOverlap} tok</span></label>
                      <input
                        type="range"
                        min="0"
                        max="128"
                        step="16"
                        value={ragSimChunkOverlap}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          setRagSimChunkOverlap(v);
                          runRagSimulate(undefined, undefined, v);
                        }}
                        className="w-full accent-emerald-500 cursor-pointer"
                      />
                    </div>

                    <div>
                      <label className="text-slate-400 block mb-1">Top-K Geri Çağırma: <span className="text-white font-mono font-bold">{ragSimTopK} chunk</span></label>
                      <input
                        type="range"
                        min="1"
                        max="10"
                        step="1"
                        value={ragSimTopK}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          setRagSimTopK(v);
                          runRagSimulate(undefined, undefined, undefined, v);
                        }}
                        className="w-full accent-emerald-500 cursor-pointer"
                      />
                    </div>

                    <div>
                      <label className="text-slate-400 block mb-1">İndeks Türü</label>
                      <select
                        value={ragSimIndexType}
                        onChange={(e) => {
                          setRagSimIndexType(e.target.value);
                          runRagSimulate(undefined, undefined, undefined, undefined, undefined, e.target.value);
                        }}
                        className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-200 font-mono"
                      >
                        <option value="hnsw">HNSW (Hızlı Grafik İndeksi)</option>
                        <option value="flat">Flat Brute-Force (Kayıpsız Lineer Scan)</option>
                        <option value="ivf_pq">IVF-PQ (Sıkıştırılmış Vektörler)</option>
                      </select>
                    </div>
                  </div>

                  {ragSimResult && (
                    <div className="space-y-4">
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                        <div className="p-3 rounded-lg bg-slate-900/80 border border-slate-800">
                          <span className="text-[11px] text-slate-400 block">Üretilen Chunk Sayısı</span>
                          <span className="text-base font-bold text-white font-mono">
                            {ragSimResult.total_chunks_created.toLocaleString()}
                          </span>
                        </div>
                        <div className="p-3 rounded-lg bg-slate-900/80 border border-slate-800">
                          <span className="text-[11px] text-slate-400 block">Vektör İndeks RAM'i</span>
                          <span className="text-base font-bold text-emerald-400 font-mono">
                            {ragSimResult.index_ram_mb} MB
                          </span>
                        </div>
                        <div className="p-3 rounded-lg bg-slate-900/80 border border-slate-800">
                          <span className="text-[11px] text-slate-400 block">Arama Gecikmesi</span>
                          <span className="text-base font-bold text-cyan-400 font-mono">
                            {ragSimResult.estimated_search_latency_ms} ms
                          </span>
                        </div>
                        <div className="p-3 rounded-lg bg-slate-900/80 border border-slate-800">
                          <span className="text-[11px] text-slate-400 block">Context Penceresi Doluluğu</span>
                          <span className="text-base font-bold text-amber-300 font-mono">
                            %{ragSimResult.context_budget.context_usage_pct}
                          </span>
                        </div>
                      </div>

                      {/* Radar Metrics */}
                      <div className="grid grid-cols-3 gap-3 text-xs font-mono">
                        <div className="p-3 rounded-xl bg-slate-900/60 border border-slate-800 text-center">
                          <span className="text-slate-400 block text-[11px]">Anlamsal Ayrıntı (Granularity)</span>
                          <span className="text-base font-bold text-indigo-400">{ragSimResult.tradeoff_metrics.granularity_score}/100</span>
                        </div>
                        <div className="p-3 rounded-xl bg-slate-900/60 border border-slate-800 text-center">
                          <span className="text-slate-400 block text-[11px]">Bağlamsal Bütünlük (Coherence)</span>
                          <span className="text-base font-bold text-emerald-400">{ragSimResult.tradeoff_metrics.context_coherence_score}/100</span>
                        </div>
                        <div className="p-3 rounded-xl bg-slate-900/60 border border-slate-800 text-center">
                          <span className="text-slate-400 block text-[11px]">Sinyal-Gürültü Oranı (SNR)</span>
                          <span className="text-base font-bold text-cyan-400">%{ragSimResult.tradeoff_metrics.signal_to_noise_pct}</span>
                        </div>
                      </div>

                      {ragSimResult.recommendations?.length > 0 && (
                        <div className="p-3.5 rounded-xl bg-emerald-950/20 border border-emerald-800/30 text-xs text-emerald-300 space-y-1">
                          <span className="font-semibold block">RAG Optimizasyon Tavsiyeleri:</span>
                          {ragSimResult.recommendations.map((rec: string, i: number) => (
                            <p key={i} className="text-slate-300 flex items-start space-x-1.5">
                              <span className="text-emerald-400">•</span>
                              <span>{rec}</span>
                            </p>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
  );
}
