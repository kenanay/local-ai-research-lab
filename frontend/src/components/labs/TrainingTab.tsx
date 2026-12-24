'use client';

import React from 'react';
import {
  Activity,
  Binary,
  Box,
  Check,
  CheckCircle2,
  FileCode,
  Flame,
  HardDrive,
  Play,
  RefreshCw,
  Sliders,
  Table,
  TrendingDown,
  TrendingUp
} from 'lucide-react';

export function TrainingTab({ ctx }: { ctx: any }) {
  const {
    bpGrad,
    bpLoading,
    bpLr,
    bpResult,
    bpWeight,
    checkpointsList,
    loadCheckpoints,
    optCompareData,
    optLoading,
    optLr,
    optSteps,
    optSurface,
    resumeFromCheckpoint,
    resumeMessage,
    runBackpropCalculation,
    runOptimizerComparison,
    runSchedulerCurves,
    runTrainingSimulation,
    schedBaseLr,
    schedCurvesData,
    schedLoading,
    selectedTrainStep,
    setBpGrad,
    setBpLr,
    setBpWeight,
    setOptLr,
    setOptSteps,
    setOptSurface,
    setSelectedTrainStep,
    setTrainBatchSize,
    setTrainLr,
    setTrainOptimizer,
    setTrainRunName,
    setTrainScheduler,
    setTrainTotalSteps,
    setTrainingSubTab,
    trainBatchSize,
    trainClipGrad,
    trainLoading,
    trainLr,
    trainOptimizer,
    trainRunName,
    trainScheduler,
    trainSimulationData,
    trainTotalSteps,
    trainingSubTab,
  } = ctx;

  return (
          <div className="space-y-8 animate-in fade-in duration-300">
            {/* Header Banner */}
            <div className="glass-panel p-6 sm:p-8 rounded-3xl border border-orange-500/20 bg-gradient-to-r from-orange-950/20 via-surface to-surface relative overflow-hidden">
              <div className="absolute right-0 top-0 w-96 h-96 bg-orange-500/5 rounded-full blur-3xl pointer-events-none" />
              <div className="flex flex-col md:flex-row md:items-center justify-between gap-6 relative z-10">
                <div className="space-y-2 max-w-3xl">
                  <div className="inline-flex items-center space-x-2 px-3 py-1 rounded-full bg-orange-500/10 border border-orange-500/20 text-orange-400 text-xs font-medium">
                    <Flame className="w-3.5 h-3.5" />
                    <span>FAZ 8 • LLM EĞİTİM MOTORU & TELEMETRİ</span>
                  </div>
                  <h2 className="text-2xl sm:text-3xl font-extrabold text-white tracking-tight flex items-center space-x-3">
                    <span>Training Lab & Optimizer Engine</span>
                  </h2>
                  <p className="text-sm text-slate-400 leading-relaxed">
                    Bölüm 25-30: Otoreregresif dil modeli eğitim döngüsü, canlı donanım telemetrisi (Tokens/sec, GPU, VRAM),
                    adım adım backpropagation ve ağırlık güncellemesi formülü ($w_{'{t+1}'} = w_t - \eta g_t$),
                    optimizer karşılaştırma laboratuvarı (SGD vs AdamW) ve checkpoint yönetimi.
                  </p>
                </div>

                {/* Quick Run Pill */}
                <div className="flex items-center space-x-3 text-xs">
                  <div className="px-4 py-3 rounded-2xl bg-slate-900/90 border border-slate-800 space-y-1">
                    <span className="text-slate-500 block text-[10px] uppercase font-bold tracking-wider">Aktif Çalışma</span>
                    <div className="flex items-center space-x-2">
                      <span className="w-2 h-2 rounded-full bg-orange-400 animate-ping" />
                      <span className="font-mono text-white font-bold">{trainSimulationData?.run_name || trainRunName}</span>
                    </div>
                  </div>
                </div>
              </div>

              {/* Sub-tabs Navigation */}
              <div className="flex flex-wrap items-center gap-2 pt-6 mt-6 border-t border-slate-800/80">
                <button
                  id="tab-btn-train-dashboard"
                  onClick={() => setTrainingSubTab('dashboard')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-xs font-semibold transition-all ${
                    trainingSubTab === 'dashboard'
                      ? 'bg-orange-600 text-white shadow-lg shadow-orange-600/30'
                      : 'bg-slate-900/60 text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
                  }`}
                >
                  <Activity className="w-4 h-4" />
                  <span>Canlı Eğitim Paneli & Telemetri</span>
                </button>

                <button
                  id="tab-btn-train-backprop"
                  onClick={() => setTrainingSubTab('backprop')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-xs font-semibold transition-all ${
                    trainingSubTab === 'backprop'
                      ? 'bg-orange-600 text-white shadow-lg shadow-orange-600/30'
                      : 'bg-slate-900/60 text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
                  }`}
                >
                  <Binary className="w-4 h-4" />
                  <span>Backpropagation & Ağırlık Güncelleme (Bölüm 26)</span>
                </button>

                <button
                  id="tab-btn-train-opt"
                  onClick={() => setTrainingSubTab('optimizer_lab')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-xs font-semibold transition-all ${
                    trainingSubTab === 'optimizer_lab'
                      ? 'bg-orange-600 text-white shadow-lg shadow-orange-600/30'
                      : 'bg-slate-900/60 text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
                  }`}
                >
                  <Sliders className="w-4 h-4" />
                  <span>Optimizer Lab (SGD vs AdamW - Bölüm 27)</span>
                </button>

                <button
                  id="tab-btn-train-sched"
                  onClick={() => setTrainingSubTab('schedulers_checkpoints')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-xs font-semibold transition-all ${
                    trainingSubTab === 'schedulers_checkpoints'
                      ? 'bg-orange-600 text-white shadow-lg shadow-orange-600/30'
                      : 'bg-slate-900/60 text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
                  }`}
                >
                  <HardDrive className="w-4 h-4" />
                  <span>LR Schedulers & Checkpoints (Bölüm 28-30)</span>
                </button>
              </div>
            </div>

            {/* ========================================================================= */}
            {/* SUBTAB 1: CANLI EĞİTİM PANELİ & TELEMETRİ (BÖLÜM 25)                      */}
            {/* ========================================================================= */}
            {trainingSubTab === 'dashboard' && (
              <div className="space-y-6">
                {/* Hyperparameter Controls Bar */}
                <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-800/80 pb-4">
                    <h3 className="font-bold text-white text-sm flex items-center space-x-2">
                      <Sliders className="w-4 h-4 text-orange-400" />
                      <span>Eğitim Hiperparametreleri & Başlatıcı</span>
                    </h3>
                    <button
                      id="btn-start-training"
                      onClick={() => runTrainingSimulation()}
                      disabled={trainLoading}
                      className="flex items-center space-x-2 px-5 py-2.5 rounded-xl bg-orange-600 hover:bg-orange-500 text-white text-xs font-bold transition-all shadow-lg shadow-orange-600/30 disabled:opacity-50"
                    >
                      <Play className="w-4 h-4 fill-white" />
                      <span>{trainLoading ? 'Eğitiliyor...' : 'Eğitim Simülasyonunu Başlat'}</span>
                    </button>
                  </div>

                  <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4 text-xs font-mono">
                    <div>
                      <label className="text-slate-400 block mb-1">Run Adı</label>
                      <input
                        type="text"
                        value={trainRunName}
                        onChange={(e) => setTrainRunName(e.target.value)}
                        className="w-full bg-slate-900 border border-slate-800 rounded-lg px-2.5 py-1.5 text-white"
                      />
                    </div>
                    <div>
                      <label className="text-slate-400 block mb-1">Toplam Adım: {trainTotalSteps}</label>
                      <input
                        type="range"
                        min={10}
                        max={100}
                        step={10}
                        value={trainTotalSteps}
                        onChange={(e) => setTrainTotalSteps(parseInt(e.target.value))}
                        className="w-full accent-orange-500"
                      />
                    </div>
                    <div>
                      <label className="text-slate-400 block mb-1">Batch Size: {trainBatchSize}</label>
                      <select
                        value={trainBatchSize}
                        onChange={(e) => setTrainBatchSize(parseInt(e.target.value))}
                        className="w-full bg-slate-900 border border-slate-800 rounded-lg px-2.5 py-1.5 text-white"
                      >
                        <option value={4}>4</option>
                        <option value={8}>8</option>
                        <option value={16}>16</option>
                        <option value={32}>32</option>
                      </select>
                    </div>
                    <div>
                      <label className="text-slate-400 block mb-1">Learning Rate</label>
                      <input
                        type="number"
                        step={0.0001}
                        value={trainLr}
                        onChange={(e) => setTrainLr(parseFloat(e.target.value))}
                        className="w-full bg-slate-900 border border-slate-800 rounded-lg px-2.5 py-1.5 text-white"
                      />
                    </div>
                    <div>
                      <label className="text-slate-400 block mb-1">Optimizer</label>
                      <select
                        value={trainOptimizer}
                        onChange={(e) => setTrainOptimizer(e.target.value)}
                        className="w-full bg-slate-900 border border-slate-800 rounded-lg px-2.5 py-1.5 text-white"
                      >
                        <option value="adamw">AdamW (Decoupled)</option>
                        <option value="adam">Adam (L2)</option>
                        <option value="momentum">SGD + Momentum</option>
                        <option value="sgd">Pure SGD</option>
                      </select>
                    </div>
                    <div>
                      <label className="text-slate-400 block mb-1">LR Scheduler</label>
                      <select
                        value={trainScheduler}
                        onChange={(e) => setTrainScheduler(e.target.value)}
                        className="w-full bg-slate-900 border border-slate-800 rounded-lg px-2.5 py-1.5 text-white"
                      >
                        <option value="warmup_cosine">Warmup + Cosine</option>
                        <option value="cosine">Cosine Annealing</option>
                        <option value="linear">Linear Decay</option>
                        <option value="step">Step Decay</option>
                        <option value="constant">Constant</option>
                      </select>
                    </div>
                  </div>
                </div>

                {/* Section 25 Telemetry Live Display */}
                {trainSimulationData && trainSimulationData.history && trainSimulationData.history.length > 0 && (
                  <div className="space-y-6">
                    {/* Live Metrics Grid (Exact Bölüm 25 Schema) */}
                    <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-3 font-mono">
                      <div className="p-3 rounded-2xl bg-slate-900/90 border border-slate-800">
                        <span className="text-[10px] text-slate-500 block uppercase">Step</span>
                        <span className="text-sm sm:text-base font-bold text-white">
                          {trainSimulationData.history[selectedTrainStep]?.step} / {trainSimulationData.total_steps}
                        </span>
                      </div>
                      <div className="p-3 rounded-2xl bg-slate-900/90 border border-slate-800">
                        <span className="text-[10px] text-slate-500 block uppercase">Epoch</span>
                        <span className="text-sm sm:text-base font-bold text-orange-400">
                          {trainSimulationData.history[selectedTrainStep]?.epoch}
                        </span>
                      </div>
                      <div className="p-3 rounded-2xl bg-slate-900/90 border border-slate-800">
                        <span className="text-[10px] text-slate-500 block uppercase">Train Loss</span>
                        <span className="text-sm sm:text-base font-bold text-emerald-400">
                          {trainSimulationData.history[selectedTrainStep]?.train_loss}
                        </span>
                      </div>
                      <div className="p-3 rounded-2xl bg-slate-900/90 border border-slate-800">
                        <span className="text-[10px] text-slate-500 block uppercase">Validation Loss</span>
                        <span className="text-sm sm:text-base font-bold text-cyan-400">
                          {trainSimulationData.history[selectedTrainStep]?.val_loss}
                        </span>
                      </div>
                      <div className="p-3 rounded-2xl bg-slate-900/90 border border-slate-800">
                        <span className="text-[10px] text-slate-500 block uppercase">Learning Rate</span>
                        <span className="text-sm sm:text-base font-bold text-indigo-400">
                          {trainSimulationData.history[selectedTrainStep]?.learning_rate}
                        </span>
                      </div>
                      <div className="p-3 rounded-2xl bg-slate-900/90 border border-slate-800">
                        <span className="text-[10px] text-slate-500 block uppercase">Tokens/sec</span>
                        <span className="text-sm sm:text-base font-bold text-amber-400">
                          {trainSimulationData.history[selectedTrainStep]?.tokens_per_sec.toLocaleString()}
                        </span>
                      </div>
                      <div className="p-3 rounded-2xl bg-slate-900/90 border border-slate-800">
                        <span className="text-[10px] text-slate-500 block uppercase">GPU (MPS)</span>
                        <span className="text-sm sm:text-base font-bold text-emerald-300">
                          {trainSimulationData.history[selectedTrainStep]?.gpu_pct}%
                        </span>
                      </div>
                      <div className="p-3 rounded-2xl bg-slate-900/90 border border-slate-800">
                        <span className="text-[10px] text-slate-500 block uppercase">VRAM</span>
                        <span className="text-sm sm:text-base font-bold text-purple-400">
                          {trainSimulationData.history[selectedTrainStep]?.vram_gb} / 12 GB
                        </span>
                      </div>
                    </div>

                    {/* Dual SVG Graphs */}
                    <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                      {/* Graph 1: Loss Curves */}
                      <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-3 font-mono">
                        <div className="flex items-center justify-between">
                          <span className="text-xs text-slate-300 font-bold flex items-center space-x-2">
                            <TrendingDown className="w-4 h-4 text-emerald-400" />
                            <span>EĞİTİM & DOĞRULAMA KAYBI (LOSS CURVES)</span>
                          </span>
                          <div className="flex items-center space-x-3 text-[10px]">
                            <span className="flex items-center space-x-1 text-emerald-400">
                              <span className="w-2.5 h-0.5 bg-emerald-400 inline-block" />
                              <span>Train Loss</span>
                            </span>
                            <span className="flex items-center space-x-1 text-cyan-400">
                              <span className="w-2.5 h-0.5 bg-cyan-400 inline-block" />
                              <span>Val Loss</span>
                            </span>
                          </div>
                        </div>

                        {/* SVG Polyline Renderer */}
                        <div className="h-52 w-full bg-slate-950/60 rounded-xl p-3 border border-slate-800/80 relative">
                          <svg className="w-full h-full" viewBox="0 0 500 160" preserveAspectRatio="none">
                            {/* Grid Lines */}
                            <line x1="0" y1="40" x2="500" y2="40" stroke="#1e293b" strokeDasharray="4 4" />
                            <line x1="0" y1="80" x2="500" y2="80" stroke="#1e293b" strokeDasharray="4 4" />
                            <line x1="0" y1="120" x2="500" y2="120" stroke="#1e293b" strokeDasharray="4 4" />

                            {/* Train Loss Polyline */}
                            {trainSimulationData.history.length > 1 && (
                              <polyline
                                fill="none"
                                stroke="#10b981"
                                strokeWidth="2.5"
                                points={trainSimulationData.history.map((h: any, i: number) => {
                                  const x = (i / (trainSimulationData.history.length - 1)) * 480 + 10;
                                  const y = 140 - Math.min(130, Math.max(10, (h.train_loss - 1.5) * 35));
                                  return `${x},${y}`;
                                }).join(' ')}
                              />
                            )}

                            {/* Val Loss Polyline */}
                            {trainSimulationData.history.length > 1 && (
                              <polyline
                                fill="none"
                                stroke="#06b6d4"
                                strokeWidth="2"
                                strokeDasharray="3 3"
                                points={trainSimulationData.history.map((h: any, i: number) => {
                                  const x = (i / (trainSimulationData.history.length - 1)) * 480 + 10;
                                  const y = 140 - Math.min(130, Math.max(10, (h.val_loss - 1.5) * 35));
                                  return `${x},${y}`;
                                }).join(' ')}
                              />
                            )}
                          </svg>

                          <div className="flex justify-between text-[10px] text-slate-500 pt-1">
                            <span>Adım 1</span>
                            <span>Adım {Math.floor(trainSimulationData.history.length / 2)}</span>
                            <span>Adım {trainSimulationData.history.length}</span>
                          </div>
                        </div>
                      </div>

                      {/* Graph 2: Learning Rate & Grad Norm */}
                      <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-3 font-mono">
                        <div className="flex items-center justify-between">
                          <span className="text-xs text-slate-300 font-bold flex items-center space-x-2">
                            <TrendingUp className="w-4 h-4 text-indigo-400" />
                            <span>LEARNING RATE & GRADIENT NORM</span>
                          </span>
                          <div className="flex items-center space-x-3 text-[10px]">
                            <span className="flex items-center space-x-1 text-indigo-400">
                              <span className="w-2.5 h-0.5 bg-indigo-400 inline-block" />
                              <span>LR</span>
                            </span>
                            <span className="flex items-center space-x-1 text-purple-400">
                              <span className="w-2.5 h-0.5 bg-purple-400 inline-block" />
                              <span>||g||_2</span>
                            </span>
                          </div>
                        </div>

                        {/* SVG Polyline Renderer */}
                        <div className="h-52 w-full bg-slate-950/60 rounded-xl p-3 border border-slate-800/80 relative">
                          <svg className="w-full h-full" viewBox="0 0 500 160" preserveAspectRatio="none">
                            <line x1="0" y1="40" x2="500" y2="40" stroke="#1e293b" strokeDasharray="4 4" />
                            <line x1="0" y1="80" x2="500" y2="80" stroke="#1e293b" strokeDasharray="4 4" />
                            <line x1="0" y1="120" x2="500" y2="120" stroke="#1e293b" strokeDasharray="4 4" />

                            {/* LR Polyline */}
                            {trainSimulationData.history.length > 1 && (
                              <polyline
                                fill="none"
                                stroke="#818cf8"
                                strokeWidth="2.5"
                                points={trainSimulationData.history.map((h: any, i: number) => {
                                  const x = (i / (trainSimulationData.history.length - 1)) * 480 + 10;
                                  const y = 140 - Math.min(130, Math.max(10, (h.learning_rate / (trainLr || 0.0005)) * 110));
                                  return `${x},${y}`;
                                }).join(' ')}
                              />
                            )}

                            {/* Grad Norm Polyline */}
                            {trainSimulationData.history.length > 1 && (
                              <polyline
                                fill="none"
                                stroke="#c084fc"
                                strokeWidth="1.5"
                                strokeDasharray="4 2"
                                points={trainSimulationData.history.map((h: any, i: number) => {
                                  const x = (i / (trainSimulationData.history.length - 1)) * 480 + 10;
                                  const y = 140 - Math.min(130, Math.max(10, (h.grad_norm / (trainClipGrad || 1.0)) * 70));
                                  return `${x},${y}`;
                                }).join(' ')}
                              />
                            )}
                          </svg>

                          <div className="flex justify-between text-[10px] text-slate-500 pt-1">
                            <span>Adım 1</span>
                            <span>Adım {Math.floor(trainSimulationData.history.length / 2)}</span>
                            <span>Adım {trainSimulationData.history.length}</span>
                          </div>
                        </div>
                      </div>
                    </div>

                    {/* Step History Pill Selector */}
                    <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-3 font-mono">
                      <span className="text-xs text-slate-400 font-bold block">
                        ADIM SEÇİCİ & İNCELEYİCİ (ADIM DETAYLARINI GÖRMEK İÇİN TIKLAYIN):
                      </span>
                      <div className="flex items-center space-x-2 overflow-x-auto pb-2 text-xs">
                        {trainSimulationData.history.map((item: any, idx: number) => (
                          <button
                            key={idx}
                            id={`btn-train-step-${item.step}`}
                            onClick={() => setSelectedTrainStep(idx)}
                            className={`px-3 py-1.5 rounded-lg border text-xs whitespace-nowrap transition-all ${
                              selectedTrainStep === idx
                                ? 'bg-orange-600 text-white border-orange-400 font-bold shadow-md shadow-orange-600/30'
                                : 'bg-slate-900 text-slate-400 border-slate-800 hover:text-white hover:bg-slate-800'
                            }`}
                          >
                            Adım {item.step} (L: {item.train_loss})
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* ========================================================================= */}
            {/* SUBTAB 2: BACKPROPAGATION & AĞIRLIK GÜNCELLEME (BÖLÜM 26)                  */}
            {/* ========================================================================= */}
            {trainingSubTab === 'backprop' && (
              <div className="space-y-6">
                <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-6 font-mono">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-800 pb-4">
                    <div>
                      <h3 className="font-bold text-white text-sm flex items-center space-x-2">
                        <Binary className="w-4 h-4 text-orange-400" />
                        <span>Bölüm 26: Backpropagation ve Gradyan Güncelleme İspatı</span>
                      </h3>
                      <p className="text-xs text-slate-400 mt-1">
                        Öğrenme Modu: Bir model ağırlığının gradyana ve öğrenme oranına göre nasıl güncellendiğini inceler.
                      </p>
                    </div>

                    <button
                      id="btn-calc-backprop"
                      onClick={() => runBackpropCalculation()}
                      disabled={bpLoading}
                      className="flex items-center space-x-2 px-4 py-2 rounded-xl bg-orange-600 hover:bg-orange-500 text-white text-xs font-bold transition-all shadow-md shadow-orange-600/20"
                    >
                      <RefreshCw className={`w-4 h-4 ${bpLoading ? 'animate-spin' : ''}`} />
                      <span>Güncellemeyi Hesapla</span>
                    </button>
                  </div>

                  {/* Interactive Sliders Grid */}
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-6">
                    <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800 space-y-2">
                      <div className="flex justify-between text-xs">
                        <span className="text-slate-400">Mevcut Ağırlık (Weight)</span>
                        <span className="text-white font-bold">{bpWeight}</span>
                      </div>
                      <input
                        type="range"
                        min={-1.0}
                        max={1.0}
                        step={0.01}
                        value={bpWeight}
                        onChange={(e) => setBpWeight(parseFloat(e.target.value))}
                        className="w-full accent-orange-500"
                      />
                    </div>

                    <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800 space-y-2">
                      <div className="flex justify-between text-xs">
                        <span className="text-slate-400">Hesaplanan Gradyan (Gradient)</span>
                        <span className="text-purple-300 font-bold">{bpGrad}</span>
                      </div>
                      <input
                        type="range"
                        min={-0.05}
                        max={0.05}
                        step={0.001}
                        value={bpGrad}
                        onChange={(e) => setBpGrad(parseFloat(e.target.value))}
                        className="w-full accent-purple-500"
                      />
                    </div>

                    <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800 space-y-2">
                      <div className="flex justify-between text-xs">
                        <span className="text-slate-400">Öğrenme Oranı (Learning Rate)</span>
                        <span className="text-indigo-400 font-bold">{bpLr}</span>
                      </div>
                      <input
                        type="range"
                        min={0.0001}
                        max={0.01}
                        step={0.0005}
                        value={bpLr}
                        onChange={(e) => setBpLr(parseFloat(e.target.value))}
                        className="w-full accent-indigo-500"
                      />
                    </div>
                  </div>

                  {/* Section 26 Exact Arithmetic Display */}
                  {bpResult && (
                    <div className="space-y-4">
                      <div className="p-5 rounded-2xl bg-black/60 border border-orange-500/30 space-y-4">
                        <span className="text-xs text-orange-400 uppercase font-bold tracking-wider block">
                          MATEMATİKSEL ADIM ADIM HESAPLAMA (SECTION 26 EXAMPLE)
                        </span>

                        <div className="grid grid-cols-1 sm:grid-cols-4 gap-4 text-xs font-mono">
                          <div className="p-3 rounded-xl bg-slate-900 border border-slate-800">
                            <span className="text-slate-500 block text-[10px]">Eski Ağırlık (w_t)</span>
                            <span className="text-slate-200 font-bold text-sm">{bpResult.initial_weight}</span>
                          </div>
                          <div className="p-3 rounded-xl bg-slate-900 border border-slate-800">
                            <span className="text-slate-500 block text-[10px]">Gradyan (g_t)</span>
                            <span className="text-purple-300 font-bold text-sm">{bpResult.gradient}</span>
                          </div>
                          <div className="p-3 rounded-xl bg-slate-900 border border-slate-800">
                            <span className="text-slate-500 block text-[10px]">Öğrenme Oranı (eta)</span>
                            <span className="text-indigo-300 font-bold text-sm">{bpResult.learning_rate}</span>
                          </div>
                          <div className="p-3 rounded-xl bg-emerald-950/40 border border-emerald-500/40">
                            <span className="text-emerald-400 block text-[10px]">Yeni Ağırlık (w_t+1)</span>
                            <span className="text-emerald-300 font-bold text-sm">{bpResult.new_weight}</span>
                          </div>
                        </div>

                        {/* Formula Box */}
                        <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800 text-xs space-y-1">
                          <span className="text-slate-400 block font-bold">Hesaplama Formülü:</span>
                          <div className="text-emerald-400 font-bold">
                            new_weight = weight - learning_rate * gradient
                          </div>
                          <div className="text-slate-300 pt-1">
                            {bpResult.initial_weight} - ({bpResult.learning_rate} * {bpResult.gradient}) = {bpResult.new_weight}
                          </div>
                        </div>

                        {/* Numerical vs Analytical Verification */}
                        {bpResult.verification && (
                          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 p-3 rounded-xl bg-slate-900/50 border border-slate-800 text-xs">
                            <div className="flex items-center space-x-2 text-slate-300">
                              <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                              <span>Sayısal Türev Doğrulaması (Finite Differences Check):</span>
                              <span className="text-emerald-300 font-bold">Hata = {bpResult.verification.absolute_error}</span>
                            </div>
                            <span className="px-2.5 py-1 rounded bg-emerald-500/20 text-emerald-300 text-[10px] font-bold">
                              DOGRU (ACCURATE)
                            </span>
                          </div>
                        )}
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* ========================================================================= */}
            {/* SUBTAB 3: OPTIMIZER LAB (BÖLÜM 27)                                        */}
            {/* ========================================================================= */}
            {trainingSubTab === 'optimizer_lab' && (
              <div className="space-y-6">
                <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-6 font-mono">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-800 pb-4">
                    <div>
                      <h3 className="font-bold text-white text-sm flex items-center space-x-2">
                        <Sliders className="w-4 h-4 text-orange-400" />
                        <span>Bölüm 27: Optimizer Karşılaştırma Laboratuvarı</span>
                      </h3>
                      <p className="text-xs text-slate-400 mt-1">
                        SGD, Momentum, Adam ve AdamW algoritmalarını 2D kayıp yüzeyinde (Loss Surface) eşzamanlı yarıştırın.
                      </p>
                    </div>

                    <button
                      id="btn-run-opt-compare"
                      onClick={() => runOptimizerComparison()}
                      disabled={optLoading}
                      className="flex items-center space-x-2 px-4 py-2 rounded-xl bg-orange-600 hover:bg-orange-500 text-white text-xs font-bold transition-all shadow-md shadow-orange-600/20"
                    >
                      <Play className="w-4 h-4 fill-white" />
                      <span>{optLoading ? 'Yarıştırılıyor...' : 'Optimizerları Yarıştır'}</span>
                    </button>
                  </div>

                  {/* Surface & Steps Selector */}
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-xs">
                    <div>
                      <label className="text-slate-400 block mb-1">Kayıp Yüzeyi (Surface)</label>
                      <select
                        value={optSurface}
                        onChange={(e: any) => setOptSurface(e.target.value)}
                        className="w-full bg-slate-900 border border-slate-800 rounded-lg px-2.5 py-2 text-white"
                      >
                        <option value="quadratic">Kuadratik Kase (Quadratic Bowl)</option>
                        <option value="rosenbrock">Rosenbrock Vadisi (Banana Function)</option>
                        <option value="saddle">Eyer Noktası (Saddle Point)</option>
                      </select>
                    </div>

                    <div>
                      <label className="text-slate-400 block mb-1">Adım Sayısı: {optSteps}</label>
                      <input
                        type="range"
                        min={10}
                        max={60}
                        step={5}
                        value={optSteps}
                        onChange={(e) => setOptSteps(parseInt(e.target.value))}
                        className="w-full accent-orange-500 mt-2"
                      />
                    </div>

                    <div>
                      <label className="text-slate-400 block mb-1">Öğrenme Oranı (LR): {optLr}</label>
                      <input
                        type="range"
                        min={0.01}
                        max={0.2}
                        step={0.01}
                        value={optLr}
                        onChange={(e) => setOptLr(parseFloat(e.target.value))}
                        className="w-full accent-orange-500 mt-2"
                      />
                    </div>
                  </div>

                  {/* Comparison Table & Convergence Display */}
                  {optCompareData && optCompareData.optimizers && (
                    <div className="space-y-6">
                      {/* Trajectory Canvas / SVG Representation */}
                      <div className="p-5 rounded-2xl bg-slate-950/80 border border-slate-800 space-y-3">
                        <span className="text-xs text-orange-400 font-bold block">
                          2D YÖRÜNGE VE YAKINSAMA HARİTASI (CONVERGENCE TRAJECTORIES):
                        </span>
                        <div className="h-56 w-full bg-black/60 rounded-xl p-3 border border-slate-800/80 relative flex items-center justify-center">
                          <svg className="w-full h-full" viewBox="-2.5 -2.5 5 5">
                            {/* Grid concentric circles */}
                            <circle cx="0" cy="0" r="0.5" stroke="#1e293b" fill="none" strokeDasharray="0.1 0.1" strokeWidth="0.02" />
                            <circle cx="0" cy="0" r="1.0" stroke="#1e293b" fill="none" strokeDasharray="0.1 0.1" strokeWidth="0.02" />
                            <circle cx="0" cy="0" r="1.5" stroke="#1e293b" fill="none" strokeDasharray="0.1 0.1" strokeWidth="0.02" />
                            <circle cx="0" cy="0" r="2.0" stroke="#1e293b" fill="none" strokeDasharray="0.1 0.1" strokeWidth="0.02" />
                            {/* Center Minimum Marker */}
                            <circle cx="0" cy="0" r="0.08" fill="#10b981" />

                            {/* Optimizer Paths */}
                            {optCompareData.optimizers.map((optItem: any, idx: number) => {
                              const colors = ['#ef4444', '#f59e0b', '#06b6d4', '#10b981'];
                              const color = colors[idx % colors.length];
                              const pointsStr = optItem.trajectory.map((p: any) => `${p.x},${p.y}`).join(' ');
                              return (
                                <g key={idx}>
                                  <polyline fill="none" stroke={color} strokeWidth="0.04" points={pointsStr} />
                                  <circle cx={optItem.trajectory[0].x} cy={optItem.trajectory[0].y} r="0.05" fill="#ffffff" />
                                  <circle cx={optItem.trajectory[optItem.trajectory.length - 1].x} cy={optItem.trajectory[optItem.trajectory.length - 1].y} r="0.06" fill={color} />
                                </g>
                              );
                            })}
                          </svg>
                        </div>
                      </div>

                      {/* Performance Comparison Cards */}
                      <div className="grid grid-cols-1 sm:grid-cols-4 gap-4 text-xs font-mono">
                        {optCompareData.optimizers.map((item: any, idx: number) => {
                          const borderColors = [
                            'border-rose-500/40 bg-rose-950/10 text-rose-300',
                            'border-amber-500/40 bg-amber-950/10 text-amber-300',
                            'border-cyan-500/40 bg-cyan-950/10 text-cyan-300',
                            'border-emerald-500/40 bg-emerald-950/10 text-emerald-300'
                          ];
                          const cStyle = borderColors[idx % borderColors.length];
                          return (
                            <div key={idx} className={`p-4 rounded-xl border ${cStyle} space-y-2`}>
                              <div className="flex justify-between items-center border-b border-slate-800 pb-2">
                                <span className="font-bold text-sm text-white">{item.optimizer}</span>
                                <span className="text-[10px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-300">
                                  Adım: {item.trajectory.length - 1}
                                </span>
                              </div>
                              <div className="flex justify-between">
                                <span className="text-slate-400">Son Kayıp:</span>
                                <span className="font-bold text-white">{item.final_loss}</span>
                              </div>
                              <div className="flex justify-between">
                                <span className="text-slate-400">Son Konum:</span>
                                <span className="text-slate-300">({item.final_pos[0]}, {item.final_pos[1]})</span>
                              </div>
                              <div className="flex justify-between text-[11px] pt-1 border-t border-slate-800">
                                <span className="text-slate-400">Bellek Yükü:</span>
                                <span className="font-bold">
                                  {item.optimizer === 'SGD' ? '0x Ek Tensör' : item.optimizer.includes('Momentum') ? '1x Hız Tensörü' : '2x (m + v Tensörü)'}
                                </span>
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* ========================================================================= */}
            {/* SUBTAB 4: LR SCHEDULERS & CHECKPOINTS (BÖLÜM 28-30)                       */}
            {/* ========================================================================= */}
            {trainingSubTab === 'schedulers_checkpoints' && (
              <div className="space-y-6">
                {/* Part A: Learning Rate Schedulers Curves */}
                <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-5 font-mono">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-800 pb-4">
                    <div>
                      <h3 className="font-bold text-white text-sm flex items-center space-x-2">
                        <TrendingUp className="w-4 h-4 text-indigo-400" />
                        <span>Bölüm 28: Learning Rate Çizelgeleyicileri (Schedulers)</span>
                      </h3>
                      <p className="text-xs text-slate-400 mt-1">
                        Constant, Linear, Cosine Annealing, Warmup + Cosine ve Step Decay eğrilerini karşılaştırın.
                      </p>
                    </div>

                    <button
                      id="btn-gen-sched-curves"
                      onClick={() => runSchedulerCurves()}
                      disabled={schedLoading}
                      className="flex items-center space-x-2 px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-bold transition-all shadow-md shadow-indigo-600/20"
                    >
                      <RefreshCw className={`w-4 h-4 ${schedLoading ? 'animate-spin' : ''}`} />
                      <span>Eğrileri Yeniden Çiz</span>
                    </button>
                  </div>

                  {/* Multi-Schedule Curves SVG Display */}
                  {schedCurvesData && schedCurvesData.schedules && (
                    <div className="space-y-4">
                      <div className="h-52 w-full bg-slate-950/80 rounded-xl p-3 border border-slate-800/80 relative">
                        <svg className="w-full h-full" viewBox="0 0 500 160" preserveAspectRatio="none">
                          <line x1="0" y1="40" x2="500" y2="40" stroke="#1e293b" strokeDasharray="4 4" />
                          <line x1="0" y1="80" x2="500" y2="80" stroke="#1e293b" strokeDasharray="4 4" />
                          <line x1="0" y1="120" x2="500" y2="120" stroke="#1e293b" strokeDasharray="4 4" />

                          {/* Render Each Scheduler Curve */}
                          {Object.entries(schedCurvesData.schedules).map(([name, curve]: [string, any], idx: number) => {
                            const colors = ['#94a3b8', '#38bdf8', '#818cf8', '#10b981', '#f59e0b'];
                            const color = colors[idx % colors.length];
                            const pointsStr = curve.map((lrVal: number, stepIdx: number) => {
                              const x = (stepIdx / (curve.length - 1)) * 480 + 10;
                              const y = 140 - Math.min(130, Math.max(10, (lrVal / schedBaseLr) * 120));
                              return `${x},${y}`;
                            }).join(' ');
                            return (
                              <polyline
                                key={name}
                                fill="none"
                                stroke={color}
                                strokeWidth="2.5"
                                points={pointsStr}
                              />
                            );
                          })}
                        </svg>

                        <div className="flex justify-between text-[10px] text-slate-500 pt-1">
                          <span>Adım 0</span>
                          <span>Adım {Math.floor(schedCurvesData.total_steps / 2)}</span>
                          <span>Adım {schedCurvesData.total_steps}</span>
                        </div>
                      </div>

                      {/* Legend Bar */}
                      <div className="flex flex-wrap items-center gap-4 text-xs">
                        <span className="flex items-center space-x-1.5 text-slate-400">
                          <span className="w-3 h-1 bg-slate-400 rounded" />
                          <span>Constant</span>
                        </span>
                        <span className="flex items-center space-x-1.5 text-sky-400">
                          <span className="w-3 h-1 bg-sky-400 rounded" />
                          <span>Linear Decay</span>
                        </span>
                        <span className="flex items-center space-x-1.5 text-indigo-400">
                          <span className="w-3 h-1 bg-indigo-400 rounded" />
                          <span>Cosine Annealing</span>
                        </span>
                        <span className="flex items-center space-x-1.5 text-emerald-400 font-bold">
                          <span className="w-3 h-1 bg-emerald-400 rounded" />
                          <span>Warmup + Cosine (Modern LLM Standard)</span>
                        </span>
                        <span className="flex items-center space-x-1.5 text-amber-400">
                          <span className="w-3 h-1 bg-amber-400 rounded" />
                          <span>Step Decay</span>
                        </span>
                      </div>
                    </div>
                  )}
                </div>

                {/* Part B: Checkpoint Browser & Resume Training (Bölüm 29 & 30) */}
                <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-5 font-mono">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-800 pb-4">
                    <div>
                      <h3 className="font-bold text-white text-sm flex items-center space-x-2">
                        <HardDrive className="w-4 h-4 text-orange-400" />
                        <span>Bölüm 29-30: Checkpoint Sistemi & Resume Training</span>
                      </h3>
                      <p className="text-xs text-slate-400 mt-1">
                        Diskte saklanan model ağırlıkları (.npz), optimizer durumları ve yarıda kalan eğitimi sürdürme desteği.
                      </p>
                    </div>

                    <button
                      onClick={() => loadCheckpoints()}
                      className="flex items-center space-x-2 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs"
                    >
                      <RefreshCw className="w-3.5 h-3.5" />
                      <span>Checkpoint Listesini Yenile</span>
                    </button>
                  </div>

                  {resumeMessage && (
                    <div className="p-3 rounded-xl bg-emerald-950/50 border border-emerald-500/40 text-emerald-300 text-xs flex items-center space-x-2">
                      <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                      <span>{resumeMessage}</span>
                    </div>
                  )}

                  {/* Checkpoint File List */}
                  {checkpointsList && checkpointsList.length > 0 ? (
                    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4 text-xs">
                      {checkpointsList.map((ckpt: any, idx: number) => (
                        <div key={idx} className="p-4 rounded-xl bg-slate-900/80 border border-slate-800 space-y-3">
                          <div className="flex justify-between items-center border-b border-slate-800/60 pb-2">
                            <span className="font-bold text-white flex items-center space-x-1.5">
                              <FileCode className="w-4 h-4 text-orange-400" />
                              <span>{ckpt.folder || `step-${ckpt.step}`}</span>
                            </span>
                            {ckpt.is_best && (
                              <span className="px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 text-[10px] font-bold">
                                BEST MODEL
                              </span>
                            )}
                          </div>

                          <div className="space-y-1 text-slate-400 text-[11px]">
                            <div className="flex justify-between">
                              <span>Run ID:</span>
                              <span className="text-slate-200 font-bold">{ckpt.run_id}</span>
                            </div>
                            <div className="flex justify-between">
                              <span>Adım:</span>
                              <span className="text-orange-300 font-bold">{ckpt.step}</span>
                            </div>
                            {ckpt.metrics && (
                              <>
                                <div className="flex justify-between">
                                  <span>Train Loss:</span>
                                  <span className="text-emerald-400">{ckpt.metrics.train_loss}</span>
                                </div>
                                <div className="flex justify-between">
                                  <span>Perplexity:</span>
                                  <span className="text-purple-300">{ckpt.metrics.perplexity}</span>
                                </div>
                              </>
                            )}
                            <div className="flex justify-between text-slate-500 text-[10px] pt-1">
                              <span>Tarih:</span>
                              <span>{ckpt.formatted_time}</span>
                            </div>
                          </div>

                          <button
                            id="btn-resume-ckpt"
                            onClick={() => resumeFromCheckpoint(ckpt.path)}
                            className="w-full mt-2 py-2 rounded-lg bg-orange-600/20 hover:bg-orange-600/40 text-orange-300 border border-orange-500/30 text-xs font-bold transition-all flex items-center justify-center space-x-2"
                          >
                            <Play className="w-3.5 h-3.5 fill-current" />
                            <span>Buradan Eğitime Devam Et (Resume)</span>
                          </button>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div className="p-8 text-center text-slate-500 text-xs bg-slate-900/40 rounded-xl border border-slate-800">
                      Henüz kaydedilmiş checkpoint bulunamadı. Yukarıdaki "Eğitim Simülasyonunu Başlat" butonuna tıklayarak ilk checkpoint'inizi oluşturabilirsiniz.
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
  );
}
