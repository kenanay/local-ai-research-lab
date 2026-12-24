'use client';

import React from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  BarChart3,
  Check,
  Database,
  HardDrive,
  Hash,
  Layers,
  Play,
  RefreshCw,
  Server,
  ShieldCheck,
  Sparkles,
  Split,
  Target,
  Upload
} from 'lucide-react';

export function MlopsTab({ ctx }: { ctx: any }) {
  const {
    analyzeMlopsDrift,
    compareMlopsExperiments,
    evaluateMlopsCanary,
    loadMlopsDatasets,
    loadMlopsDeploymentStatus,
    loadMlopsExperiments,
    loadMlopsJobs,
    loadMlopsModels,
    mlopsCanaryAnomalyInject,
    mlopsCanaryEvalLoading,
    mlopsCanaryEvalResult,
    mlopsCanaryTrafficPct,
    mlopsCompareExpA,
    mlopsCompareExpB,
    mlopsCompareLoading,
    mlopsCompareResult,
    mlopsDatasetsList,
    mlopsDeploymentStatus,
    mlopsDriftResult,
    mlopsDriftScenario,
    mlopsExperiments,
    mlopsJobsList,
    mlopsModels,
    mlopsRegName,
    mlopsRegParamsM,
    mlopsRegPerplexity,
    mlopsRegVersion,
    mlopsSubTab,
    mlopsTargetStage,
    mlopsTransitionModelId,
    mlopsTransitionResult,
    registerMlopsModel,
    setMlopsCanaryAnomalyInject,
    setMlopsCanaryTrafficPct,
    setMlopsCompareExpA,
    setMlopsCompareExpB,
    setMlopsDriftScenario,
    setMlopsRegName,
    setMlopsRegParamsM,
    setMlopsRegPerplexity,
    setMlopsRegVersion,
    setMlopsSubTab,
    setMlopsTargetStage,
    setMlopsTransitionModelId,
    transitionMlopsStage,
    updateMlopsTrafficSplit,
  } = ctx;

  return (
          <div className="space-y-8 animate-in fade-in duration-500">
            {/* Header */}
            <div className="glass-panel p-6 sm:p-8 rounded-3xl border border-sky-500/20 bg-gradient-to-br from-slate-900/90 via-slate-900/60 to-sky-950/20 relative overflow-hidden">
              <div className="absolute top-0 right-0 w-96 h-96 bg-sky-500/10 rounded-full blur-3xl -z-10 pointer-events-none" />
              <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
                <div className="space-y-2">
                  <div className="flex items-center space-x-3">
                    <span className="p-2.5 rounded-2xl bg-sky-500/20 border border-sky-500/30 text-sky-400">
                      <Layers className="w-6 h-6" />
                    </span>
                    <div>
                      <div className="flex items-center space-x-2">
                        <span className="text-xs font-mono font-bold px-2 py-0.5 rounded bg-sky-500/20 text-sky-300 border border-sky-500/30">
                          Faz 20
                        </span>
                        <span className="text-xs text-slate-400 font-mono">Bölüm 106 • Production / MLOps</span>
                      </div>
                      <h2 className="text-2xl font-bold tracking-tight text-white mt-1">
                        Production & MLOps Lab: Registry, Canary & Drift Observability
                      </h2>
                    </div>
                  </div>
                  <p className="text-sm text-slate-400 max-w-3xl">
                    Model Sürümleme ve Yaşam Döngüsü (Governance), Canary ve Blue/Green Dağıtımları, Otomatik Hata Eşiği Geri Alma (Rollback), Veri ve Kavram Kayması (PSI & Drift) Tespiti ve Otomatik Yeniden Eğitim.
                  </p>
                </div>

                <div className="flex flex-wrap md:flex-col items-end gap-2 text-xs font-mono">
                  <div className="px-3 py-1.5 rounded-lg bg-slate-900/80 border border-sky-500/30 text-sky-300">
                    <span className="text-slate-400">Model Sayısı:</span> {mlopsModels?.length || 3} Kayıtlı Sürüm
                  </div>
                  <div className="px-3 py-1.5 rounded-lg bg-slate-900/80 border border-emerald-500/30 text-emerald-300">
                    <span className="text-slate-400">Dağıtım:</span> {mlopsDeploymentStatus?.strategy || 'canary'} ({mlopsDeploymentStatus?.traffic_split?.canary_pct || 10}% Canary)
                  </div>
                </div>
              </div>

              {/* Subtab Navigation */}
              <div className="flex flex-wrap gap-2 mt-6 pt-6 border-t border-slate-800/80">
                <button
                  id="tab-mlops-registry"
                  onClick={() => setMlopsSubTab('registry')}
                  className={`flex items-center space-x-2 px-3.5 py-2 rounded-xl text-xs font-semibold transition-all ${
                    mlopsSubTab === 'registry'
                      ? 'bg-sky-600 text-white shadow-lg shadow-sky-600/30'
                      : 'bg-slate-900/60 text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 border border-slate-800'
                  }`}
                >
                  <Database className="w-4 h-4 text-sky-400" />
                  <span>1. Model Registry & Yönetişim (Governance)</span>
                </button>
                <button
                  id="tab-mlops-canary"
                  onClick={() => {
                    setMlopsSubTab('canary');
                    loadMlopsDeploymentStatus();
                  }}
                  className={`flex items-center space-x-2 px-3.5 py-2 rounded-xl text-xs font-semibold transition-all ${
                    mlopsSubTab === 'canary'
                      ? 'bg-sky-600 text-white shadow-lg shadow-sky-600/30'
                      : 'bg-slate-900/60 text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 border border-slate-800'
                  }`}
                >
                  <Split className="w-4 h-4 text-emerald-400" />
                  <span>2. Canary Dağıtım & Otomatik Rollback</span>
                </button>
                <button
                  id="tab-mlops-drift"
                  onClick={() => {
                    setMlopsSubTab('drift');
                    analyzeMlopsDrift(mlopsDriftScenario);
                  }}
                  className={`flex items-center space-x-2 px-3.5 py-2 rounded-xl text-xs font-semibold transition-all ${
                    mlopsSubTab === 'drift'
                      ? 'bg-sky-600 text-white shadow-lg shadow-sky-600/30'
                      : 'bg-slate-900/60 text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 border border-slate-800'
                  }`}
                >
                  <Activity className="w-4 h-4 text-amber-400" />
                  <span>3. Veri & Kavram Kayması (PSI & Drift)</span>
                </button>
                <button
                  id="tab-mlops-experiments"
                  onClick={() => {
                    setMlopsSubTab('experiments');
                    loadMlopsExperiments();
                    compareMlopsExperiments(mlopsCompareExpA, mlopsCompareExpB);
                  }}
                  className={`flex items-center space-x-2 px-3.5 py-2 rounded-xl text-xs font-semibold transition-all ${
                    mlopsSubTab === 'experiments'
                      ? 'bg-sky-600 text-white shadow-lg shadow-sky-600/30'
                      : 'bg-slate-900/60 text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 border border-slate-800'
                  }`}
                >
                  <BarChart3 className="w-4 h-4 text-purple-400" />
                  <span>4. Deney Takibi & Tekrarlanabilirlik</span>
                </button>
                <button
                  id="tab-mlops-datasets"
                  onClick={() => {
                    setMlopsSubTab('datasets');
                    loadMlopsDatasets();
                    loadMlopsJobs();
                  }}
                  className={`flex items-center space-x-2 px-3.5 py-2 rounded-xl text-xs font-semibold transition-all ${
                    mlopsSubTab === 'datasets'
                      ? 'bg-sky-600 text-white shadow-lg shadow-sky-600/30'
                      : 'bg-slate-900/60 text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 border border-slate-800'
                  }`}
                >
                  <HardDrive className="w-4 h-4 text-cyan-400" />
                  <span>5. Veri Havuzu & İş Kuyruğu</span>
                </button>
              </div>
            </div>

            {/* ================================================================= */}
            {/* SUBTAB 1: MODEL REGISTRY & GOVERNANCE                             */}
            {/* ================================================================= */}
            {mlopsSubTab === 'registry' && (
              <div className="space-y-6">
                {/* Registered Models Catalog */}
                <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                  <div className="flex items-center justify-between">
                    <h3 className="text-base font-semibold text-white flex items-center space-x-2">
                      <Database className="w-5 h-5 text-sky-400" />
                      <span>Kayıtlı Model Havuzu (Enterprise Model Registry)</span>
                    </h3>
                    <button
                      onClick={loadMlopsModels}
                      className="px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-xs text-slate-300 hover:text-white flex items-center space-x-1"
                    >
                      <RefreshCw className="w-3.5 h-3.5" />
                      <span>Yenile</span>
                    </button>
                  </div>

                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs font-mono">
                      <thead className="bg-slate-950/60 text-slate-400 uppercase text-[10px] tracking-wider border-b border-slate-800">
                        <tr>
                          <th className="p-3">Model Kimliği & Adı</th>
                          <th className="p-3">Sürüm</th>
                          <th className="p-3">Aşama (Stage)</th>
                          <th className="p-3">Parametre</th>
                          <th className="p-3">Perplexity</th>
                          <th className="p-3">P95 Gecikme</th>
                          <th className="p-3">Lineage Hash</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/60">
                        {mlopsModels?.map((m: any) => (
                          <tr key={m.model_id} className="hover:bg-slate-900/40 transition-colors">
                            <td className="p-3 font-semibold text-white">
                              <div>{m.model_name}</div>
                              <div className="text-[10px] text-slate-500 font-normal">{m.model_id}</div>
                            </td>
                            <td className="p-3 text-cyan-300">v{m.version}</td>
                            <td className="p-3">
                              <span
                                className={`px-2 py-0.5 rounded text-[10px] font-bold ${
                                  m.stage === 'PRODUCTION'
                                    ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                                    : m.stage === 'STAGING'
                                    ? 'bg-amber-500/20 text-amber-300 border border-amber-500/30'
                                    : m.stage === 'DEVELOPMENT'
                                    ? 'bg-sky-500/20 text-sky-300 border border-sky-500/30'
                                    : 'bg-slate-800 text-slate-400'
                                }`}
                              >
                                {m.stage}
                              </span>
                            </td>
                            <td className="p-3 text-slate-300">{m.parameters_m}M</td>
                            <td className="p-3 text-emerald-400 font-bold">{m.metrics?.perplexity}</td>
                            <td className="p-3 text-slate-300">{m.metrics?.latency_p95_ms} ms</td>
                            <td className="p-3 text-[10px] text-slate-500">
                              {m.lineage?.dataset_checksum?.substring(0, 16)}...
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* Stage Transition & Governance Form */}
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                  {/* Left: Stage Transition */}
                  <div className="lg:col-span-6 glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                    <h3 className="text-sm font-semibold text-white flex items-center space-x-2">
                      <ShieldCheck className="w-4 h-4 text-emerald-400" />
                      <span>Yaşam Döngüsü Aşaması Geçişi (Governance Gates)</span>
                    </h3>
                    <p className="text-xs text-slate-400">
                      Modelleri PRODUCTION aşamasına taşırken yönetişim kapıları (Perplexity ≤ 10.0) otomatik denetlenir.
                    </p>

                    <div className="space-y-3 font-mono text-xs">
                      <div>
                        <label className="text-slate-400 block mb-1">Model Seçin:</label>
                        <select
                          value={mlopsTransitionModelId}
                          onChange={(e) => setMlopsTransitionModelId(e.target.value)}
                          className="w-full p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-white focus:outline-none focus:border-sky-500/50"
                        >
                          {mlopsModels?.map((m: any) => (
                            <option key={m.model_id} value={m.model_id}>
                              {m.model_name} (v{m.version}) - Mevcut: {m.stage}
                            </option>
                          ))}
                        </select>
                      </div>

                      <div>
                        <label className="text-slate-400 block mb-1">Hedef Aşama (Target Stage):</label>
                        <select
                          value={mlopsTargetStage}
                          onChange={(e) => setMlopsTargetStage(e.target.value)}
                          className="w-full p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-white focus:outline-none focus:border-sky-500/50"
                        >
                          <option value="DEVELOPMENT">DEVELOPMENT (Geliştirme)</option>
                          <option value="STAGING">STAGING (Aday Test Ortamı)</option>
                          <option value="PRODUCTION">PRODUCTION (Canlı Hizmet)</option>
                          <option value="ARCHIVED">ARCHIVED (Arşivlenmiş)</option>
                        </select>
                      </div>

                      <button
                        id="btn-mlops-transition"
                        onClick={() => transitionMlopsStage(mlopsTransitionModelId, mlopsTargetStage)}
                        className="w-full py-2.5 rounded-xl bg-sky-600 hover:bg-sky-500 text-white font-medium text-xs flex items-center justify-center space-x-2 shadow-lg shadow-sky-600/30 transition-all font-sans"
                      >
                        <ArrowRight className="w-4 h-4" />
                        <span>Aşamayı Değiştir & Doğrula</span>
                      </button>

                      {mlopsTransitionResult && (
                        <div className="p-3 rounded-xl bg-slate-950 border border-slate-800 space-y-1 text-[11px]">
                          {mlopsTransitionResult.success ? (
                            <span className="text-emerald-400 font-bold block">
                              ✓ Aşama Değişikliği Başarılı: {mlopsTransitionResult.previous_stage} → {mlopsTransitionResult.new_stage}
                            </span>
                          ) : (
                            <span className="text-rose-400 font-bold block">
                              ✗ {mlopsTransitionResult.error}
                            </span>
                          )}
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Right: Register New Model */}
                  <div className="lg:col-span-6 glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                    <h3 className="text-sm font-semibold text-white flex items-center space-x-2">
                      <Upload className="w-4 h-4 text-sky-400" />
                      <span>Yeni Model Sürümü Kaydet (Register Model)</span>
                    </h3>

                    <div className="grid grid-cols-2 gap-3 font-mono text-xs">
                      <div>
                        <label className="text-slate-400 block mb-1">Model Adı:</label>
                        <input
                          type="text"
                          value={mlopsRegName}
                          onChange={(e) => setMlopsRegName(e.target.value)}
                          className="w-full p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-white focus:outline-none"
                        />
                      </div>
                      <div>
                        <label className="text-slate-400 block mb-1">Sürüm:</label>
                        <input
                          type="text"
                          value={mlopsRegVersion}
                          onChange={(e) => setMlopsRegVersion(e.target.value)}
                          className="w-full p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-white focus:outline-none"
                        />
                      </div>
                      <div>
                        <label className="text-slate-400 block mb-1">Parametre (M):</label>
                        <input
                          type="number"
                          value={mlopsRegParamsM}
                          onChange={(e) => setMlopsRegParamsM(Number(e.target.value))}
                          className="w-full p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-white focus:outline-none"
                        />
                      </div>
                      <div>
                        <label className="text-slate-400 block mb-1">Perplexity:</label>
                        <input
                          type="number"
                          step="0.01"
                          value={mlopsRegPerplexity}
                          onChange={(e) => setMlopsRegPerplexity(Number(e.target.value))}
                          className="w-full p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-white focus:outline-none"
                        />
                      </div>
                    </div>

                    <button
                      id="btn-mlops-register"
                      onClick={registerMlopsModel}
                      className="w-full py-2.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white font-medium text-xs flex items-center justify-center space-x-2 shadow-lg shadow-emerald-600/30 transition-all font-sans"
                    >
                      <Check className="w-4 h-4" />
                      <span>Model Registry'ye Kaydet (Development)</span>
                    </button>
                  </div>
                </div>
              </div>
            )}

            {/* ================================================================= */}
            {/* SUBTAB 2: CANARY DEPLOYMENTS & AUTO-ROLLBACK                     */}
            {/* ================================================================= */}
            {mlopsSubTab === 'canary' && (
              <div className="space-y-6">
                {/* Active Deployment Card */}
                <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    <div>
                      <h3 className="text-base font-semibold text-white flex items-center space-x-2">
                        <Split className="w-5 h-5 text-emerald-400" />
                        <span>Canary ve Blue/Green Trafik Yönlendirme Kontrolü</span>
                      </h3>
                      <p className="text-xs text-slate-400 mt-1">
                        Canlı kullanıcı isteklerini Stable (Güvenli) ve Canary (Yeni Aday) modelleri arasında dinamik olarak paylaştırın.
                      </p>
                    </div>

                    <span className={`px-3 py-1 rounded-full text-xs font-mono font-bold ${
                      mlopsDeploymentStatus?.status === 'HEALTHY'
                        ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                        : mlopsDeploymentStatus?.status === 'ROLLED_BACK_TO_STABLE'
                        ? 'bg-rose-500/20 text-rose-300 border border-rose-500/30'
                        : 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/30'
                    }`}>
                      Durum: {mlopsDeploymentStatus?.status || 'HEALTHY'}
                    </span>
                  </div>

                  {/* Traffic Split Slider */}
                  <div className="p-4 rounded-xl bg-slate-950/60 border border-slate-800 space-y-3 font-mono text-xs">
                    <div className="flex items-center justify-between">
                      <span className="text-slate-400">Trafik Dağılımı:</span>
                      <div className="flex items-center space-x-3">
                        <span className="text-sky-300 font-bold">Stable: {100 - mlopsCanaryTrafficPct}%</span>
                        <span className="text-emerald-300 font-bold">Canary: {mlopsCanaryTrafficPct}%</span>
                      </div>
                    </div>

                    <input
                      type="range"
                      min="0"
                      max="100"
                      step="5"
                      value={mlopsCanaryTrafficPct}
                      onChange={(e) => {
                        const val = Number(e.target.value);
                        setMlopsCanaryTrafficPct(val);
                        updateMlopsTrafficSplit(val);
                      }}
                      className="w-full accent-emerald-500 cursor-pointer"
                    />

                    <div className="flex justify-between text-[10px] text-slate-500">
                      <span>%0 (Yalnızca Stable)</span>
                      <span>%50 (A/B Testi)</span>
                      <span>%100 (Tam Terfi - Full Promotion)</span>
                    </div>
                  </div>

                  {/* Simulation & Rollback Trigger Controls */}
                  <div className="grid grid-cols-1 md:grid-cols-12 gap-4 pt-2">
                    <div className="md:col-span-8 flex flex-col sm:flex-row items-center gap-3">
                      <div className="flex items-center space-x-2 p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-xs text-white">
                        <input
                          type="checkbox"
                          checked={mlopsCanaryAnomalyInject}
                          onChange={(e) => setMlopsCanaryAnomalyInject(e.target.checked)}
                          className="w-4 h-4 rounded text-rose-600 focus:ring-0 cursor-pointer"
                        />
                        <span>Yüksek Gecikme ve Hata Enjekte Et (Anomali Simülasyonu)</span>
                      </div>

                      <button
                        id="btn-mlops-eval-canary"
                        onClick={() => evaluateMlopsCanary(1000, mlopsCanaryAnomalyInject)}
                        disabled={mlopsCanaryEvalLoading}
                        className="w-full sm:w-auto px-5 py-2.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white font-medium text-xs flex items-center justify-center space-x-2 shadow-lg shadow-emerald-600/30 transition-all font-sans disabled:opacity-50"
                      >
                        {mlopsCanaryEvalLoading ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
                        <span>1000 İstek Simüle Et & Değerlendir</span>
                      </button>
                    </div>
                  </div>

                  {/* Canary Evaluation Results */}
                  {mlopsCanaryEvalResult && (
                    <div className="space-y-4 pt-4 border-t border-slate-800">
                      {mlopsCanaryEvalResult.rollback_triggered && (
                        <div className="p-4 rounded-xl bg-rose-950/40 border border-rose-500/50 text-rose-300 text-xs flex items-start space-x-3">
                          <AlertTriangle className="w-5 h-5 text-rose-400 mt-0.5 flex-shrink-0" />
                          <div>
                            <span className="font-bold block text-sm">OTOMATİK ROLLBACK GERÇEKLEŞTİ!</span>
                            <p className="mt-1 text-slate-300 font-sans">{mlopsCanaryEvalResult.rollback_reason}</p>
                            <span className="text-[10px] text-rose-400 font-mono mt-1 block">
                              Canary trafiği anında %0'a indirildi, tüm kullanıcılar güvenli Stable modele yönlendirildi.
                            </span>
                          </div>
                        </div>
                      )}

                      <div className="grid grid-cols-1 md:grid-cols-2 gap-4 font-mono text-xs">
                        {/* Stable Column */}
                        <div className="p-4 rounded-xl bg-slate-950/80 border border-sky-500/30 space-y-2">
                          <span className="font-bold text-sky-400 block">
                            Stable Model: {mlopsCanaryEvalResult.stable_evaluation?.model}
                          </span>
                          <div className="text-slate-400 text-[11px]">
                            Hizmet Verilen İstek: {mlopsCanaryEvalResult.stable_evaluation?.requests_served}
                          </div>
                          <div className="text-emerald-400 font-bold">
                            Hata Oranı: %{mlopsCanaryEvalResult.stable_evaluation?.error_rate_pct}
                          </div>
                          <div className="text-slate-300">
                            P95 Gecikme: {mlopsCanaryEvalResult.stable_evaluation?.latency_p95_ms} ms
                          </div>
                        </div>

                        {/* Canary Column */}
                        <div className="p-4 rounded-xl bg-slate-950/80 border border-emerald-500/30 space-y-2">
                          <span className="font-bold text-emerald-400 block">
                            Canary Model: {mlopsCanaryEvalResult.canary_evaluation?.model}
                          </span>
                          <div className="text-slate-400 text-[11px]">
                            Hizmet Verilen İstek: {mlopsCanaryEvalResult.canary_evaluation?.requests_served}
                          </div>
                          <div className={`font-bold ${mlopsCanaryEvalResult.canary_evaluation?.error_rate_pct > 2.0 ? 'text-rose-400' : 'text-emerald-400'}`}>
                            Hata Oranı: %{mlopsCanaryEvalResult.canary_evaluation?.error_rate_pct}
                          </div>
                          <div className={`font-bold ${mlopsCanaryEvalResult.canary_evaluation?.latency_p95_ms > 30.0 ? 'text-rose-400' : 'text-slate-300'}`}>
                            P95 Gecikme: {mlopsCanaryEvalResult.canary_evaluation?.latency_p95_ms} ms
                          </div>
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* ================================================================= */}
            {/* SUBTAB 3: DRIFT OBSERVABILITY & RETRAINING                       */}
            {/* ================================================================= */}
            {mlopsSubTab === 'drift' && (
              <div className="space-y-6">
                <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    <div>
                      <h3 className="text-base font-semibold text-white flex items-center space-x-2">
                        <Activity className="w-5 h-5 text-amber-400" />
                        <span>Veri & Kavram Kayması (PSI & Drift Observability)</span>
                      </h3>
                      <p className="text-xs text-slate-400 mt-1">
                        Canlı inference trafiğinin token uzunluğu ve konu dağılımını eğitim temel çizgisi (baseline) ile karşılaştırır.
                      </p>
                    </div>

                    <div className="flex items-center space-x-2 font-mono text-xs">
                      <select
                        value={mlopsDriftScenario}
                        onChange={(e) => {
                          setMlopsDriftScenario(e.target.value);
                          analyzeMlopsDrift(e.target.value);
                        }}
                        className="p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-white focus:outline-none"
                      >
                        <option value="no_drift">Senaryo 1: Kararlı Trafik (No Drift)</option>
                        <option value="moderate_drift">Senaryo 2: Orta Düzey Sapma (Moderate Drift)</option>
                        <option value="severe_drift">Senaryo 3: Kritik Veri Kayması (Severe Drift)</option>
                      </select>
                    </div>
                  </div>

                  {/* Drift Analysis Output */}
                  {mlopsDriftResult && (
                    <div className="space-y-4 pt-2 font-mono text-xs">
                      {/* PSI Score Hero */}
                      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                        <div className="p-4 rounded-xl bg-slate-950/80 border border-slate-800 text-center">
                          <span className="text-[10px] text-slate-400 block">Population Stability Index (PSI):</span>
                          <span className={`text-2xl font-bold ${
                            mlopsDriftResult.drift_severity === 'STABLE'
                              ? 'text-emerald-400'
                              : mlopsDriftResult.drift_severity === 'MODERATE_DRIFT'
                              ? 'text-amber-400'
                              : 'text-rose-400'
                          }`}>
                            {mlopsDriftResult.population_stability_index_psi}
                          </span>
                        </div>
                        <div className="p-4 rounded-xl bg-slate-950/80 border border-slate-800 text-center">
                          <span className="text-[10px] text-slate-400 block">Kavram Kayması (Perplexity Artışı):</span>
                          <span className="text-2xl font-bold text-amber-400">
                            +{mlopsDriftResult.concept_drift_metrics?.perplexity_degradation_pct}%
                          </span>
                        </div>
                        <div className="p-4 rounded-xl bg-slate-950/80 border border-slate-800 text-center">
                          <span className="text-[10px] text-slate-400 block">Sapma Şiddeti:</span>
                          <span className={`text-lg font-bold ${
                            mlopsDriftResult.drift_severity === 'STABLE'
                              ? 'text-emerald-400'
                              : mlopsDriftResult.drift_severity === 'MODERATE_DRIFT'
                              ? 'text-amber-400'
                              : 'text-rose-400'
                          }`}>
                            {mlopsDriftResult.drift_severity}
                          </span>
                        </div>
                      </div>

                      <div className="p-3.5 rounded-xl bg-slate-900 border border-slate-800 text-slate-300 font-sans">
                        ✦ {mlopsDriftResult.interpretation}
                      </div>

                      {/* Automated Retraining Trigger Alert */}
                      {mlopsDriftResult.trigger_retraining && (
                        <div className="p-4 rounded-xl bg-emerald-950/30 border border-emerald-500/50 text-emerald-300 space-y-2">
                          <div className="flex items-center space-x-2 font-bold text-sm">
                            <Sparkles className="w-5 h-5 text-emerald-400" />
                            <span>OTOMATİK YENİDEN EĞİTİM (RETRAINING) İŞİ BAŞLATILDI</span>
                          </div>
                          <div className="text-[11px] font-mono text-slate-300 space-y-1">
                            <div>İş Kimliği: {mlopsDriftResult.automated_retraining_job?.job_id}</div>
                            <div>Boru Hattı: {mlopsDriftResult.automated_retraining_job?.pipeline}</div>
                            <div>Hedef Veri Havuzu: {mlopsDriftResult.automated_retraining_job?.target_dataset}</div>
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* ================================================================= */}
            {/* SUBTAB 4: EXPERIMENT TRACKING & REPRODUCIBILITY (BÖLÜM 43, 44)   */}
            {/* ================================================================= */}
            {mlopsSubTab === 'experiments' && (
              <div className="space-y-6">
                <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                  <div className="flex items-center justify-between">
                    <div>
                      <h3 className="text-base font-semibold text-white flex items-center space-x-2">
                        <BarChart3 className="w-5 h-5 text-purple-400" />
                        <span>Deney Takibi & Tekrarlanabilirlik Manifestosu (Bölüm 43 & 44)</span>
                      </h3>
                      <p className="text-xs text-slate-400 mt-1">
                        Tüm eğitim ve adaptasyon denemeleri (Seed, Donanım, Dataset Hash, Git Commit) ile kayıt altına alınır ve karşılaştırılabilir.
                      </p>
                    </div>

                    <button
                      onClick={loadMlopsExperiments}
                      className="px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-xs text-slate-300 hover:text-white flex items-center space-x-1"
                    >
                      <RefreshCw className="w-3.5 h-3.5" />
                      <span>Yenile</span>
                    </button>
                  </div>

                  {/* Experiments List */}
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs font-mono">
                      <thead className="bg-slate-950/60 text-slate-400 uppercase text-[10px] tracking-wider border-b border-slate-800">
                        <tr>
                          <th className="p-3">Deney Kimliği & Adı</th>
                          <th className="p-3">Durum</th>
                          <th className="p-3">Rastgele Tohum (Seed)</th>
                          <th className="p-3">Donanım</th>
                          <th className="p-3">Perplexity</th>
                          <th className="p-3">Eval Loss</th>
                          <th className="p-3">Süre</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/60">
                        {mlopsExperiments?.map((exp: any) => (
                          <tr key={exp.experiment_id} className="hover:bg-slate-900/40 transition-colors">
                            <td className="p-3 font-semibold text-white">
                              <div>{exp.name}</div>
                              <div className="text-[10px] text-purple-400">{exp.experiment_id}</div>
                            </td>
                            <td className="p-3">
                              <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">
                                {exp.status}
                              </span>
                            </td>
                            <td className="p-3 text-cyan-300">seed={exp.reproducibility?.random_seed}</td>
                            <td className="p-3 text-slate-300">{exp.reproducibility?.device}</td>
                            <td className="p-3 text-emerald-400 font-bold">{exp.final_metrics?.perplexity}</td>
                            <td className="p-3 text-slate-300">{exp.final_metrics?.eval_loss}</td>
                            <td className="p-3 text-slate-400">{exp.final_metrics?.total_duration_sec}s</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  {/* Experiment Side-by-Side Comparison */}
                  <div className="pt-4 border-t border-slate-800 space-y-4">
                    <h4 className="text-sm font-semibold text-white flex items-center space-x-2">
                      <Split className="w-4 h-4 text-purple-400" />
                      <span>İki Deneyi Yan Yana Karşılaştır (A/B Comparison)</span>
                    </h4>

                    <div className="grid grid-cols-1 sm:grid-cols-12 gap-3 items-center font-mono text-xs">
                      <div className="sm:col-span-5">
                        <label className="text-slate-400 block mb-1">Deney A (Referans):</label>
                        <select
                          value={mlopsCompareExpA}
                          onChange={(e) => setMlopsCompareExpA(e.target.value)}
                          className="w-full p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-white focus:outline-none"
                        >
                          {mlopsExperiments?.map((e: any) => (
                            <option key={e.experiment_id} value={e.experiment_id}>
                              {e.experiment_id}: {e.name}
                            </option>
                          ))}
                        </select>
                      </div>

                      <div className="sm:col-span-5">
                        <label className="text-slate-400 block mb-1">Deney B (Aday):</label>
                        <select
                          value={mlopsCompareExpB}
                          onChange={(e) => setMlopsCompareExpB(e.target.value)}
                          className="w-full p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-white focus:outline-none"
                        >
                          {mlopsExperiments?.map((e: any) => (
                            <option key={e.experiment_id} value={e.experiment_id}>
                              {e.experiment_id}: {e.name}
                            </option>
                          ))}
                        </select>
                      </div>

                      <div className="sm:col-span-2 pt-4 sm:pt-5">
                        <button
                          id="btn-mlops-exp-compare"
                          onClick={() => compareMlopsExperiments(mlopsCompareExpA, mlopsCompareExpB)}
                          disabled={mlopsCompareLoading}
                          className="w-full py-2.5 rounded-xl bg-purple-600 hover:bg-purple-500 text-white font-medium text-xs flex items-center justify-center space-x-1 shadow-lg shadow-purple-600/30 transition-all font-sans disabled:opacity-50"
                        >
                          {mlopsCompareLoading ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
                          <span>Kıyasla</span>
                        </button>
                      </div>
                    </div>

                    {/* Comparison Delta View */}
                    {mlopsCompareResult && mlopsCompareResult.comparison_summary && (
                      <div className="p-4 rounded-xl bg-slate-950/80 border border-purple-500/30 space-y-3 font-mono text-xs">
                        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-center">
                          <div className="p-3 rounded-lg bg-slate-900">
                            <span className="text-[10px] text-slate-400 block">Deney A (Perplexity):</span>
                            <span className="text-lg font-bold text-sky-400">{mlopsCompareResult.experiment_a?.perplexity}</span>
                          </div>
                          <div className="p-3 rounded-lg bg-slate-900">
                            <span className="text-[10px] text-slate-400 block">Deney B (Perplexity):</span>
                            <span className="text-lg font-bold text-emerald-400">{mlopsCompareResult.experiment_b?.perplexity}</span>
                          </div>
                          <div className="p-3 rounded-lg bg-slate-900">
                            <span className="text-[10px] text-slate-400 block">Göreceli İyileşme:</span>
                            <span className="text-lg font-bold text-purple-400">
                              %{mlopsCompareResult.comparison_summary?.relative_improvement_pct}
                            </span>
                          </div>
                        </div>

                        <div className="p-3 rounded-lg bg-slate-900 text-slate-300 font-sans text-xs">
                          ✦ {mlopsCompareResult.comparison_summary?.pedagogical_insight}
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              </div>
            )}

            {/* ================================================================= */}
            {/* SUBTAB 5: DATASET REGISTRY & ASYNC JOBS (BÖLÜM 46, 50)            */}
            {/* ================================================================= */}
            {mlopsSubTab === 'datasets' && (
              <div className="space-y-6">
                {/* Dataset Registry */}
                <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                  <div className="flex items-center justify-between">
                    <div>
                      <h3 className="text-base font-semibold text-white flex items-center space-x-2">
                        <HardDrive className="w-5 h-5 text-cyan-400" />
                        <span>Veri Kümesi Havuzu (Dataset Registry & SemVer - Bölüm 46)</span>
                      </h3>
                      <p className="text-xs text-slate-400 mt-1">
                        Veri kümeleri SemVer formatında versiyonlanır; PII temizleme, lisans ve eğitim kullanım izinleri takip edilir.
                      </p>
                    </div>

                    <button
                      onClick={loadMlopsDatasets}
                      className="px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-xs text-slate-300 hover:text-white flex items-center space-x-1"
                    >
                      <RefreshCw className="w-3.5 h-3.5" />
                      <span>Yenile</span>
                    </button>
                  </div>

                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs font-mono">
                      <thead className="bg-slate-950/60 text-slate-400 uppercase text-[10px] tracking-wider border-b border-slate-800">
                        <tr>
                          <th className="p-3">Veri Kümesi & Sürüm</th>
                          <th className="p-3">Örnek Sayısı</th>
                          <th className="p-3">Token Boyutu</th>
                          <th className="p-3">Gizlilik Kapsamı</th>
                          <th className="p-3">Lisans</th>
                          <th className="p-3">PII Koruması</th>
                          <th className="p-3">SHA-256 İmzası</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/60">
                        {mlopsDatasetsList?.map((ds: any) => (
                          <tr key={ds.dataset_id} className="hover:bg-slate-900/40 transition-colors">
                            <td className="p-3 font-semibold text-white">
                              <div>{ds.name}</div>
                              <div className="text-[10px] text-cyan-400 font-bold">v{ds.version}</div>
                            </td>
                            <td className="p-3 text-slate-300">{ds.samples_count?.toLocaleString()}</td>
                            <td className="p-3 text-emerald-400 font-bold">{ds.total_tokens_m}M token</td>
                            <td className="p-3">
                              <span className={`px-2 py-0.5 rounded text-[10px] font-bold ${
                                ds.privacy_scope === 'PUBLIC'
                                  ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                                  : 'bg-purple-500/20 text-purple-300 border border-purple-500/30'
                              }`}>
                                {ds.privacy_scope}
                              </span>
                            </td>
                            <td className="p-3 text-slate-400">{ds.license}</td>
                            <td className="p-3 text-emerald-400">
                              {ds.pii_redacted ? '✓ Temizlendi' : '✗ Ham'}
                            </td>
                            <td className="p-3 text-[10px] text-slate-500">
                              {ds.sha256?.substring(0, 16)}...
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* Async Job / Worker Layer (Bölüm 50.1) */}
                <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                  <div className="flex items-center justify-between">
                    <div>
                      <h3 className="text-base font-semibold text-white flex items-center space-x-2">
                        <Server className="w-5 h-5 text-indigo-400" />
                        <span>Asenkron İş & Çalışan Katmanı (Job / Worker Layer - Bölüm 50.1)</span>
                      </h3>
                      <p className="text-xs text-slate-400 mt-1">
                        Uzun süren içe aktarım, tokenizasyon ve eğitim işleri API çağrısından ayrılarak arka plan kuyruğunda yürütülür.
                      </p>
                    </div>

                    <button
                      onClick={loadMlopsJobs}
                      className="px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-xs text-slate-300 hover:text-white flex items-center space-x-1"
                    >
                      <RefreshCw className="w-3.5 h-3.5" />
                      <span>Kuyruğu Yenile</span>
                    </button>
                  </div>

                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs font-mono">
                      <thead className="bg-slate-950/60 text-slate-400 uppercase text-[10px] tracking-wider border-b border-slate-800">
                        <tr>
                          <th className="p-3">İş Kimliği & Adı</th>
                          <th className="p-3">Tür</th>
                          <th className="p-3">Durum</th>
                          <th className="p-3">İlerleme</th>
                          <th className="p-3">Geçen Süre</th>
                          <th className="p-3">Son Günlük (Log)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/60">
                        {mlopsJobsList?.map((job: any) => (
                          <tr key={job.job_id} className="hover:bg-slate-900/40 transition-colors">
                            <td className="p-3 font-semibold text-white">
                              <div>{job.name}</div>
                              <div className="text-[10px] text-slate-500 font-normal">{job.job_id}</div>
                            </td>
                            <td className="p-3 text-cyan-300">{job.job_type}</td>
                            <td className="p-3">
                              <span className={`px-2 py-0.5 rounded text-[10px] font-bold ${
                                job.status === 'COMPLETED'
                                  ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                                  : job.status === 'RUNNING'
                                  ? 'bg-amber-500/20 text-amber-300 border border-amber-500/30 animate-pulse'
                                  : 'bg-slate-800 text-slate-400'
                              }`}>
                                {job.status}
                              </span>
                            </td>
                            <td className="p-3">
                              <div className="w-24 bg-slate-800 rounded-full h-1.5 overflow-hidden">
                                <div
                                  className="bg-indigo-500 h-1.5 rounded-full"
                                  style={{ width: `${job.progress_pct}%` }}
                                />
                              </div>
                              <span className="text-[10px] text-slate-400 mt-0.5 block">%{job.progress_pct}</span>
                            </td>
                            <td className="p-3 text-slate-300">{job.duration_sec}s</td>
                            <td className="p-3 text-[11px] text-slate-400">
                              {job.logs?.[job.logs.length - 1] || '-'}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            )}
          </div>
  );
}
