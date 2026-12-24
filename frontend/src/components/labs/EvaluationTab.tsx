'use client';

import React from 'react';
import {
  AlertTriangle,
  BarChart3,
  Bot,
  Box,
  Check,
  CheckCircle2,
  Eye,
  Gauge,
  Info,
  Lightbulb,
  RefreshCw,
  Scissors,
  Sparkles,
  Split,
  Table,
  TrendingUp
} from 'lucide-react';

export function EvaluationTab({ ctx }: { ctx: any }) {
  const {
    customEvalLoading,
    customEvalResult,
    customPredInput,
    customTgtInput,
    evalModelChoice,
    evalSuiteLoading,
    evalSuiteResults,
    evalUseRealModel,
    evaluationSubTab,
    modelCompareData,
    precision,
    runCustomEvaluation,
    runEvaluationSuite,
    runModelComparison,
    selectedEvalDataset,
    selectedSampleIdx,
    setCustomPredInput,
    setCustomTgtInput,
    setEvalModelChoice,
    setEvalUseRealModel,
    setEvaluationSubTab,
    setSelectedEvalDataset,
    setSelectedSampleIdx,
  } = ctx;

  return (
          <div className="space-y-6">
            {/* Header Pedagogical Banner */}
            <div className="p-6 rounded-2xl bg-gradient-to-r from-emerald-950/40 via-slate-900 to-indigo-950/40 border border-emerald-500/30 glass-panel shadow-2xl relative overflow-hidden">
              <div className="absolute top-0 right-0 w-96 h-96 bg-emerald-500/5 rounded-full blur-3xl pointer-events-none" />
              <div className="relative z-10 flex flex-col md:flex-row md:items-center justify-between gap-4">
                <div className="space-y-2">
                  <div className="flex items-center space-x-3">
                    <div className="p-2.5 rounded-xl bg-emerald-500/20 text-emerald-400 border border-emerald-500/30 shadow-lg shadow-emerald-500/10">
                      <CheckCircle2 className="w-7 h-7" />
                    </div>
                    <div>
                      <div className="flex items-center space-x-2">
                        <h2 className="text-2xl font-bold text-white tracking-tight">Faz 9: Evaluation Lab & Model Comparison</h2>
                        <span className="text-xs px-2.5 py-0.5 rounded-full bg-emerald-500/20 text-emerald-300 font-mono border border-emerald-500/30 font-semibold">
                          Bölüm 31 & 32 • Production Ready
                        </span>
                      </div>
                      <p className="text-sm text-slate-400">
                        Model Çıktı Doğrulaması • Exact Match, Token F1, Perplexity, ROUGE-1/2, Jaccard & Bölüm 32 Pareto Frontier Ölçeklenme Analizi
                      </p>
                    </div>
                  </div>
                </div>

                <div className="flex items-center space-x-3">
                  <div className="px-4 py-2 rounded-xl bg-slate-900/80 border border-slate-800 text-right">
                    <div className="text-[10px] text-slate-500 font-mono uppercase tracking-wider">Metrik Motoru</div>
                    <div className="text-sm font-bold text-emerald-400 font-mono">Normalized & N-Gram</div>
                  </div>
                  <div className="px-4 py-2 rounded-xl bg-slate-900/80 border border-slate-800 text-right">
                    <div className="text-[10px] text-slate-500 font-mono uppercase tracking-wider">Benchmark Verileri</div>
                    <div className="text-sm font-bold text-indigo-400 font-mono">5 JSONL Seti</div>
                  </div>
                </div>
              </div>

              {/* Pedagogy Architecture Cards */}
              <div className="mt-6 grid grid-cols-1 md:grid-cols-5 gap-3 pt-4 border-t border-slate-800/80">
                <div className="p-3 rounded-xl bg-slate-900/60 border border-slate-800">
                  <div className="text-[10px] font-bold text-emerald-400 uppercase tracking-wider mb-1">1. Ne Yapıyoruz?</div>
                  <p className="text-xs text-slate-300 leading-relaxed">
                    Eğitilen modellerin metin üretim başarısını deterministik (EM, F1, ROUGE) ve bilgi teorisi ($PPL$) ile ölçüyoruz.
                  </p>
                </div>
                <div className="p-3 rounded-xl bg-slate-900/60 border border-slate-800">
                  <div className="text-[10px] font-bold text-cyan-400 uppercase tracking-wider mb-1">2. Neden Yapıyoruz?</div>
                  <p className="text-xs text-slate-300 leading-relaxed">
                    Sadece Loss modelin semantik kalitesini açıklayamaz. Halüsinasyon, kelime fazlalığı ve eksik bilgi metriklerle tespit edilir.
                  </p>
                </div>
                <div className="p-3 rounded-xl bg-slate-900/60 border border-slate-800">
                  <div className="text-[10px] font-bold text-purple-400 uppercase tracking-wider mb-1">3. Matematiksel Teori</div>
                  <p className="text-xs text-slate-300 leading-relaxed font-mono">
                    EM, F1 = 2·(P·R)/(P+R), PPL = exp(L_ce), ROUGE N-gram Overlap.
                  </p>
                </div>
                <div className="p-3 rounded-xl bg-slate-900/60 border border-slate-800">
                  <div className="text-[10px] font-bold text-amber-400 uppercase tracking-wider mb-1">4. Kod Mimarisi</div>
                  <p className="text-xs text-slate-300 leading-relaxed">
                    <code className="text-amber-300">src/evaluation/metrics.py</code>, <code className="text-amber-300">evaluator.py</code>, <code className="text-amber-300">comparator.py</code>.
                  </p>
                </div>
                <div className="p-3 rounded-xl bg-slate-900/60 border border-slate-800">
                  <div className="text-[10px] font-bold text-rose-400 uppercase tracking-wider mb-1">5. Pareto Frontier</div>
                  <p className="text-xs text-slate-300 leading-relaxed">
                    MiniGPT-20M vs 50M vs 100M: Boyut, Hız (Tokens/sec), VRAM ve F1 skoru arasındaki ödünleşim (trade-off) analizi.
                  </p>
                </div>
              </div>
            </div>

            {/* Sub-tab Navigation */}
            <div className="flex flex-wrap items-center gap-2 p-1.5 rounded-xl bg-slate-900/80 border border-slate-800">
              <button
                id="tab-btn-eval-suite"
                onClick={() => setEvaluationSubTab('benchmark_suite')}
                className={`flex items-center space-x-2 px-4 py-2 rounded-lg text-sm font-semibold transition-all ${
                  evaluationSubTab === 'benchmark_suite'
                    ? 'bg-emerald-600 text-white shadow-lg shadow-emerald-600/30'
                    : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
                }`}
              >
                <Gauge className="w-4 h-4" />
                <span>1. Benchmark Değerlendirme Paketi</span>
                <span className="text-[10px] px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300 font-mono">5 Set</span>
              </button>
              <button
                id="tab-btn-eval-custom"
                onClick={() => setEvaluationSubTab('custom_eval')}
                className={`flex items-center space-x-2 px-4 py-2 rounded-lg text-sm font-semibold transition-all ${
                  evaluationSubTab === 'custom_eval'
                    ? 'bg-emerald-600 text-white shadow-lg shadow-emerald-600/30'
                    : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
                }`}
              >
                <Scissors className="w-4 h-4" />
                <span>2. İnteraktif Token Diff & Metrik Analizörü</span>
                <span className="text-[10px] px-1.5 py-0.5 rounded bg-cyan-500/20 text-cyan-300 font-mono">Token Level</span>
              </button>
              <button
                id="tab-btn-eval-compare"
                onClick={() => {
                  setEvaluationSubTab('model_comparison');
                  if (!modelCompareData) runModelComparison();
                }}
                className={`flex items-center space-x-2 px-4 py-2 rounded-lg text-sm font-semibold transition-all ${
                  evaluationSubTab === 'model_comparison'
                    ? 'bg-emerald-600 text-white shadow-lg shadow-emerald-600/30'
                    : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
                }`}
              >
                <BarChart3 className="w-4 h-4" />
                <span>3. Bölüm 32: Model Karşılaştırma & Pareto Analizi</span>
                <span className="text-[10px] px-1.5 py-0.5 rounded bg-purple-500/20 text-purple-300 font-mono">Section 32</span>
              </button>
            </div>

            {/* ========================================================
                SUBTAB 1: BENCHMARK EVALUATION SUITE
                ======================================================== */}
            {evaluationSubTab === 'benchmark_suite' && (
              <div className="space-y-6">
                {/* Control Bar */}
                <div className="p-5 rounded-2xl bg-slate-900/60 border border-slate-800 glass-panel space-y-4">
                  <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
                    <div className="flex flex-wrap items-center gap-3">
                      <div>
                        <label className="text-[11px] font-mono text-slate-400 block mb-1">BENCHMARK DATASET</label>
                        <select
                          id="select-eval-dataset"
                          value={selectedEvalDataset}
                          onChange={(e) => {
                            setSelectedEvalDataset(e.target.value);
                            runEvaluationSuite(e.target.value);
                          }}
                          className="px-3.5 py-2 rounded-xl bg-slate-950 border border-slate-700 text-sm text-white focus:outline-none focus:border-emerald-500 font-medium"
                        >
                          <option value="qa">Soru - Cevap (qa.jsonl)</option>
                          <option value="language_modeling">Dil Modelleme (language_modeling.jsonl)</option>
                          <option value="document_analysis">Doküman Analizi (document_analysis.jsonl)</option>
                          <option value="table_reasoning">Tablo & Mantık (table_reasoning.jsonl)</option>
                          <option value="domain_tasks">Alan Görevleri (domain_tasks.jsonl)</option>
                        </select>
                      </div>

                      <div>
                        <label className="text-[11px] font-mono text-slate-400 block mb-1">HEDEF MODEL</label>
                        <select
                          id="select-eval-model"
                          value={evalModelChoice}
                          onChange={(e) => {
                            setEvalModelChoice(e.target.value);
                            runEvaluationSuite(selectedEvalDataset, evalUseRealModel, e.target.value);
                          }}
                          className="px-3.5 py-2 rounded-xl bg-slate-950 border border-slate-700 text-sm text-white focus:outline-none focus:border-emerald-500 font-medium"
                        >
                          <option value="MiniGPT-20M">MiniGPT-20M (Default Baseline)</option>
                          <option value="MiniGPT-50M">MiniGPT-50M (Medium Tier)</option>
                          <option value="MiniGPT-100M">MiniGPT-100M (Large Tier)</option>
                        </select>
                      </div>

                      <div>
                        <label className="text-[11px] font-mono text-slate-400 block mb-1">İNFERANS TÜRÜ</label>
                        <button
                          onClick={() => {
                            const next = !evalUseRealModel;
                            setEvalUseRealModel(next);
                            runEvaluationSuite(selectedEvalDataset, next, evalModelChoice);
                          }}
                          className={`px-3.5 py-2 rounded-xl border text-xs font-semibold transition-all ${
                            evalUseRealModel
                              ? 'bg-purple-600/30 border-purple-500 text-purple-300'
                              : 'bg-slate-950 border-slate-700 text-slate-300 hover:border-slate-600'
                          }`}
                        >
                          {evalUseRealModel ? '⚡ Aktif PyTorch Model (Gerçek Ağırlıklar)' : '🔬 Benchmark Simülatör (Hızlı Doğrulama)'}
                        </button>
                      </div>
                    </div>

                    <button
                      id="btn-run-evaluation"
                      onClick={() => runEvaluationSuite()}
                      disabled={evalSuiteLoading}
                      className="px-5 py-2.5 rounded-xl bg-gradient-to-r from-emerald-600 to-teal-600 hover:from-emerald-500 hover:to-teal-500 text-white font-bold text-sm shadow-lg shadow-emerald-600/30 flex items-center justify-center space-x-2 transition-all disabled:opacity-50"
                    >
                      <RefreshCw className={`w-4 h-4 ${evalSuiteLoading ? 'animate-spin' : ''}`} />
                      <span>{evalSuiteLoading ? 'Değerlendiriliyor...' : 'Benchmark Değerlendirmesini Çalıştır'}</span>
                    </button>
                  </div>
                </div>

                {/* Metrics Gauges Grid */}
                {evalSuiteResults && (
                  <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3">
                    <div className="p-4 rounded-xl bg-slate-900/60 border border-emerald-500/30 glass-panel text-center relative overflow-hidden">
                      <div className="text-[11px] font-mono text-slate-400 mb-1">EXACT MATCH (EM)</div>
                      <div className="text-2xl font-black text-emerald-400 font-mono">
                        %{evalSuiteResults.metrics.exact_match_pct.toFixed(1)}
                      </div>
                      <div className="text-[10px] text-slate-500 mt-1">Birebir Kelime Uyumu</div>
                    </div>

                    <div className="p-4 rounded-xl bg-slate-900/60 border border-cyan-500/30 glass-panel text-center relative overflow-hidden">
                      <div className="text-[11px] font-mono text-slate-400 mb-1">TOKEN F1 SKORU</div>
                      <div className="text-2xl font-black text-cyan-400 font-mono">
                        %{evalSuiteResults.metrics.avg_f1_score.toFixed(1)}
                      </div>
                      <div className="text-[10px] text-slate-500 mt-1">Harmonik P & R Ortalaması</div>
                    </div>

                    <div className="p-4 rounded-xl bg-slate-900/60 border border-purple-500/30 glass-panel text-center relative overflow-hidden">
                      <div className="text-[11px] font-mono text-slate-400 mb-1">PERPLEXITY (PPL)</div>
                      <div className="text-2xl font-black text-purple-300 font-mono">
                        {evalSuiteResults.metrics.perplexity.toFixed(2)}
                      </div>
                      <div className="text-[10px] text-slate-500 mt-1">exp(Cross-Entropy Loss)</div>
                    </div>

                    <div className="p-4 rounded-xl bg-slate-900/60 border border-amber-500/30 glass-panel text-center relative overflow-hidden">
                      <div className="text-[11px] font-mono text-slate-400 mb-1">ROUGE-1</div>
                      <div className="text-2xl font-black text-amber-400 font-mono">
                        %{evalSuiteResults.metrics.avg_rouge_1.toFixed(1)}
                      </div>
                      <div className="text-[10px] text-slate-500 mt-1">Unigram Örtüşmesi</div>
                    </div>

                    <div className="p-4 rounded-xl bg-slate-900/60 border border-indigo-500/30 glass-panel text-center relative overflow-hidden">
                      <div className="text-[11px] font-mono text-slate-400 mb-1">ROUGE-2</div>
                      <div className="text-2xl font-black text-indigo-300 font-mono">
                        %{evalSuiteResults.metrics.avg_rouge_2.toFixed(1)}
                      </div>
                      <div className="text-[10px] text-slate-500 mt-1">Bigram Örtüşmesi</div>
                    </div>

                    <div className="p-4 rounded-xl bg-slate-900/60 border border-rose-500/30 glass-panel text-center relative overflow-hidden">
                      <div className="text-[11px] font-mono text-slate-400 mb-1">JACCARD / TOP-1</div>
                      <div className="text-2xl font-black text-rose-300 font-mono">
                        %{evalSuiteResults.metrics.avg_jaccard.toFixed(1)}
                      </div>
                      <div className="text-[10px] text-slate-500 mt-1">Küme Kesişim / Birleşim</div>
                    </div>
                  </div>
                )}

                {/* Samples Split View */}
                {evalSuiteResults && evalSuiteResults.samples && (
                  <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                    {/* Left Sample List */}
                    <div className="lg:col-span-5 space-y-2">
                      <div className="text-xs font-mono text-slate-400 uppercase tracking-wider px-1 flex justify-between">
                        <span>DEĞERLENDİRİLEN ÖRNEKLER ({evalSuiteResults.samples.length})</span>
                        <span className="text-emerald-400">Model: {evalSuiteResults.model}</span>
                      </div>
                      <div className="space-y-2 max-h-[520px] overflow-y-auto pr-1">
                        {evalSuiteResults.samples.map((s: any, idx: number) => {
                          const isSelected = selectedSampleIdx === idx;
                          return (
                            <div
                              key={s.id || idx}
                              onClick={() => setSelectedSampleIdx(idx)}
                              className={`p-3.5 rounded-xl border transition-all cursor-pointer ${
                                isSelected
                                  ? 'bg-emerald-950/40 border-emerald-500/60 shadow-md shadow-emerald-950/50'
                                  : 'bg-slate-900/40 border-slate-800/80 hover:bg-slate-800/40 hover:border-slate-700'
                              }`}
                            >
                              <div className="flex items-center justify-between mb-1.5">
                                <span className="text-xs font-mono font-bold text-slate-300">Örnek #{s.id || idx + 1}</span>
                                <div className="flex items-center space-x-1.5">
                                  <span className={`text-[10px] font-mono px-2 py-0.5 rounded ${
                                    s.exact_match > 0
                                      ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                                      : 'bg-slate-800 text-slate-400'
                                  }`}>
                                    EM: {s.exact_match > 0 ? '1' : '0'}
                                  </span>
                                  <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-cyan-500/20 text-cyan-300 border border-cyan-500/30 font-bold">
                                    F1: {(s.f1 * 100).toFixed(0)}%
                                  </span>
                                </div>
                              </div>
                              <p className="text-xs text-slate-300 font-medium line-clamp-2">
                                {s.prompt}
                              </p>
                            </div>
                          );
                        })}
                      </div>
                    </div>

                    {/* Right Sample Inspector Detail */}
                    <div className="lg:col-span-7">
                      {evalSuiteResults.samples[selectedSampleIdx] ? (
                        <div className="p-6 rounded-2xl bg-slate-900/60 border border-slate-800 glass-panel space-y-5">
                          <div className="flex items-center justify-between pb-3 border-b border-slate-800">
                            <div className="flex items-center space-x-2">
                              <Sparkles className="w-4 h-4 text-emerald-400" />
                              <span className="text-sm font-bold text-white">
                                Örnek Detay İncelemesi #{evalSuiteResults.samples[selectedSampleIdx].id || selectedSampleIdx + 1}
                              </span>
                            </div>
                            <div className="flex items-center space-x-2">
                              <span className="text-xs font-mono px-2 py-0.5 rounded bg-slate-800 text-slate-300">
                                Veri Seti: {evalSuiteResults.dataset}
                              </span>
                            </div>
                          </div>

                          {/* Soru / Prompt */}
                          <div className="space-y-1.5">
                            <label className="text-[11px] font-mono text-slate-400 uppercase">Girdi / Prompt:</label>
                            <div className="p-3.5 rounded-xl bg-slate-950 border border-slate-800 text-sm text-slate-200">
                              {evalSuiteResults.samples[selectedSampleIdx].prompt}
                            </div>
                          </div>

                          {/* Hedef (Ground Truth) */}
                          <div className="space-y-1.5">
                            <label className="text-[11px] font-mono text-emerald-400 uppercase flex items-center space-x-1">
                              <Check className="w-3 h-3" />
                              <span>Beklenen Çıktı (Ground Truth / Reference):</span>
                            </label>
                            <div className="p-3.5 rounded-xl bg-emerald-950/20 border border-emerald-500/30 text-sm text-emerald-200">
                              {evalSuiteResults.samples[selectedSampleIdx].target}
                            </div>
                          </div>

                          {/* Model Tahmini */}
                          <div className="space-y-1.5">
                            <label className="text-[11px] font-mono text-cyan-400 uppercase flex items-center space-x-1">
                              <Bot className="w-3 h-3" />
                              <span>Model Üretimi (Prediction):</span>
                            </label>
                            <div className="p-3.5 rounded-xl bg-cyan-950/20 border border-cyan-500/30 text-sm text-cyan-200">
                              {evalSuiteResults.samples[selectedSampleIdx].prediction}
                            </div>
                          </div>

                          {/* Örnek Skorları */}
                          <div className="pt-3 border-t border-slate-800">
                            <div className="text-[11px] font-mono text-slate-400 uppercase mb-2">Bu Örneğe Ait Metrikler</div>
                            <div className="grid grid-cols-5 gap-2">
                              <div className="p-2.5 rounded-lg bg-slate-950 border border-slate-800 text-center">
                                <div className="text-[10px] text-slate-500">Exact Match</div>
                                <div className={`text-sm font-mono font-bold ${
                                  evalSuiteResults.samples[selectedSampleIdx].exact_match > 0 ? 'text-emerald-400' : 'text-slate-400'
                                }`}>
                                  {evalSuiteResults.samples[selectedSampleIdx].exact_match > 0 ? 'Evet (1.0)' : 'Hayır (0.0)'}
                                </div>
                              </div>
                              <div className="p-2.5 rounded-lg bg-slate-950 border border-slate-800 text-center">
                                <div className="text-[10px] text-slate-500">Token F1</div>
                                <div className="text-sm font-mono font-bold text-cyan-400">
                                  %{(evalSuiteResults.samples[selectedSampleIdx].f1 * 100).toFixed(1)}
                                </div>
                              </div>
                              <div className="p-2.5 rounded-lg bg-slate-950 border border-slate-800 text-center">
                                <div className="text-[10px] text-slate-500">ROUGE-1</div>
                                <div className="text-sm font-mono font-bold text-amber-400">
                                  %{(evalSuiteResults.samples[selectedSampleIdx].rouge_1 * 100).toFixed(1)}
                                </div>
                              </div>
                              <div className="p-2.5 rounded-lg bg-slate-950 border border-slate-800 text-center">
                                <div className="text-[10px] text-slate-500">ROUGE-2</div>
                                <div className="text-sm font-mono font-bold text-indigo-300">
                                  %{(evalSuiteResults.samples[selectedSampleIdx].rouge_2 * 100).toFixed(1)}
                                </div>
                              </div>
                              <div className="p-2.5 rounded-lg bg-slate-950 border border-slate-800 text-center">
                                <div className="text-[10px] text-slate-500">Jaccard</div>
                                <div className="text-sm font-mono font-bold text-rose-300">
                                  %{(evalSuiteResults.samples[selectedSampleIdx].jaccard * 100).toFixed(1)}
                                </div>
                              </div>
                            </div>
                          </div>
                        </div>
                      ) : (
                        <div className="p-8 text-center text-slate-500 bg-slate-900/40 rounded-xl border border-slate-800">
                          Örnek detayını görmek için sol listeden bir örnek seçiniz.
                        </div>
                      )}
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* ========================================================
                SUBTAB 2: CUSTOM INTERACTIVE TOKEN DIFF EVALUATION
                ======================================================== */}
            {evaluationSubTab === 'custom_eval' && (
              <div className="space-y-6">
                <div className="p-6 rounded-2xl bg-slate-900/60 border border-slate-800 glass-panel space-y-4">
                  <div className="flex items-center justify-between">
                    <div>
                      <h3 className="text-lg font-bold text-white flex items-center space-x-2">
                        <Scissors className="w-5 h-5 text-cyan-400" />
                        <span>İnteraktif Token Seviyesi Diff ve Karşılaştırma Laboratuvarı</span>
                      </h3>
                      <p className="text-xs text-slate-400 mt-0.5">
                        İki metni karşılaştırın: Token ayrıştırması, normalizasyon, eksik ve fazla kelimelerin tespiti ve F1/ROUGE formül hesabı.
                      </p>
                    </div>

                    {/* Preset Buttons */}
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-[11px] font-mono text-slate-500">Hızlı Senaryolar:</span>
                      <button
                        onClick={() => {
                          const p = "Transformer modelleri self-attention mekanizması kullanır.";
                          const t = "Transformer modelleri self-attention mekanizması kullanır.";
                          setCustomPredInput(p);
                          setCustomTgtInput(t);
                          runCustomEvaluation(p, t);
                        }}
                        className="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs font-mono"
                      >
                        Tam Eşleşen
                      </button>
                      <button
                        onClick={() => {
                          const p = "Transformer mimarisi derin öğrenmede çok katmanlı dikkat mekanizması kullanır.";
                          const t = "Transformer mimarisi self-attention dikkat mekanizması kullanır.";
                          setCustomPredInput(p);
                          setCustomTgtInput(t);
                          runCustomEvaluation(p, t);
                        }}
                        className="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs font-mono"
                      >
                        Farklı & Eksik Kelimeler
                      </button>
                      <button
                        onClick={() => {
                          const p = "TRANSFORMER MODELLERI SELF-ATTENTION MEKANIZMASI KULLANIR!";
                          const t = "transformer modelleri self-attention mekanizması kullanır";
                          setCustomPredInput(p);
                          setCustomTgtInput(t);
                          runCustomEvaluation(p, t);
                        }}
                        className="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs font-mono"
                      >
                        Büyük/Küçük & Noktalama
                      </button>
                    </div>
                  </div>

                  {/* Input Fields Grid */}
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-2">
                    <div className="space-y-1.5">
                      <label className="text-xs font-mono text-cyan-400 uppercase font-semibold flex items-center justify-between">
                        <span>Model Tahmini (Prediction Text):</span>
                        <span className="text-slate-500">{customPredInput.length} karakter</span>
                      </label>
                      <textarea
                        id="input-custom-pred"
                        rows={4}
                        value={customPredInput}
                        onChange={(e) => setCustomPredInput(e.target.value)}
                        className="w-full p-3 rounded-xl bg-slate-950 border border-slate-700 text-white font-mono text-xs focus:outline-none focus:border-cyan-500 leading-relaxed"
                        placeholder="Modelin ürettiği metin..."
                      />
                    </div>

                    <div className="space-y-1.5">
                      <label className="text-xs font-mono text-emerald-400 uppercase font-semibold flex items-center justify-between">
                        <span>Beklenen Hedef Metin (Ground Truth / Reference):</span>
                        <span className="text-slate-500">{customTgtInput.length} karakter</span>
                      </label>
                      <textarea
                        id="input-custom-tgt"
                        rows={4}
                        value={customTgtInput}
                        onChange={(e) => setCustomTgtInput(e.target.value)}
                        className="w-full p-3 rounded-xl bg-slate-950 border border-slate-700 text-white font-mono text-xs focus:outline-none focus:border-emerald-500 leading-relaxed"
                        placeholder="Doğru kabul edilen referans metin..."
                      />
                    </div>
                  </div>

                  <div className="flex justify-end pt-2">
                    <button
                      id="btn-calc-custom-eval"
                      onClick={() => runCustomEvaluation()}
                      disabled={customEvalLoading}
                      className="px-6 py-2.5 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white font-bold text-xs shadow-lg shadow-cyan-600/30 flex items-center space-x-2 transition-all disabled:opacity-50"
                    >
                      <RefreshCw className={`w-3.5 h-3.5 ${customEvalLoading ? 'animate-spin' : ''}`} />
                      <span>{customEvalLoading ? 'Hesaplanıyor...' : 'Metrikleri & Token Diff Analizini Hesapla'}</span>
                    </button>
                  </div>
                </div>

                {/* Custom Eval Results */}
                {customEvalResult && (
                  <div className="space-y-6">
                    {/* Metrics Grid */}
                    <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-7 gap-3">
                      <div className="p-3.5 rounded-xl bg-slate-900/60 border border-slate-800 text-center">
                        <div className="text-[10px] font-mono text-slate-400 uppercase">Exact Match</div>
                        <div className={`text-xl font-black font-mono mt-1 ${
                          customEvalResult.exact_match ? 'text-emerald-400' : 'text-slate-400'
                        }`}>
                          {customEvalResult.exact_match ? 'DOĞRU (1)' : 'YANLIŞ (0)'}
                        </div>
                      </div>

                      <div className="p-3.5 rounded-xl bg-slate-900/60 border border-slate-800 text-center">
                        <div className="text-[10px] font-mono text-slate-400 uppercase">Precision (Hassasiyet)</div>
                        <div className="text-xl font-black font-mono text-cyan-400 mt-1">
                          %{(customEvalResult.precision * 100).toFixed(1)}
                        </div>
                      </div>

                      <div className="p-3.5 rounded-xl bg-slate-900/60 border border-slate-800 text-center">
                        <div className="text-[10px] font-mono text-slate-400 uppercase">Recall (Duyarlılık)</div>
                        <div className="text-xl font-black font-mono text-indigo-400 mt-1">
                          %{(customEvalResult.recall * 100).toFixed(1)}
                        </div>
                      </div>

                      <div className="p-3.5 rounded-xl bg-slate-900/60 border border-slate-800 text-center">
                        <div className="text-[10px] font-mono text-slate-400 uppercase">Token F1 Skoru</div>
                        <div className="text-xl font-black font-mono text-emerald-400 mt-1">
                          %{(customEvalResult.f1_score * 100).toFixed(1)}
                        </div>
                      </div>

                      <div className="p-3.5 rounded-xl bg-slate-900/60 border border-slate-800 text-center">
                        <div className="text-[10px] font-mono text-slate-400 uppercase">ROUGE-1</div>
                        <div className="text-xl font-black font-mono text-amber-400 mt-1">
                          %{(customEvalResult.rouge_1 * 100).toFixed(1)}
                        </div>
                      </div>

                      <div className="p-3.5 rounded-xl bg-slate-900/60 border border-slate-800 text-center">
                        <div className="text-[10px] font-mono text-slate-400 uppercase">ROUGE-2</div>
                        <div className="text-xl font-black font-mono text-purple-300 mt-1">
                          %{(customEvalResult.rouge_2 * 100).toFixed(1)}
                        </div>
                      </div>

                      <div className="p-3.5 rounded-xl bg-slate-900/60 border border-slate-800 text-center">
                        <div className="text-[10px] font-mono text-slate-400 uppercase">Jaccard Sim</div>
                        <div className="text-xl font-black font-mono text-rose-300 mt-1">
                          %{(customEvalResult.jaccard_similarity * 100).toFixed(1)}
                        </div>
                      </div>
                    </div>

                    {/* Token Diff Visualizer */}
                    <div className="p-6 rounded-2xl bg-slate-900/60 border border-slate-800 glass-panel space-y-5">
                      <div className="flex items-center justify-between">
                        <div className="flex items-center space-x-2">
                          <Eye className="w-5 h-5 text-indigo-400" />
                          <h4 className="text-sm font-bold text-white uppercase tracking-wide">
                            Token Diff Ayrıştırması & Küme Analizi
                          </h4>
                        </div>
                        <div className="text-xs font-mono text-slate-400">
                          Tahmin: {customEvalResult.token_diff.pred_token_count} token • Hedef: {customEvalResult.token_diff.tgt_token_count} token
                        </div>
                      </div>

                      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                        {/* Eşleşen Tokenlar */}
                        <div className="p-4 rounded-xl bg-emerald-950/20 border border-emerald-500/30 space-y-2">
                          <div className="flex items-center justify-between text-xs font-bold text-emerald-400">
                            <span className="flex items-center space-x-1.5">
                              <CheckCircle2 className="w-4 h-4" />
                              <span>Eşleşen Tokenlar (Kesişim)</span>
                            </span>
                            <span className="font-mono">{customEvalResult.token_diff.matching.length} adet</span>
                          </div>
                          <div className="flex flex-wrap gap-1.5 pt-1">
                            {customEvalResult.token_diff.matching.length > 0 ? (
                              customEvalResult.token_diff.matching.map((tok: string, i: number) => (
                                <span key={i} className="px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-500/30 text-xs font-mono">
                                  {tok}
                                </span>
                              ))
                            ) : (
                              <span className="text-xs text-slate-500 italic">Eşleşen token bulunamadı</span>
                            )}
                          </div>
                        </div>

                        {/* Eksik Kalan Tokenlar */}
                        <div className="p-4 rounded-xl bg-rose-950/20 border border-rose-500/30 space-y-2">
                          <div className="flex items-center justify-between text-xs font-bold text-rose-400">
                            <span className="flex items-center space-x-1.5">
                              <AlertTriangle className="w-4 h-4" />
                              <span>Eksik Tokenlar (Hedefte Var, Tahminde Yok)</span>
                            </span>
                            <span className="font-mono">{customEvalResult.token_diff.missing.length} adet</span>
                          </div>
                          <div className="flex flex-wrap gap-1.5 pt-1">
                            {customEvalResult.token_diff.missing.length > 0 ? (
                              customEvalResult.token_diff.missing.map((tok: string, i: number) => (
                                <span key={i} className="px-2 py-0.5 rounded bg-rose-500/20 text-rose-300 border border-rose-500/30 text-xs font-mono line-through">
                                  {tok}
                                </span>
                              ))
                            ) : (
                              <span className="text-xs text-slate-500 italic">Eksik token yok (Tam recall)</span>
                            )}
                          </div>
                        </div>

                        {/* Fazla Üretilen Tokenlar */}
                        <div className="p-4 rounded-xl bg-amber-950/20 border border-amber-500/30 space-y-2">
                          <div className="flex items-center justify-between text-xs font-bold text-amber-400">
                            <span className="flex items-center space-x-1.5">
                              <Info className="w-4 h-4" />
                              <span>Fazla Tokenlar (Tahminde Var, Hedefte Yok)</span>
                            </span>
                            <span className="font-mono">{customEvalResult.token_diff.extra.length} adet</span>
                          </div>
                          <div className="flex flex-wrap gap-1.5 pt-1">
                            {customEvalResult.token_diff.extra.length > 0 ? (
                              customEvalResult.token_diff.extra.map((tok: string, i: number) => (
                                <span key={i} className="px-2 py-0.5 rounded bg-amber-500/20 text-amber-300 border border-amber-500/30 text-xs font-mono">
                                  +{tok}
                                </span>
                              ))
                            ) : (
                              <span className="text-xs text-slate-500 italic">Fazlalık token yok (Tam precision)</span>
                            )}
                          </div>
                        </div>
                      </div>

                      {/* Mathematical Explanation Callout */}
                      <div className="p-4 rounded-xl bg-slate-950 border border-slate-800 text-xs text-slate-300 space-y-2">
                        <div className="font-bold text-white flex items-center space-x-2">
                          <Lightbulb className="w-4 h-4 text-amber-400" />
                          <span>Matematiksel Formül Çıkarımı:</span>
                        </div>
                        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 font-mono text-[11px] text-slate-400">
                          <div className="p-2.5 rounded bg-slate-900 border border-slate-800/80">
                            <div className="text-cyan-300 font-bold">Precision (P):</div>
                            <div>|Eşleşen| / |Tahmin Tokenları| = {customEvalResult.token_diff.matching.length} / {customEvalResult.token_diff.pred_token_count} = {(customEvalResult.precision).toFixed(4)}</div>
                          </div>
                          <div className="p-2.5 rounded bg-slate-900 border border-slate-800/80">
                            <div className="text-indigo-300 font-bold">Recall (R):</div>
                            <div>|Eşleşen| / |Hedef Tokenları| = {customEvalResult.token_diff.matching.length} / {customEvalResult.token_diff.tgt_token_count} = {(customEvalResult.recall).toFixed(4)}</div>
                          </div>
                          <div className="p-2.5 rounded bg-slate-900 border border-slate-800/80">
                            <div className="text-emerald-300 font-bold">F1 Skoru:</div>
                            <div>2 · (P · R) / (P + R) = {(customEvalResult.f1_score).toFixed(4)}</div>
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* ========================================================
                SUBTAB 3: SECTION 32 MODEL COMPARISON & PARETO FRONTIER
                ======================================================== */}
            {evaluationSubTab === 'model_comparison' && (
              <div className="space-y-6">
                {modelCompareData ? (
                  <>
                    {/* Pareto Summary Card */}
                    <div className="p-6 rounded-2xl bg-gradient-to-r from-purple-950/40 via-slate-900 to-indigo-950/40 border border-purple-500/30 glass-panel">
                      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
                        <div className="space-y-1">
                          <div className="flex items-center space-x-2">
                            <BarChart3 className="w-6 h-6 text-purple-400" />
                            <h3 className="text-lg font-bold text-white">{modelCompareData.title}</h3>
                          </div>
                          <p className="text-xs text-slate-400">
                            Laboratuvarımızda eğitilen üç model tier'ının donanım maliyeti, gecikme ve metrik başarımı karşılaştırması.
                          </p>
                        </div>
                        <div className="px-4 py-2 rounded-xl bg-purple-600/20 border border-purple-500/40 text-right">
                          <div className="text-[10px] text-purple-300 font-mono uppercase">Pareto Verimlilik Lideri</div>
                          <div className="text-base font-bold text-white font-mono">{modelCompareData.pareto_optimal_model}</div>
                        </div>
                      </div>
                    </div>

                    {/* Section 32 Benchmark Table */}
                    <div className="p-6 rounded-2xl bg-slate-900/60 border border-slate-800 glass-panel space-y-4">
                      <div className="flex items-center justify-between">
                        <h4 className="text-sm font-bold text-white uppercase tracking-wider flex items-center space-x-2">
                          <Table className="w-4 h-4 text-emerald-400" />
                          <span>Bölüm 32 Model Performans & Donanım Karşılaştırma Tablosu</span>
                        </h4>
                        <span className="text-xs font-mono text-slate-500">M1/M2/M3 Metal & MPS Optimized</span>
                      </div>

                      <div className="overflow-x-auto">
                        <table className="w-full text-left border-collapse text-xs">
                          <thead>
                            <tr className="border-b border-slate-800 bg-slate-950/60 text-slate-400 font-mono">
                              <th className="py-3 px-4 font-semibold">Model</th>
                              <th className="py-3 px-4 font-semibold text-right">Parametre</th>
                              <th className="py-3 px-4 font-semibold text-right">Val Loss</th>
                              <th className="py-3 px-4 font-semibold text-right">PPL</th>
                              <th className="py-3 px-4 font-semibold text-right">Hız (tok/s)</th>
                              <th className="py-3 px-4 font-semibold text-right">Gecikme (ms)</th>
                              <th className="py-3 px-4 font-semibold text-right">VRAM</th>
                              <th className="py-3 px-4 font-semibold text-right">F1 Skoru</th>
                              <th className="py-3 px-4 font-semibold text-right">EM (%)</th>
                              <th className="py-3 px-4 font-semibold text-right">Pareto Skoru</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-800/60 font-mono">
                            {modelCompareData.models.map((m: any, idx: number) => {
                              const isOptimal = m.name === modelCompareData.pareto_optimal_model;
                              return (
                                <tr
                                  key={m.name}
                                  className={`transition-colors ${
                                    isOptimal ? 'bg-purple-950/20 hover:bg-purple-950/30' : 'hover:bg-slate-800/30'
                                  }`}
                                >
                                  <td className="py-3.5 px-4 font-bold text-white flex items-center space-x-2">
                                    <Box className="w-4 h-4 text-indigo-400" />
                                    <span>{m.name}</span>
                                    {isOptimal && (
                                      <span className="text-[10px] px-1.5 py-0.5 rounded bg-purple-500/20 text-purple-300 border border-purple-500/30">
                                        Pareto Optimal
                                      </span>
                                    )}
                                  </td>
                                  <td className="py-3.5 px-4 text-right text-slate-300 font-semibold">{m.params_m}M</td>
                                  <td className="py-3.5 px-4 text-right text-emerald-400 font-bold">{m.val_loss.toFixed(2)}</td>
                                  <td className="py-3.5 px-4 text-right text-purple-300 font-bold">{m.perplexity.toFixed(2)}</td>
                                  <td className="py-3.5 px-4 text-right text-cyan-400 font-bold">{m.tokens_per_sec} tok/s</td>
                                  <td className="py-3.5 px-4 text-right text-slate-300">{m.latency_ms_per_token} ms</td>
                                  <td className="py-3.5 px-4 text-right text-amber-300 font-bold">{m.vram_gb} GB</td>
                                  <td className="py-3.5 px-4 text-right text-emerald-300 font-bold">%{m.f1_score.toFixed(1)}</td>
                                  <td className="py-3.5 px-4 text-right text-slate-300">%{m.exact_match_pct.toFixed(1)}</td>
                                  <td className="py-3.5 px-4 text-right font-black text-purple-300">
                                    {m.pareto_efficiency_score.toFixed(2)}
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    </div>

                    {/* Scaling Analysis Cards */}
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                      {modelCompareData.scaling_analysis.map((scale: any, i: number) => (
                        <div key={i} className="p-5 rounded-2xl bg-slate-900/60 border border-slate-800 glass-panel space-y-3">
                          <div className="flex items-center justify-between">
                            <span className="text-xs font-mono font-bold text-indigo-300 flex items-center space-x-1.5">
                              <TrendingUp className="w-4 h-4 text-indigo-400" />
                              <span>Ölçekleme Adımı: {scale.from_model} ➔ {scale.to_model}</span>
                            </span>
                            <span className="text-xs px-2 py-0.5 rounded bg-indigo-500/20 text-indigo-300 font-mono font-bold">
                              {scale.param_multiplier} Parametre
                            </span>
                          </div>

                          <div className="grid grid-cols-3 gap-2 text-center text-xs font-mono pt-1">
                            <div className="p-2 rounded-lg bg-slate-950 border border-slate-800">
                              <div className="text-[10px] text-slate-500">Loss Azalımı</div>
                              <div className="text-emerald-400 font-bold">-{scale.loss_reduction}</div>
                            </div>
                            <div className="p-2 rounded-lg bg-slate-950 border border-slate-800">
                              <div className="text-[10px] text-slate-500">F1 İyileşmesi</div>
                              <div className="text-cyan-400 font-bold">{scale.f1_improvement}</div>
                            </div>
                            <div className="p-2 rounded-lg bg-slate-950 border border-slate-800">
                              <div className="text-[10px] text-slate-500">VRAM Maliyeti</div>
                              <div className="text-rose-400 font-bold">{scale.vram_cost_multiplier}</div>
                            </div>
                          </div>

                          <p className="text-xs text-slate-300 leading-relaxed pt-1 border-t border-slate-800/80">
                            {scale.insight}
                          </p>
                        </div>
                      ))}
                    </div>

                    {/* Conclusion & Deployment Recommendation */}
                    <div className="p-5 rounded-2xl bg-slate-900/60 border border-slate-800 glass-panel space-y-3">
                      <div className="flex items-center space-x-2 text-sm font-bold text-white">
                        <Lightbulb className="w-5 h-5 text-amber-400" />
                        <span>Araştırma Çıkarımı & Dağıtım (Deployment) Kılavuzu:</span>
                      </div>
                      <p className="text-xs text-slate-300 leading-relaxed">
                        {modelCompareData.conclusion}
                      </p>
                      <div className="grid grid-cols-1 md:grid-cols-3 gap-3 pt-2">
                        <div className="p-3 rounded-xl bg-slate-950 border border-slate-800 text-xs">
                          <span className="font-bold text-emerald-400 block mb-1">Cihaz İçi / Edge AI</span>
                          <p className="text-slate-400 text-[11px]">
                            <strong>MiniGPT-20M:</strong> 1.2 GB VRAM ve 142 tok/s ile mobil cihazlarda ve Raspberry Pi/Edge CPU'larda gerçek zamanlı çalışmaya uygundur.
                          </p>
                        </div>
                        <div className="p-3 rounded-xl bg-slate-950 border border-slate-800 text-xs">
                          <span className="font-bold text-cyan-400 block mb-1">Dengeli Üretim (Balanced)</span>
                          <p className="text-slate-400 text-[11px]">
                            <strong>MiniGPT-50M:</strong> %79.5 F1 skoru ve 2.8 GB VRAM ile tek bir tüketici GPU'sunda veya M1 Mac'te en dengeli üretim deneyimini sunar.
                          </p>
                        </div>
                        <div className="p-3 rounded-xl bg-slate-950 border border-slate-800 text-xs">
                          <span className="font-bold text-purple-400 block mb-1">Maksimum Semantik Kalite</span>
                          <p className="text-slate-400 text-[11px]">
                            <strong>MiniGPT-100M:</strong> %89.8 F1 skoru ile karmaşık doküman ve tablo akıl yürütme görevleri için en yüksek doğruluğu sağlar.
                          </p>
                        </div>
                      </div>
                    </div>
                  </>
                ) : (
                  <div className="p-8 text-center text-slate-500 bg-slate-900/40 rounded-xl border border-slate-800">
                    Model karşılaştırma verisi yükleniyor...
                  </div>
                )}
              </div>
            )}
          </div>
  );
}
