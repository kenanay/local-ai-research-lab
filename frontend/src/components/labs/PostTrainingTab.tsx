'use client';

import React from 'react';
import {
  BookOpen,
  Database,
  Flame,
  Layers,
  Play,
  RefreshCw,
  Scale,
  Scissors,
  Sliders,
  Sparkles,
  Table,
  Target,
  Zap
} from 'lucide-react';

export function PostTrainingTab({ ctx }: { ctx: any }) {
  const {
    postTrainingSubTab,
    ptAddedVocabTokens,
    ptCompressionResult,
    ptContinuedSimLoading,
    ptContinuedSimResult,
    ptDistillAlpha,
    ptDistillTemp,
    ptDomainPresets,
    ptDpoBeta,
    ptDpoExamples,
    ptDpoSimLoading,
    ptDpoSimResult,
    ptHeadPruningRatio,
    ptMlpPruningRatio,
    ptPeakLr,
    ptPolicyChosenLogp,
    ptPolicyRejectedLogp,
    ptPruningSparsity,
    ptQuantBits,
    ptQuantSymmetric,
    ptRefChosenLogp,
    ptRefRejectedLogp,
    ptReplayRatio,
    ptSelectedDomainKey,
    ptSelectedDpoExampleId,
    ptSftAssistantPrompt,
    ptSftMaskLoading,
    ptSftMaskResult,
    ptSftSystemPrompt,
    ptSftTemplate,
    ptSftUserPrompt,
    ptStagesData,
    runCompressionSim,
    runContinuedPretrainSim,
    runDpoSim,
    runSftFormatMask,
    setPostTrainingSubTab,
    setPtAddedVocabTokens,
    setPtDistillAlpha,
    setPtDistillTemp,
    setPtDpoBeta,
    setPtHeadPruningRatio,
    setPtPruningSparsity,
    setPtQuantBits,
    setPtQuantSymmetric,
    setPtReplayRatio,
    setPtSelectedDomainKey,
    setPtSelectedDpoExampleId,
    setPtSftAssistantPrompt,
    setPtSftSystemPrompt,
    setPtSftTemplate,
    setPtSftUserPrompt,
    stages,
  } = ctx;

  return (
          <div className="space-y-6 animate-fadeIn">
            {/* Header Title Card */}
            <div className="glass-panel p-6 rounded-2xl border border-teal-500/30 bg-gradient-to-r from-teal-950/40 via-surface to-slate-900 shadow-xl relative overflow-hidden">
              <div className="absolute -right-8 -top-8 w-48 h-48 bg-teal-500/10 rounded-full blur-3xl pointer-events-none" />
              <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 relative z-10">
                <div className="flex items-center space-x-3.5">
                  <div className="w-12 h-12 rounded-xl bg-teal-500/20 border border-teal-500/30 flex items-center justify-center text-teal-400 shadow-inner">
                    <Target className="w-6 h-6" />
                  </div>
                  <div>
                    <div className="flex items-center space-x-2">
                      <h2 className="text-xl font-bold tracking-tight text-white">
                        Post-Training Lab & Alignment Engine
                      </h2>
                      <span className="text-xs px-2.5 py-0.5 rounded-full bg-teal-500/20 text-teal-300 font-semibold border border-teal-500/30">
                        Bölüm 101 • Faz 15
                      </span>
                    </div>
                    <p className="text-xs text-slate-400 mt-1 max-w-3xl">
                      Ham bir Base Modelin dikey uzmanlığa sahip, güvenli ve verimli bir asistana dönüşümü:
                      Continued Pretraining, Chat SFT Loss Masking, DPO (Direct Preference Optimization) ve Model Sıkıştırma.
                    </p>
                  </div>
                </div>

                {/* Subtab Navigation Pills */}
                <div className="flex items-center bg-slate-900/80 p-1 rounded-xl border border-slate-800 text-xs font-medium flex-wrap gap-1">
                  <button
                    id="tab-pt-roadmap"
                    onClick={() => setPostTrainingSubTab('roadmap')}
                    className={`px-3 py-1.5 rounded-lg transition-all flex items-center space-x-1.5 ${
                      postTrainingSubTab === 'roadmap'
                        ? 'bg-teal-600 text-white shadow-md shadow-teal-600/30'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    <BookOpen className="w-3.5 h-3.5" />
                    <span>Pipeline Roadmap</span>
                  </button>
                  <button
                    id="tab-pt-pretrain"
                    onClick={() => setPostTrainingSubTab('continued_pretrain')}
                    className={`px-3 py-1.5 rounded-lg transition-all flex items-center space-x-1.5 ${
                      postTrainingSubTab === 'continued_pretrain'
                        ? 'bg-teal-600 text-white shadow-md shadow-teal-600/30'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    <Database className="w-3.5 h-3.5" />
                    <span>Domain Pretrain</span>
                  </button>
                  <button
                    id="tab-pt-sft"
                    onClick={() => setPostTrainingSubTab('sft_masking')}
                    className={`px-3 py-1.5 rounded-lg transition-all flex items-center space-x-1.5 ${
                      postTrainingSubTab === 'sft_masking'
                        ? 'bg-teal-600 text-white shadow-md shadow-teal-600/30'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    <Scissors className="w-3.5 h-3.5" />
                    <span>SFT Loss Masking</span>
                  </button>
                  <button
                    id="tab-pt-dpo"
                    onClick={() => setPostTrainingSubTab('dpo_alignment')}
                    className={`px-3 py-1.5 rounded-lg transition-all flex items-center space-x-1.5 ${
                      postTrainingSubTab === 'dpo_alignment'
                        ? 'bg-teal-600 text-white shadow-md shadow-teal-600/30'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    <Scale className="w-3.5 h-3.5" />
                    <span>DPO Alignment</span>
                  </button>
                  <button
                    id="tab-pt-compression"
                    onClick={() => setPostTrainingSubTab('compression')}
                    className={`px-3 py-1.5 rounded-lg transition-all flex items-center space-x-1.5 ${
                      postTrainingSubTab === 'compression'
                        ? 'bg-teal-600 text-white shadow-md shadow-teal-600/30'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    <Sliders className="w-3.5 h-3.5" />
                    <span>Compression Lab</span>
                  </button>
                </div>
              </div>
            </div>

            {/* SUBTAB 1: PIPELINE ROADMAP & ARCHITECTURAL TRADEOFFS */}
            {postTrainingSubTab === 'roadmap' && (
              <div className="space-y-6">
                {/* Pipeline Progression Steps Banner */}
                <div className="glass-panel p-5 rounded-xl border border-slate-800">
                  <h3 className="text-sm font-semibold text-slate-200 mb-3 flex items-center space-x-2">
                    <Sparkles className="w-4 h-4 text-teal-400" />
                    <span>Uçtan Uca Post-Training Yol Haritası (Bölüm 101 Yaşam Döngüsü)</span>
                  </h3>
                  <div className="grid grid-cols-2 md:grid-cols-6 gap-2 text-center text-xs">
                    {[
                      { step: '1', title: 'Base Model', desc: 'Ham Ön Eğitim', color: 'border-slate-700 bg-slate-900/60 text-slate-300' },
                      { step: '2', title: 'Continued Pretrain', desc: 'DAPT (Domain Uyarlama)', color: 'border-blue-500/30 bg-blue-950/30 text-blue-300' },
                      { step: '3', title: 'Instruction SFT', desc: 'Chat Loss Masking', color: 'border-indigo-500/30 bg-indigo-950/30 text-indigo-300' },
                      { step: '4', title: 'Preference DPO', desc: 'Hizalama & Bradley-Terry', color: 'border-purple-500/30 bg-purple-950/30 text-purple-300' },
                      { step: '5', title: 'Compression', desc: 'Distill / Prune / INT4', color: 'border-amber-500/30 bg-amber-950/30 text-amber-300' },
                      { step: '6', title: 'Production Serving', desc: 'vLLM / Triton / Edge', color: 'border-teal-500/30 bg-teal-950/30 text-teal-300' },
                    ].map((item, idx) => (
                      <div key={idx} className={`p-3 rounded-lg border ${item.color} flex flex-col justify-between`}>
                        <div>
                          <div className="w-5 h-5 rounded-full bg-white/10 text-[10px] font-bold mx-auto mb-1 flex items-center justify-center">
                            {item.step}
                          </div>
                          <div className="font-semibold">{item.title}</div>
                        </div>
                        <div className="text-[10px] text-slate-400 mt-1">{item.desc}</div>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Base vs Adapter vs Merged Model Deep Comparison Matrix */}
                <div className="glass-panel p-5 rounded-xl border border-slate-800">
                  <h3 className="text-sm font-semibold text-slate-200 mb-3 flex items-center space-x-2">
                    <Layers className="w-4 h-4 text-indigo-400" />
                    <span>Mimari Deployment Modelleri: Base vs Adapter vs Merged Model</span>
                  </h3>
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                    {ptStagesData?.deployment_models?.map((dm: any, idx: number) => (
                      <div key={idx} className="p-4 rounded-xl border border-slate-800 bg-slate-900/50 hover:border-slate-700 transition-all flex flex-col justify-between">
                        <div>
                          <div className="flex items-center justify-between mb-2">
                            <span className="font-bold text-sm text-white">{dm.type_name}</span>
                            <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-indigo-500/20 text-indigo-300 border border-indigo-500/30">
                              {dm.serving_flexibility.split(':')[0]}
                            </span>
                          </div>
                          <p className="text-xs text-slate-300 mb-3 leading-relaxed">
                            {dm.description}
                          </p>
                          <div className="space-y-1.5 text-xs text-slate-400 mb-4 bg-slate-950/60 p-2.5 rounded-lg border border-slate-800">
                            <div><strong className="text-slate-300">VRAM / Disk:</strong> {dm.memory_footprint}</div>
                            <div><strong className="text-slate-300">Gecikme (Latency):</strong> {dm.inference_latency}</div>
                            <div><strong className="text-slate-300">Eğitim Maliyeti:</strong> {dm.training_cost}</div>
                          </div>
                        </div>
                        <div>
                          <div className="text-[11px] font-semibold text-slate-400 mb-1">Kritik Trade-off'lar:</div>
                          <ul className="text-[11px] text-slate-400 space-y-1 list-disc list-inside">
                            {dm.tradeoffs.map((t: string, tidx: number) => (
                              <li key={tidx}>{t}</li>
                            ))}
                          </ul>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                {/* 4 Deep Post-Training Stage Cards */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  {ptStagesData?.stages?.map((stage: any, idx: number) => (
                    <div key={idx} className="glass-panel p-5 rounded-xl border border-slate-800/80 bg-slate-900/60 flex flex-col justify-between">
                      <div>
                        <div className="flex items-center justify-between mb-2">
                          <span className="font-bold text-white text-base flex items-center space-x-2">
                            <span className="w-6 h-6 rounded-md bg-teal-500/20 text-teal-300 font-mono text-xs flex items-center justify-center">
                              0{stage.stage_order}
                            </span>
                            <span>{stage.name}</span>
                          </span>
                          <span className="text-[10px] px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-500/30 font-mono">
                            {stage.compute_intensity.split('(')[0]}
                          </span>
                        </div>

                        <div className="space-y-2 text-xs text-slate-300 mb-4">
                          <div>
                            <span className="text-teal-400 font-semibold">Neyi Değiştirir? </span>
                            {stage.what_changes}
                          </div>
                          <div>
                            <span className="text-cyan-400 font-semibold">Model Ağırlıklarına Etkisi: </span>
                            {stage.weight_impact}
                          </div>
                          <div>
                            <span className="text-purple-400 font-semibold">Gereken Dataset Tipi: </span>
                            {stage.dataset_type}
                          </div>
                          <div>
                            <span className="text-amber-400 font-semibold">Kullanım Amacı: </span>
                            {stage.primary_goal}
                          </div>
                        </div>

                        {/* Mathematical Formula Preview */}
                        <div className="p-2.5 rounded-lg bg-black/40 border border-slate-800 font-mono text-xs text-cyan-300 mb-3 overflow-x-auto">
                          {stage.key_formula}
                        </div>
                      </div>

                      <div className="pt-3 border-t border-slate-800/60 grid grid-cols-2 gap-2 text-[11px]">
                        <div>
                          <div className="font-semibold text-rose-400 mb-0.5">Zorluklar (Challenges):</div>
                          <ul className="text-slate-400 list-disc list-inside space-y-0.5">
                            {stage.challenges.slice(0, 2).map((c: string, cidx: number) => (
                              <li key={cidx} className="truncate" title={c}>{c}</li>
                            ))}
                          </ul>
                        </div>
                        <div>
                          <div className="font-semibold text-emerald-400 mb-0.5">Best Practices:</div>
                          <ul className="text-slate-400 list-disc list-inside space-y-0.5">
                            {stage.best_practices.slice(0, 2).map((b: string, bidx: number) => (
                              <li key={bidx} className="truncate" title={b}>{b}</li>
                            ))}
                          </ul>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* SUBTAB 2: CONTINUED / DOMAIN-ADAPTIVE PRETRAINING */}
            {postTrainingSubTab === 'continued_pretrain' && (
              <div className="space-y-6">
                {/* Control Panel Card */}
                <div className="glass-panel p-5 rounded-xl border border-slate-800 grid grid-cols-1 md:grid-cols-4 gap-4">
                  <div>
                    <label className="text-xs font-semibold text-slate-300 block mb-1.5">
                      Domain Seçimi (Alan Önayarı)
                    </label>
                    <select
                      value={ptSelectedDomainKey}
                      onChange={(e) => {
                        setPtSelectedDomainKey(e.target.value);
                        runContinuedPretrainSim(e.target.value, ptReplayRatio, ptPeakLr, ptAddedVocabTokens);
                      }}
                      className="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-xs text-white focus:outline-none focus:border-teal-500"
                    >
                      {Object.keys(ptDomainPresets).map((k) => (
                        <option key={k} value={k}>
                          {ptDomainPresets[k].domain_name}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div>
                    <div className="flex justify-between text-xs mb-1">
                      <span className="font-semibold text-slate-300">Replay Oranı (Genel Veri)</span>
                      <span className={`font-mono font-bold ${
                        ptReplayRatio < 0.05 ? 'text-rose-400' : ptReplayRatio < 0.12 ? 'text-amber-400' : 'text-emerald-400'
                      }`}>
                        {(ptReplayRatio * 100).toFixed(0)}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0.0}
                      max={0.30}
                      step={0.02}
                      value={ptReplayRatio}
                      onChange={(e) => {
                        const val = parseFloat(e.target.value);
                        setPtReplayRatio(val);
                        runContinuedPretrainSim(ptSelectedDomainKey, val, ptPeakLr, ptAddedVocabTokens);
                      }}
                      className="w-full accent-teal-500 cursor-pointer"
                    />
                    <span className="text-[10px] text-slate-400">
                      {ptReplayRatio < 0.05 ? '⚠️ Unutma Riski: YÜKSEK' : ptReplayRatio < 0.12 ? '⚡ Unutma: ORTA' : '✅ Unutma: MİNİMAL'}
                    </span>
                  </div>

                  <div>
                    <label className="text-xs font-semibold text-slate-300 block mb-1.5">
                      Yeni Subword Token Sayısı
                    </label>
                    <input
                      type="number"
                      step={500}
                      min={0}
                      max={20000}
                      value={ptAddedVocabTokens}
                      onChange={(e) => {
                        const v = parseInt(e.target.value) || 0;
                        setPtAddedVocabTokens(v);
                        runContinuedPretrainSim(ptSelectedDomainKey, ptReplayRatio, ptPeakLr, v);
                      }}
                      className="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-xs text-white focus:outline-none focus:border-teal-500 font-mono"
                    />
                  </div>

                  <div className="flex items-end">
                    <button
                      id="btn-run-cpt-sim"
                      onClick={() => runContinuedPretrainSim(ptSelectedDomainKey, ptReplayRatio, ptPeakLr, ptAddedVocabTokens)}
                      disabled={ptContinuedSimLoading}
                      className="w-full py-2 px-4 rounded-lg bg-teal-600 hover:bg-teal-500 text-white font-semibold text-xs transition-all shadow-md shadow-teal-600/30 flex items-center justify-center space-x-1.5"
                    >
                      {ptContinuedSimLoading ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
                      <span>Simülasyonu Yenile</span>
                    </button>
                  </div>
                </div>

                {/* Simulation Summary & Vocab Expansion Cards */}
                {ptContinuedSimResult && (
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    {/* Training Dynamics Summary */}
                    <div className="glass-panel p-5 rounded-xl border border-slate-800">
                      <h4 className="text-xs font-semibold text-teal-400 uppercase tracking-wider mb-3">
                        Eğitim Dinamikleri & Catastrophic Forgetting Analizi
                      </h4>
                      <div className="grid grid-cols-2 gap-3 mb-4">
                        <div className="p-3 rounded-lg bg-slate-900/60 border border-slate-800">
                          <div className="text-[11px] text-slate-400">Domain Loss İyileşmesi</div>
                          <div className="text-xl font-bold text-emerald-400 font-mono">
                            %{ptContinuedSimResult.simulation.summary.domain_loss_improvement_pct}
                          </div>
                          <div className="text-[10px] text-slate-500">
                            {ptContinuedSimResult.simulation.summary.initial_domain_loss} → {ptContinuedSimResult.simulation.summary.final_domain_loss}
                          </div>
                        </div>

                        <div className="p-3 rounded-lg bg-slate-900/60 border border-slate-800">
                          <div className="text-[11px] text-slate-400">Catastrophic Forgetting Riski</div>
                          <div className={`text-xl font-bold font-mono ${
                            ptContinuedSimResult.simulation.summary.catastrophic_forgetting_risk === 'HIGH'
                              ? 'text-rose-400'
                              : ptContinuedSimResult.simulation.summary.catastrophic_forgetting_risk === 'MODERATE'
                              ? 'text-amber-400'
                              : 'text-teal-400'
                          }`}>
                            {ptContinuedSimResult.simulation.summary.catastrophic_forgetting_risk}
                          </div>
                          <div className="text-[10px] text-slate-500">
                            Genel Kayıp Değişimi: +%{ptContinuedSimResult.simulation.summary.general_forgetting_pct}
                          </div>
                        </div>
                      </div>

                      {/* Trajectory Table Preview */}
                      <div className="overflow-x-auto max-h-56 overflow-y-auto rounded-lg border border-slate-800">
                        <table className="w-full text-left text-xs font-mono">
                          <thead className="bg-slate-900/90 text-slate-400 sticky top-0">
                            <tr>
                              <th className="py-2 px-2.5">Adım</th>
                              <th className="py-2 px-2.5">LR</th>
                              <th className="py-2 px-2.5">Domain Loss</th>
                              <th className="py-2 px-2.5">Domain PPL</th>
                              <th className="py-2 px-2.5">General Loss</th>
                              <th className="py-2 px-2.5">Unutma %</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-800/50">
                            {ptContinuedSimResult.simulation.trajectory.map((row: any, idx: number) => (
                              <tr key={idx} className="hover:bg-slate-800/40">
                                <td className="py-1.5 px-2.5 text-slate-300">{row.step}</td>
                                <td className="py-1.5 px-2.5 text-cyan-400">{row.learning_rate.toExponential(2)}</td>
                                <td className="py-1.5 px-2.5 text-emerald-400">{row.domain_loss}</td>
                                <td className="py-1.5 px-2.5 text-emerald-300">{row.domain_perplexity}</td>
                                <td className="py-1.5 px-2.5 text-slate-300">{row.general_loss}</td>
                                <td className={`py-1.5 px-2.5 font-bold ${row.forgetting_index_pct > 15 ? 'text-rose-400' : 'text-slate-400'}`}>
                                  %{row.forgetting_index_pct}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>

                    {/* Tokenizer Vocab Expansion Analysis */}
                    <div className="glass-panel p-5 rounded-xl border border-slate-800 flex flex-col justify-between">
                      <div>
                        <h4 className="text-xs font-semibold text-cyan-400 uppercase tracking-wider mb-3">
                          Tokenizer Vocabulary Genişletme & Subword Fertility
                        </h4>
                        <div className="space-y-2.5 text-xs text-slate-300 mb-4">
                          <div className="flex justify-between py-1.5 border-b border-slate-800">
                            <span className="text-slate-400">Orijinal Vocab Boyutu:</span>
                            <span className="font-mono font-bold text-white">{ptContinuedSimResult.vocab_expansion.base_vocab_size.toLocaleString()}</span>
                          </div>
                          <div className="flex justify-between py-1.5 border-b border-slate-800">
                            <span className="text-slate-400">Eklenen Domain Subword:</span>
                            <span className="font-mono font-bold text-cyan-300">+{ptContinuedSimResult.vocab_expansion.added_domain_tokens.toLocaleString()}</span>
                          </div>
                          <div className="flex justify-between py-1.5 border-b border-slate-800">
                            <span className="text-slate-400">Yeni Vocab Boyutu:</span>
                            <span className="font-mono font-bold text-teal-300">{ptContinuedSimResult.vocab_expansion.new_vocab_size.toLocaleString()}</span>
                          </div>
                          <div className="flex justify-between py-1.5 border-b border-slate-800">
                            <span className="text-slate-400">Ek Embedding Parametresi:</span>
                            <span className="font-mono text-slate-200">+{ptContinuedSimResult.vocab_expansion.parameter_increase.toLocaleString()} ({ptContinuedSimResult.vocab_expansion.vram_increase_fp16_mb} MB FP16)</span>
                          </div>
                          <div className="flex justify-between py-1.5 border-b border-slate-800">
                            <span className="text-slate-400">Token Fertility (Tokens / Kelime):</span>
                            <span className="font-mono text-emerald-400">
                              {ptContinuedSimResult.vocab_expansion.fertility_before_tokens_per_word} → {ptContinuedSimResult.vocab_expansion.fertility_after_tokens_per_word} (Daha kompakt)
                            </span>
                          </div>
                          <div className="flex justify-between py-1.5">
                            <span className="text-slate-400">Context Window Verim Artışı:</span>
                            <span className="font-mono font-bold text-emerald-300">%{ptContinuedSimResult.vocab_expansion.context_window_efficiency_gain_pct}</span>
                          </div>
                        </div>
                      </div>

                      <div className="p-3 rounded-lg bg-slate-950/70 border border-slate-800 text-[11px] text-slate-400">
                        <span className="font-semibold text-amber-300">İlklendirme Stratejisi (Averaging Trick): </span>
                        {ptContinuedSimResult.vocab_expansion.initialization_strategy}
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* SUBTAB 3: INSTRUCTION SFT & CHAT LOSS MASKING */}
            {postTrainingSubTab === 'sft_masking' && (
              <div className="space-y-6">
                {/* Chat Template & Turn Inputs */}
                <div className="glass-panel p-5 rounded-xl border border-slate-800 space-y-4">
                  <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
                    <div className="flex items-center space-x-2">
                      <Scissors className="w-4 h-4 text-indigo-400" />
                      <h3 className="text-sm font-semibold text-slate-200">
                        Chat Şablonu ve Assistant-Only Loss Masking (labels=-100)
                      </h3>
                    </div>
                    <div className="flex items-center space-x-2 text-xs">
                      <span className="text-slate-400">Şablon Formatı:</span>
                      <select
                        value={ptSftTemplate}
                        onChange={(e) => {
                          setPtSftTemplate(e.target.value);
                          runSftFormatMask(e.target.value, ptSftSystemPrompt, ptSftUserPrompt, ptSftAssistantPrompt);
                        }}
                        className="bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1 text-white font-mono"
                      >
                        <option value="chatml">ChatML (&lt;|im_start|&gt;)</option>
                        <option value="llama3">Llama-3 (&lt;|start_header_id|&gt;)</option>
                        <option value="alpaca">Alpaca (### Instruction:)</option>
                      </select>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
                    <div>
                      <label className="font-semibold text-slate-300 block mb-1">System Prompt</label>
                      <textarea
                        rows={3}
                        value={ptSftSystemPrompt}
                        onChange={(e) => setPtSftSystemPrompt(e.target.value)}
                        className="w-full bg-slate-900 border border-slate-700 rounded-lg p-2 text-slate-200 font-sans"
                      />
                    </div>
                    <div>
                      <label className="font-semibold text-slate-300 block mb-1">User Instruction</label>
                      <textarea
                        rows={3}
                        value={ptSftUserPrompt}
                        onChange={(e) => setPtSftUserPrompt(e.target.value)}
                        className="w-full bg-slate-900 border border-slate-700 rounded-lg p-2 text-slate-200 font-sans"
                      />
                    </div>
                    <div>
                      <label className="font-semibold text-slate-300 block mb-1">Assistant Response</label>
                      <textarea
                        rows={3}
                        value={ptSftAssistantPrompt}
                        onChange={(e) => setPtSftAssistantPrompt(e.target.value)}
                        className="w-full bg-slate-900 border border-slate-700 rounded-lg p-2 text-slate-200 font-sans"
                      />
                    </div>
                  </div>

                  <div className="flex justify-end">
                    <button
                      id="btn-run-sft-mask"
                      onClick={() => runSftFormatMask(ptSftTemplate, ptSftSystemPrompt, ptSftUserPrompt, ptSftAssistantPrompt)}
                      disabled={ptSftMaskLoading}
                      className="py-1.5 px-4 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-semibold text-xs transition-all shadow-md shadow-indigo-600/30 flex items-center space-x-1.5"
                    >
                      {ptSftMaskLoading ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
                      <span>Formatla & Maskelemeyi Simüle Et</span>
                    </button>
                  </div>
                </div>

                {/* Masking Visualizer Output */}
                {ptSftMaskResult && (
                  <div className="space-y-4">
                    {/* Metrics Banner */}
                    <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                      <div className="glass-panel p-3.5 rounded-xl border border-slate-800 text-center">
                        <div className="text-[11px] text-slate-400">Toplam Token</div>
                        <div className="text-xl font-bold text-white font-mono">
                          {ptSftMaskResult.masking_analysis.statistics.total_tokens}
                        </div>
                      </div>
                      <div className="glass-panel p-3.5 rounded-xl border border-rose-500/20 bg-rose-950/20 text-center">
                        <div className="text-[11px] text-rose-300">Maskelenen (labels=-100)</div>
                        <div className="text-xl font-bold text-rose-400 font-mono">
                          {ptSftMaskResult.masking_analysis.statistics.masked_prompt_tokens}
                        </div>
                        <div className="text-[10px] text-rose-300/80">Sıfır Gradyan (Ignore)</div>
                      </div>
                      <div className="glass-panel p-3.5 rounded-xl border border-emerald-500/20 bg-emerald-950/20 text-center">
                        <div className="text-[11px] text-emerald-300">Eğitilen Assistant Token</div>
                        <div className="text-xl font-bold text-emerald-400 font-mono">
                          {ptSftMaskResult.masking_analysis.statistics.supervised_assistant_tokens}
                        </div>
                        <div className="text-[10px] text-emerald-300/80">Aktif Backprop</div>
                      </div>
                      <div className="glass-panel p-3.5 rounded-xl border border-teal-500/20 bg-teal-950/20 text-center">
                        <div className="text-[11px] text-teal-300">Hesaplama Verimi</div>
                        <div className="text-xl font-bold text-teal-400 font-mono">
                          %{ptSftMaskResult.masking_analysis.statistics.loss_computation_efficiency_pct}
                        </div>
                        <div className="text-[10px] text-teal-300/80">Sadece Cevaplar Eğitilir</div>
                      </div>
                    </div>

                    {/* Token Stream Visualizer */}
                    <div className="glass-panel p-5 rounded-xl border border-slate-800">
                      <h4 className="text-xs font-semibold text-slate-300 mb-2 flex items-center justify-between">
                        <span>Token Akışı & Maskeleme Görselleştirici (Gradient Flow Status)</span>
                        <span className="text-[10px] text-slate-400 font-normal">
                          Kırmızı: Maskelenmiş (labels=-100) • Yeşil: Eğitilen Assistant Token'ları
                        </span>
                      </h4>

                      <div className="space-y-3 mt-3">
                        {ptSftMaskResult.masking_analysis.token_stream.map((turn: any, idx: number) => (
                          <div
                            key={idx}
                            className={`p-3 rounded-lg border text-xs font-mono transition-all ${
                              turn.is_supervised
                                ? 'bg-emerald-950/30 border-emerald-500/40 text-emerald-200'
                                : 'bg-slate-900/60 border-slate-800 text-slate-400'
                            }`}
                          >
                            <div className="flex items-center justify-between mb-1.5">
                              <span className="font-bold flex items-center space-x-1.5 uppercase text-[11px]">
                                <span className={`w-2 h-2 rounded-full ${turn.is_supervised ? 'bg-emerald-400' : 'bg-rose-400'}`} />
                                <span>{turn.role} ({turn.token_count} token)</span>
                              </span>
                              <span className={`text-[10px] px-2 py-0.5 rounded font-bold ${
                                turn.is_supervised
                                  ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                                  : 'bg-rose-500/20 text-rose-300 border border-rose-500/30'
                              }`}>
                                {turn.is_supervised ? 'GRADIENT ACTIVE (labels=token_id)' : 'MASKED OUT (labels = -100)'}
                              </span>
                            </div>
                            <div className="text-slate-300 mb-1 font-sans text-xs">
                              "{turn.text_snippet}"
                            </div>
                            <div className="text-[10px] text-slate-500 truncate">
                              Labels: [{turn.labels_preview.join(', ')}]
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>

                    {/* Raw Text Output Preview */}
                    <div className="glass-panel p-4 rounded-xl border border-slate-800 bg-black/50">
                      <div className="text-xs font-semibold text-cyan-400 mb-1.5">
                        Model Girişine Verilen Ham Metin (Formatted Raw String):
                      </div>
                      <pre className="text-xs font-mono text-slate-300 whitespace-pre-wrap overflow-x-auto">
                        {ptSftMaskResult.masking_analysis.formatted_raw_text}
                      </pre>
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* SUBTAB 4: DIRECT PREFERENCE OPTIMIZATION (DPO) */}
            {postTrainingSubTab === 'dpo_alignment' && (
              <div className="space-y-6">
                {/* DPO Mathematical Formulation Banner */}
                <div className="glass-panel p-5 rounded-xl border border-purple-500/30 bg-purple-950/20">
                  <div className="flex items-center space-x-2 mb-2">
                    <Scale className="w-4 h-4 text-purple-400" />
                    <h3 className="text-sm font-semibold text-purple-200">
                      Direct Preference Optimization (Rafailov et al. 2023)
                    </h3>
                  </div>
                  <p className="text-xs text-purple-200/80 mb-3 leading-relaxed">
                    DPO, geleneksel RLHF'deki karmaşık Reward Model ve kararsız PPO critic mimarisini kaldırır.
                    Optimal politikanın kapalı form çözümü üzerinden türetilen doğrudan bir cross-entropy kaybı ile hizalama sağlar.
                  </p>
                  <div className="p-3 rounded-lg bg-black/60 border border-purple-500/30 text-xs font-mono text-cyan-300 overflow-x-auto">
                    L_DPO(θ; π_ref) = - E_(x, y_w, y_l) [ log σ( β log(π_θ(y_w|x) / π_ref(y_w|x)) - β log(π_θ(y_l|x) / π_ref(y_l|x)) ) ]
                  </div>
                </div>

                {/* Preference Examples & Interactive Tuning Grid */}
                <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                  {/* Left Column: Sample Preference Pairs */}
                  <div className="glass-panel p-4 rounded-xl border border-slate-800 space-y-3">
                    <h4 className="text-xs font-semibold text-slate-300 uppercase tracking-wider mb-2">
                      Hizalama Örnekleri (Chosen vs Rejected)
                    </h4>
                    <div className="space-y-2">
                      {ptDpoExamples.map((ex: any) => (
                        <div
                          key={ex.id}
                          onClick={() => setPtSelectedDpoExampleId(ex.id)}
                          className={`p-3 rounded-lg border text-xs cursor-pointer transition-all ${
                            ptSelectedDpoExampleId === ex.id
                              ? 'bg-purple-950/40 border-purple-500 text-white shadow-md shadow-purple-600/20'
                              : 'bg-slate-900/60 border-slate-800 text-slate-400 hover:border-slate-700'
                          }`}
                        >
                          <div className="font-semibold text-slate-200 mb-1">{ex.category}</div>
                          <div className="text-[11px] text-slate-400 truncate mb-1">
                            <strong>Prompt:</strong> {ex.prompt}
                          </div>
                          <div className="text-[10px] text-purple-300 truncate">
                            {ex.rationale}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* Right 2 Columns: Interactive Beta & LogP Calculator */}
                  <div className="md:col-span-2 glass-panel p-5 rounded-xl border border-slate-800 space-y-4">
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                      <div>
                        <div className="flex justify-between text-xs mb-1">
                          <span className="font-semibold text-slate-300">Beta Düzenlileştirme (β)</span>
                          <span className="font-mono font-bold text-teal-400">{ptDpoBeta.toFixed(2)}</span>
                        </div>
                        <input
                          type="range"
                          min={0.01}
                          max={0.50}
                          step={0.01}
                          value={ptDpoBeta}
                          onChange={(e) => {
                            const b = parseFloat(e.target.value);
                            setPtDpoBeta(b);
                            runDpoSim(b, ptPolicyChosenLogp, ptPolicyRejectedLogp, ptRefChosenLogp, ptRefRejectedLogp);
                          }}
                          className="w-full accent-teal-500 cursor-pointer"
                        />
                        <div className="text-[10px] text-slate-400 mt-1">
                          {ptDpoBeta < 0.05 ? '⚠️ Aşırı Düşük: Referanstan kopma riski' : ptDpoBeta <= 0.25 ? '✅ İdeal Aralık (0.05 - 0.20)' : '🔒 Aşırı Yüksek: Model çok muhafazakar'}
                        </div>
                      </div>

                      <div className="flex items-end">
                        <button
                          id="btn-run-dpo-sim"
                          onClick={() => runDpoSim(ptDpoBeta, ptPolicyChosenLogp, ptPolicyRejectedLogp, ptRefChosenLogp, ptRefRejectedLogp)}
                          disabled={ptDpoSimLoading}
                          className="w-full py-2 px-4 rounded-lg bg-purple-600 hover:bg-purple-500 text-white font-semibold text-xs transition-all shadow-md shadow-purple-600/30 flex items-center justify-center space-x-1.5"
                        >
                          {ptDpoSimLoading ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
                          <span>DPO Gradyan & Ödülü Hesapla</span>
                        </button>
                      </div>
                    </div>

                    {/* DPO Calculated Metrics */}
                    {ptDpoSimResult && (
                      <div className="space-y-4 pt-2">
                        <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-center">
                          <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
                            <div className="text-[11px] text-slate-400">DPO Loss</div>
                            <div className="text-lg font-bold text-purple-400 font-mono">
                              {ptDpoSimResult.step.loss}
                            </div>
                          </div>
                          <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
                            <div className="text-[11px] text-slate-400">Chosen Implicit Reward</div>
                            <div className="text-lg font-bold text-emerald-400 font-mono">
                              {ptDpoSimResult.step.implicit_reward_chosen}
                            </div>
                          </div>
                          <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
                            <div className="text-[11px] text-slate-400">Rejected Implicit Reward</div>
                            <div className="text-lg font-bold text-rose-400 font-mono">
                              {ptDpoSimResult.step.implicit_reward_rejected}
                            </div>
                          </div>
                          <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
                            <div className="text-[11px] text-slate-400">Reward Margin (Δr)</div>
                            <div className="text-lg font-bold text-teal-400 font-mono">
                              +{ptDpoSimResult.step.reward_margin}
                            </div>
                          </div>
                        </div>

                        {/* Analytical Autograd Gradient Flow */}
                        <div className="p-3.5 rounded-lg bg-slate-950/70 border border-slate-800 text-xs">
                          <div className="font-semibold text-slate-300 mb-1.5 flex items-center space-x-1.5">
                            <Zap className="w-3.5 h-3.5 text-amber-400" />
                            <span>Autograd Gradyan Mekanizması:</span>
                          </div>
                          <div className="grid grid-cols-2 gap-2 font-mono text-[11px] mb-2">
                            <div className="p-2 rounded bg-emerald-950/30 border border-emerald-500/30 text-emerald-300">
                              ∂Loss / ∂log π(y_w): <strong>{ptDpoSimResult.step.gradients.dLoss_dChosenLogP}</strong> (Negatif gradyan = Chosen olasılığı artar!)
                            </div>
                            <div className="p-2 rounded bg-rose-950/30 border border-rose-500/30 text-rose-300">
                              ∂Loss / ∂log π(y_l): <strong>+{ptDpoSimResult.step.gradients.dLoss_dRejectedLogP}</strong> (Pozitif gradyan = Rejected olasılığı baskılanır!)
                            </div>
                          </div>
                          <div className="text-[11px] text-slate-400">
                            {ptDpoSimResult.step.interpretation}
                          </div>
                        </div>

                        {/* Beta Sweep Table */}
                        <div>
                          <h5 className="text-xs font-semibold text-slate-400 mb-1.5">
                            Beta Hiperparametre Hassasiyet Taraması (Sweep Analysis):
                          </h5>
                          <div className="overflow-x-auto rounded-lg border border-slate-800">
                            <table className="w-full text-left text-xs font-mono">
                              <thead className="bg-slate-900/90 text-slate-400">
                                <tr>
                                  <th className="py-1.5 px-3">Beta (β)</th>
                                  <th className="py-1.5 px-3">Rejim / Risk</th>
                                  <th className="py-1.5 px-3">DPO Loss</th>
                                  <th className="py-1.5 px-3">Ödül Farkı (Margin)</th>
                                  <th className="py-1.5 px-3">Gradyan Büyüklüğü</th>
                                </tr>
                              </thead>
                              <tbody className="divide-y divide-slate-800/50">
                                {ptDpoSimResult.beta_sweep.map((row: any, bidx: number) => (
                                  <tr key={bidx} className={`hover:bg-slate-800/40 ${row.beta === ptDpoBeta ? 'bg-purple-950/30 font-bold' : ''}`}>
                                    <td className="py-1.5 px-3 text-cyan-300">{row.beta.toFixed(2)}</td>
                                    <td className={`py-1.5 px-3 ${
                                      row.regime.includes('Sweet') ? 'text-emerald-400' : 'text-amber-400'
                                    }`}>
                                      {row.regime}
                                    </td>
                                    <td className="py-1.5 px-3 text-slate-300">{row.loss}</td>
                                    <td className="py-1.5 px-3 text-teal-300">+{row.reward_margin}</td>
                                    <td className="py-1.5 px-3 text-slate-400">{row.grad_magnitude.toFixed(4)}</td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              </div>
            )}

            {/* SUBTAB 5: MODEL COMPRESSION (DISTILLATION, PRUNING, QUANTIZATION) */}
            {postTrainingSubTab === 'compression' && (
              <div className="space-y-6">
                {/* 3 Pillars of Compression Controls */}
                <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                  {/* Column 1: Knowledge Distillation */}
                  <div className="glass-panel p-5 rounded-xl border border-slate-800 space-y-3">
                    <h4 className="text-xs font-bold text-amber-400 uppercase tracking-wider flex items-center space-x-1.5">
                      <Flame className="w-4 h-4" />
                      <span>1. Knowledge Distillation</span>
                    </h4>
                    <p className="text-xs text-slate-400">
                      Öğretmen (Teacher) modelin logitleri sıcaklık (T) ile yumuşatılarak öğrenciye (Student) aktarılır.
                    </p>

                    <div>
                      <div className="flex justify-between text-xs mb-1">
                        <span className="text-slate-300">Sıcaklık (T):</span>
                        <span className="font-mono font-bold text-amber-300">{ptDistillTemp.toFixed(1)}</span>
                      </div>
                      <input
                        type="range"
                        min={1.0}
                        max={8.0}
                        step={0.5}
                        value={ptDistillTemp}
                        onChange={(e) => {
                          const v = parseFloat(e.target.value);
                          setPtDistillTemp(v);
                          runCompressionSim(v, ptDistillAlpha, ptPruningSparsity, ptQuantBits, ptQuantSymmetric, ptHeadPruningRatio, ptMlpPruningRatio);
                        }}
                        className="w-full accent-amber-500 cursor-pointer"
                      />
                    </div>

                    <div>
                      <div className="flex justify-between text-xs mb-1">
                        <span className="text-slate-300">Soft Loss Ağırlığı (α):</span>
                        <span className="font-mono font-bold text-amber-300">{ptDistillAlpha.toFixed(2)}</span>
                      </div>
                      <input
                        type="range"
                        min={0.1}
                        max={0.95}
                        step={0.05}
                        value={ptDistillAlpha}
                        onChange={(e) => {
                          const v = parseFloat(e.target.value);
                          setPtDistillAlpha(v);
                          runCompressionSim(ptDistillTemp, v, ptPruningSparsity, ptQuantBits, ptQuantSymmetric, ptHeadPruningRatio, ptMlpPruningRatio);
                        }}
                        className="w-full accent-amber-500 cursor-pointer"
                      />
                    </div>

                    {ptCompressionResult && (
                      <div className="p-3 rounded-lg bg-slate-900 border border-slate-800 text-xs space-y-1">
                        <div className="flex justify-between text-slate-300">
                          <span>Toplam KD Kaybı:</span>
                          <span className="font-mono text-amber-300 font-bold">{ptCompressionResult.distillation.total_distillation_loss}</span>
                        </div>
                        <div className="flex justify-between text-slate-400 text-[11px]">
                          <span>Hard CE / Soft KL:</span>
                          <span className="font-mono">{ptCompressionResult.distillation.hard_ce_loss} / {ptCompressionResult.distillation.soft_kl_loss}</span>
                        </div>
                      </div>
                    )}
                  </div>

                  {/* Column 2: Weight Pruning */}
                  <div className="glass-panel p-5 rounded-xl border border-slate-800 space-y-3">
                    <h4 className="text-xs font-bold text-rose-400 uppercase tracking-wider flex items-center space-x-1.5">
                      <Scissors className="w-4 h-4" />
                      <span>2. Weight Pruning</span>
                    </h4>
                    <p className="text-xs text-slate-400">
                      Önemsiz ağırlıklar sıfırlanır (Unstructured) veya dikkat başlıkları/MLP kanalları kaldırılır (Structured).
                    </p>

                    <div>
                      <div className="flex justify-between text-xs mb-1">
                        <span className="text-slate-300">Hedef Seyreklik (Sparsity):</span>
                        <span className="font-mono font-bold text-rose-300">%{ptPruningSparsity.toFixed(0)}</span>
                      </div>
                      <input
                        type="range"
                        min={10}
                        max={80}
                        step={5}
                        value={ptPruningSparsity}
                        onChange={(e) => {
                          const v = parseFloat(e.target.value);
                          setPtPruningSparsity(v);
                          runCompressionSim(ptDistillTemp, ptDistillAlpha, v, ptQuantBits, ptQuantSymmetric, ptHeadPruningRatio, ptMlpPruningRatio);
                        }}
                        className="w-full accent-rose-500 cursor-pointer"
                      />
                    </div>

                    <div>
                      <div className="flex justify-between text-xs mb-1">
                        <span className="text-slate-300">Structured Head Budama:</span>
                        <span className="font-mono font-bold text-rose-300">%{Math.round(ptHeadPruningRatio * 100)}</span>
                      </div>
                      <input
                        type="range"
                        min={0.0}
                        max={0.50}
                        step={0.05}
                        value={ptHeadPruningRatio}
                        onChange={(e) => {
                          const v = parseFloat(e.target.value);
                          setPtHeadPruningRatio(v);
                          runCompressionSim(ptDistillTemp, ptDistillAlpha, ptPruningSparsity, ptQuantBits, ptQuantSymmetric, v, ptMlpPruningRatio);
                        }}
                        className="w-full accent-rose-500 cursor-pointer"
                      />
                    </div>

                    {ptCompressionResult && (
                      <div className="p-3 rounded-lg bg-slate-900 border border-slate-800 text-xs space-y-1">
                        <div className="flex justify-between text-slate-300">
                          <span>Dense GEMM Hızlanma:</span>
                          <span className="font-mono text-emerald-400 font-bold">{ptCompressionResult.structured_pruning.dense_kernel_speedup}x</span>
                        </div>
                        <div className="flex justify-between text-slate-400 text-[11px]">
                          <span>Kalıcı Parametre Düşüşü:</span>
                          <span className="font-mono">%{ptCompressionResult.structured_pruning.parameter_reduction_pct}</span>
                        </div>
                      </div>
                    )}
                  </div>

                  {/* Column 3: Quantization */}
                  <div className="glass-panel p-5 rounded-xl border border-slate-800 space-y-3">
                    <h4 className="text-xs font-bold text-teal-400 uppercase tracking-wider flex items-center space-x-1.5">
                      <Sliders className="w-4 h-4" />
                      <span>3. Uniform PTQ (INT8 / INT4)</span>
                    </h4>
                    <p className="text-xs text-slate-400">
                      Float ağırlıklar tam sayı seviyelerine eşlenir; VRAM 2x-4x azalır.
                    </p>

                    <div>
                      <label className="text-xs text-slate-300 block mb-1">Bit Genişliği (Bitwidth):</label>
                      <div className="grid grid-cols-2 gap-2">
                        {[8, 4].map((b) => (
                          <button
                            key={b}
                            onClick={() => {
                              setPtQuantBits(b);
                              runCompressionSim(ptDistillTemp, ptDistillAlpha, ptPruningSparsity, b, ptQuantSymmetric, ptHeadPruningRatio, ptMlpPruningRatio);
                            }}
                            className={`py-1.5 rounded-lg text-xs font-bold font-mono transition-all border ${
                              ptQuantBits === b
                                ? 'bg-teal-600 text-white border-teal-500 shadow-md shadow-teal-600/30'
                                : 'bg-slate-900 text-slate-400 border-slate-800 hover:border-slate-700'
                            }`}
                          >
                            INT{b} PTQ
                          </button>
                        ))}
                      </div>
                    </div>

                    <div className="flex items-center justify-between text-xs pt-1">
                      <span className="text-slate-300">Simetrik Kuantizasyon:</span>
                      <button
                        onClick={() => {
                          const s = !ptQuantSymmetric;
                          setPtQuantSymmetric(s);
                          runCompressionSim(ptDistillTemp, ptDistillAlpha, ptPruningSparsity, ptQuantBits, s, ptHeadPruningRatio, ptMlpPruningRatio);
                        }}
                        className={`px-3 py-1 rounded text-[11px] font-semibold border ${
                          ptQuantSymmetric
                            ? 'bg-teal-500/20 text-teal-300 border-teal-500/30'
                            : 'bg-slate-800 text-slate-400 border-slate-700'
                        }`}
                      >
                        {ptQuantSymmetric ? 'Simetrik (Z=0)' : 'Asimetrik (Affine)'}
                      </button>
                    </div>

                    {ptCompressionResult && (
                      <div className="p-3 rounded-lg bg-slate-900 border border-slate-800 text-xs space-y-1">
                        <div className="flex justify-between text-slate-300">
                          <span>Sinyal/Gürültü (SQNR):</span>
                          <span className="font-mono text-cyan-300 font-bold">{ptCompressionResult.quantization.sqnr_db} dB</span>
                        </div>
                        <div className="flex justify-between text-slate-400 text-[11px]">
                          <span>Sıkıştırma Oranı:</span>
                          <span className="font-mono text-emerald-400 font-bold">{ptCompressionResult.quantization.compression_ratio} (-%{ptCompressionResult.quantization.memory_reduction_pct})</span>
                        </div>
                      </div>
                    )}
                  </div>
                </div>

                {/* Comparative Formats Catalog Matrix */}
                {ptCompressionResult && (
                  <div className="glass-panel p-5 rounded-xl border border-slate-800">
                    <h4 className="text-xs font-semibold text-slate-200 mb-3 flex items-center space-x-2">
                      <Table className="w-4 h-4 text-teal-400" />
                      <span>7B Model İçin Kuantizasyon Formatları Karşılaştırması</span>
                    </h4>
                    <div className="overflow-x-auto rounded-lg border border-slate-800">
                      <table className="w-full text-left text-xs font-mono">
                        <thead className="bg-slate-900/90 text-slate-400">
                          <tr>
                            <th className="py-2.5 px-3">Format</th>
                            <th className="py-2.5 px-3">Hassasiyet</th>
                            <th className="py-2.5 px-3">Byte / Param</th>
                            <th className="py-2.5 px-3">7B Model VRAM</th>
                            <th className="py-2.5 px-3">Kalite Kaybı</th>
                            <th className="py-2.5 px-3">Çıkarım Hızı</th>
                            <th className="py-2.5 px-3">Metodoloji</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-800/50">
                          {ptCompressionResult.formats_catalog.map((fmt: any, fidx: number) => (
                            <tr key={fidx} className="hover:bg-slate-800/40">
                              <td className="py-2 px-3 font-bold text-white font-sans">{fmt.format}</td>
                              <td className="py-2 px-3 text-cyan-300">{fmt.bits}-bit</td>
                              <td className="py-2 px-3 text-slate-300">{fmt.bytes_per_param} B</td>
                              <td className="py-2 px-3 font-bold text-emerald-400">{fmt.vram_gb} GB</td>
                              <td className="py-2 px-3 text-amber-300">{fmt.quality_loss}</td>
                              <td className="py-2 px-3 text-purple-300">{fmt.speedup}</td>
                              <td className="py-2 px-3 text-slate-400 font-sans text-[11px]">{fmt.method}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
  );
}
