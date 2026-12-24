'use client';

import React from 'react';
import {
  Activity,
  Box,
  Database,
  Gauge,
  Play,
  RefreshCw,
  Server,
  Sliders,
  Sparkles,
  Split,
  Table,
  Zap
} from 'lucide-react';

export function ServingTab({ ctx }: { ctx: any }) {
  const {
    batchingMaxSlots,
    batchingResult,
    beamLengthAlpha,
    beamSearchResult,
    beamWidth,
    infBatchSize,
    infBlockSize,
    infModels,
    kvCacheResult,
    prefillDecodeResult,
    runBeamSearchSim,
    runContinuousBatchingSim,
    runKVCacheAnalyze,
    runSamplingSim,
    runStreamingSim,
    sampleMinP,
    sampleRepPenalty,
    sampleTemp,
    sampleTopK,
    sampleTopP,
    samplingResult,
    selectedInfModelKey,
    servingRuntimes,
    servingSubTab,
    setBatchingMaxSlots,
    setBeamLengthAlpha,
    setBeamWidth,
    setInfBatchSize,
    setSampleMinP,
    setSampleRepPenalty,
    setSampleTemp,
    setSampleTopK,
    setSampleTopP,
    setSelectedInfModelKey,
    setServingSubTab,
    setStreamPrompt,
    streamLoading,
    streamPrompt,
    streamResult,
  } = ctx;

  return (
          <div className="space-y-6 animate-fadeIn">
            {/* Header Title Card */}
            <div className="glass-panel p-6 rounded-2xl border border-cyan-500/30 bg-gradient-to-r from-cyan-950/40 via-surface to-slate-900 shadow-xl relative overflow-hidden">
              <div className="absolute -right-8 -top-8 w-48 h-48 bg-cyan-500/10 rounded-full blur-3xl pointer-events-none" />
              <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 relative z-10">
                <div className="flex items-center space-x-3.5">
                  <div className="w-12 h-12 rounded-xl bg-cyan-500/20 border border-cyan-500/30 flex items-center justify-center text-cyan-400 shadow-inner">
                    <Server className="w-6 h-6" />
                  </div>
                  <div>
                    <div className="flex items-center space-x-2">
                      <h2 className="text-xl font-bold tracking-tight text-white">
                        Inference & Serving Lab
                      </h2>
                      <span className="text-xs px-2.5 py-0.5 rounded-full bg-cyan-500/20 text-cyan-300 font-semibold border border-cyan-500/30">
                        Bölüm 33.2 - 33.4 • Faz 16
                      </span>
                    </div>
                    <p className="text-xs text-slate-400 mt-1 max-w-3xl">
                      LLM çıkarım ve servis mimarisinin kalbi: Prefill vs Decode fiziksel fazları, PagedAttention ile KV Cache yönetimi,
                      Top-K/Top-P/Min-P sampling, Continuous (Iteration-Level) Batching ve Runtime karşılaştırmaları.
                    </p>
                  </div>
                </div>

                {/* Subtab Navigation Pills */}
                <div className="flex items-center bg-slate-900/80 p-1 rounded-xl border border-slate-800 text-xs font-medium flex-wrap gap-1">
                  <button
                    id="tab-inf-kvcache"
                    onClick={() => setServingSubTab('kv_cache')}
                    className={`px-3 py-1.5 rounded-lg transition-all flex items-center space-x-1.5 ${
                      servingSubTab === 'kv_cache'
                        ? 'bg-cyan-600 text-white shadow-md shadow-cyan-600/30'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    <Database className="w-3.5 h-3.5" />
                    <span>Prefill & KV Cache</span>
                  </button>
                  <button
                    id="tab-inf-sampling"
                    onClick={() => setServingSubTab('sampling')}
                    className={`px-3 py-1.5 rounded-lg transition-all flex items-center space-x-1.5 ${
                      servingSubTab === 'sampling'
                        ? 'bg-cyan-600 text-white shadow-md shadow-cyan-600/30'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    <Sliders className="w-3.5 h-3.5" />
                    <span>Sampling & Decoding</span>
                  </button>
                  <button
                    id="tab-inf-beam"
                    onClick={() => setServingSubTab('beam_search')}
                    className={`px-3 py-1.5 rounded-lg transition-all flex items-center space-x-1.5 ${
                      servingSubTab === 'beam_search'
                        ? 'bg-cyan-600 text-white shadow-md shadow-cyan-600/30'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    <Split className="w-3.5 h-3.5" />
                    <span>Beam Search Tree</span>
                  </button>
                  <button
                    id="tab-inf-batching"
                    onClick={() => setServingSubTab('continuous_batching')}
                    className={`px-3 py-1.5 rounded-lg transition-all flex items-center space-x-1.5 ${
                      servingSubTab === 'continuous_batching'
                        ? 'bg-cyan-600 text-white shadow-md shadow-cyan-600/30'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    <Zap className="w-3.5 h-3.5" />
                    <span>Continuous Batching</span>
                  </button>
                  <button
                    id="tab-inf-runtimes"
                    onClick={() => setServingSubTab('runtimes_metrics')}
                    className={`px-3 py-1.5 rounded-lg transition-all flex items-center space-x-1.5 ${
                      servingSubTab === 'runtimes_metrics'
                        ? 'bg-cyan-600 text-white shadow-md shadow-cyan-600/30'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    <Gauge className="w-3.5 h-3.5" />
                    <span>Serving Metrics & Runtimes</span>
                  </button>
                </div>
              </div>
            </div>

            {/* SUBTAB 1: PREFILL VS DECODE & PAGED KV CACHE */}
            {servingSubTab === 'kv_cache' && (
              <div className="space-y-6">
                {/* Prefill vs Decode Physics Cards */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  {/* Prefill Phase Card */}
                  <div className="glass-panel p-5 rounded-xl border border-blue-500/30 bg-blue-950/20 flex flex-col justify-between">
                    <div>
                      <div className="flex items-center justify-between mb-2">
                        <span className="font-bold text-white text-base flex items-center space-x-2">
                          <span className="w-3 h-3 rounded-full bg-blue-400 animate-pulse" />
                          <span>1. Prefill Aşaması (Prompt Processing)</span>
                        </span>
                        <span className="text-[10px] px-2 py-0.5 rounded bg-blue-500/20 text-blue-300 font-mono font-bold">
                          COMPUTE-BOUND
                        </span>
                      </div>
                      <p className="text-xs text-blue-200/80 mb-3 leading-relaxed">
                        Kullanıcının girdiği prompt token'larının tamamı paralel olarak matris çarpımlarına (GEMM) sokulur.
                        İlk token üretilir ve TTFT (Time To First Token) süresini belirler.
                      </p>
                      {prefillDecodeResult && (
                        <div className="space-y-2 text-xs font-mono bg-black/40 p-3 rounded-lg border border-blue-500/20 mb-3">
                          <div className="flex justify-between text-slate-300">
                            <span>Aritmetik Yoğunluk:</span>
                            <span className="text-cyan-300 font-bold">{prefillDecodeResult.prefill.arithmetic_intensity_flops_byte} FLOPs/Byte</span>
                          </div>
                          <div className="flex justify-between text-slate-300">
                            <span>Toplam Prefill FLOPs:</span>
                            <span className="text-blue-300 font-bold">{prefillDecodeResult.prefill.flops_tflops} TFLOPs</span>
                          </div>
                          <div className="flex justify-between text-slate-300">
                            <span>TTFT Gecikmesi:</span>
                            <span className="text-emerald-400 font-bold">{prefillDecodeResult.prefill.ttft_ms} ms</span>
                          </div>
                          <div className="flex justify-between text-slate-300">
                            <span>Prefill Hızı:</span>
                            <span className="text-teal-300 font-bold">{prefillDecodeResult.prefill.prefill_speed_tok_sec} token/s</span>
                          </div>
                        </div>
                      )}
                    </div>
                    <div className="text-[11px] text-slate-400 pt-2 border-t border-blue-500/20">
                      💡 <strong>Optimizasyon:</strong> FlashAttention tiling, Chunked Prefill ve Tensor Core GEMM.
                    </div>
                  </div>

                  {/* Decode Phase Card */}
                  <div className="glass-panel p-5 rounded-xl border border-amber-500/30 bg-amber-950/20 flex flex-col justify-between">
                    <div>
                      <div className="flex items-center justify-between mb-2">
                        <span className="font-bold text-white text-base flex items-center space-x-2">
                          <span className="w-3 h-3 rounded-full bg-amber-400 animate-pulse" />
                          <span>2. Decode Aşaması (Autoregressive Generation)</span>
                        </span>
                        <span className="text-[10px] px-2 py-0.5 rounded bg-amber-500/20 text-amber-300 font-mono font-bold">
                          MEMORY BANDWIDTH-BOUND
                        </span>
                      </div>
                      <p className="text-xs text-amber-200/80 mb-3 leading-relaxed">
                        Her adımda sadece 1 yeni token üretilir. Ancak bu tek token için tüm model ağırlıklarının ({prefillDecodeResult?.model_weights_gb || 16} GB)
                        VRAM'den GPU çekirdeklerine baştan aktarılması gerekir!
                      </p>
                      {prefillDecodeResult && (
                        <div className="space-y-2 text-xs font-mono bg-black/40 p-3 rounded-lg border border-amber-500/20 mb-3">
                          <div className="flex justify-between text-slate-300">
                            <span>Aritmetik Yoğunluk:</span>
                            <span className="text-amber-300 font-bold">{prefillDecodeResult.decode.arithmetic_intensity_flops_byte} FLOPs/Byte (Aşırı Düşük)</span>
                          </div>
                          <div className="flex justify-between text-slate-300">
                            <span>Token Başına Maliyet:</span>
                            <span className="text-amber-300 font-bold">{prefillDecodeResult.decode.flops_per_token_gflops} GFLOPs</span>
                          </div>
                          <div className="flex justify-between text-slate-300">
                            <span>Inter-Token Latency (ITL):</span>
                            <span className="text-emerald-400 font-bold">{prefillDecodeResult.decode.itl_ms} ms / token</span>
                          </div>
                          <div className="flex justify-between text-slate-300">
                            <span>Decode Hızı:</span>
                            <span className="text-teal-300 font-bold">{prefillDecodeResult.decode.decode_speed_tok_sec} token/s</span>
                          </div>
                        </div>
                      )}
                    </div>
                    <div className="text-[11px] text-slate-400 pt-2 border-t border-amber-500/20">
                      💡 <strong>Optimizasyon:</strong> Speculative Decoding, KV Cache Kuantizasyonu (FP8/INT4) ve HBM Bant Genişliği.
                    </div>
                  </div>
                </div>

                {/* KV Cache Scaling & PagedAttention Controls */}
                <div className="glass-panel p-5 rounded-xl border border-slate-800 space-y-4">
                  <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
                    <div className="flex items-center space-x-2">
                      <Database className="w-4 h-4 text-cyan-400" />
                      <h3 className="text-sm font-semibold text-slate-200">
                        KV Cache Bellek Ölçeklenmesi: MHA vs GQA vs MQA
                      </h3>
                    </div>

                    <div className="flex items-center space-x-3 text-xs">
                      <div className="flex items-center space-x-1.5">
                        <span className="text-slate-400">Model:</span>
                        <select
                          value={selectedInfModelKey}
                          onChange={(e) => {
                            setSelectedInfModelKey(e.target.value);
                            runKVCacheAnalyze(e.target.value, infBatchSize, infBlockSize);
                          }}
                          className="bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1 text-white font-mono"
                        >
                          {Object.keys(infModels).map((k) => (
                            <option key={k} value={k}>
                              {infModels[k].name} ({infModels[k].attention_type.split(' ')[0]})
                            </option>
                          ))}
                        </select>
                      </div>

                      <div className="flex items-center space-x-1.5">
                        <span className="text-slate-400">Batch Size:</span>
                        <select
                          value={infBatchSize}
                          onChange={(e) => {
                            const b = parseInt(e.target.value);
                            setInfBatchSize(b);
                            runKVCacheAnalyze(selectedInfModelKey, b, infBlockSize);
                          }}
                          className="bg-slate-900 border border-slate-700 rounded-lg px-2 py-1 text-white font-mono"
                        >
                          <option value="1">1 (Single)</option>
                          <option value="4">4 (Light)</option>
                          <option value="16">16 (Server)</option>
                          <option value="32">32 (High)</option>
                        </select>
                      </div>
                    </div>
                  </div>

                  {/* Footprint Scaling Table */}
                  {kvCacheResult && (
                    <div className="space-y-4">
                      <div className="overflow-x-auto rounded-lg border border-slate-800">
                        <table className="w-full text-left text-xs font-mono">
                          <thead className="bg-slate-900/90 text-slate-400">
                            <tr>
                              <th className="py-2 px-3">Context Boyu</th>
                              <th className="py-2 px-3">Batch</th>
                              <th className="py-2 px-3">Toplam Token</th>
                              <th className="py-2 px-3">Model KV Cache</th>
                              <th className="py-2 px-3">MHA Eşdeğeri</th>
                              <th className="py-2 px-3">MQA Eşdeğeri</th>
                              <th className="py-2 px-3">GQA Tasarrufu</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-800/50">
                            {kvCacheResult.footprint.scaling_table.map((row: any, idx: number) => (
                              <tr key={idx} className="hover:bg-slate-800/40">
                                <td className="py-1.5 px-3 text-cyan-300 font-bold">{row.seq_len.toLocaleString()} tok</td>
                                <td className="py-1.5 px-3 text-slate-300">{row.batch_size}</td>
                                <td className="py-1.5 px-3 text-slate-400">{row.total_tokens.toLocaleString()}</td>
                                <td className="py-1.5 px-3 text-emerald-400 font-bold">{row.kv_cache_gb} GB</td>
                                <td className="py-1.5 px-3 text-rose-300">{row.mha_equivalent_gb} GB</td>
                                <td className="py-1.5 px-3 text-teal-300">{row.mqa_equivalent_gb} GB</td>
                                <td className="py-1.5 px-3 text-emerald-300">-%{row.gqa_savings_vs_mha_pct}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>

                      {/* PagedAttention Block Simulator Box */}
                      <div className="p-4 rounded-xl border border-teal-500/30 bg-teal-950/20 space-y-3">
                        <div className="flex items-center justify-between">
                          <span className="font-semibold text-xs text-teal-300 flex items-center space-x-1.5">
                            <Sparkles className="w-4 h-4 text-teal-400" />
                            <span>vLLM PagedAttention Blok Tahsisi (Block Size = {kvCacheResult.paged_attention.block_size} token)</span>
                          </span>
                          <span className="text-xs font-bold text-emerald-400">
                            Tasarruf: %{kvCacheResult.paged_attention.summary.vram_saved_by_paged_attention_pct} VRAM
                          </span>
                        </div>

                        <div className="grid grid-cols-1 md:grid-cols-4 gap-3 text-xs">
                          {kvCacheResult.paged_attention.requests.map((req: any, ridx: number) => (
                            <div key={ridx} className="p-3 rounded-lg bg-slate-900 border border-slate-800 space-y-1">
                              <div className="flex justify-between font-bold text-white">
                                <span>{req.request_id}</span>
                                <span className="text-cyan-300">{req.prompt_tokens} token</span>
                              </div>
                              <div className="text-[11px] text-slate-400 flex justify-between">
                                <span>Paged Blok:</span>
                                <span className="text-emerald-400 font-mono font-bold">{req.paged_allocated_blocks} blok ({req.paged_allocated_mb} MB)</span>
                              </div>
                              <div className="text-[11px] text-slate-400 flex justify-between">
                                <span>Contiguous:</span>
                                <span className="text-rose-400 font-mono line-through">{req.contiguous_reserved_blocks} blok ({req.contiguous_reserved_mb} MB)</span>
                              </div>
                              <div className="text-[10px] text-slate-500 pt-1 border-t border-slate-800">
                                Dahili Parçalanma: {req.internal_fragmentation_tokens} tok (%{req.internal_fragmentation_pct})
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* SUBTAB 2: SAMPLING & DECODING STRATEGIES */}
            {servingSubTab === 'sampling' && (
              <div className="space-y-6">
                {/* Sampling Controls Grid */}
                <div className="glass-panel p-5 rounded-xl border border-slate-800 grid grid-cols-1 md:grid-cols-5 gap-4">
                  {/* Temperature */}
                  <div>
                    <div className="flex justify-between text-xs mb-1">
                      <span className="font-semibold text-slate-300">Sıcaklık (Temp)</span>
                      <span className="font-mono font-bold text-cyan-300">{sampleTemp.toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min={0.0}
                      max={2.0}
                      step={0.05}
                      value={sampleTemp}
                      onChange={(e) => {
                        const v = parseFloat(e.target.value);
                        setSampleTemp(v);
                        runSamplingSim(v, sampleTopK, sampleTopP, sampleMinP, sampleRepPenalty);
                      }}
                      className="w-full accent-cyan-500 cursor-pointer"
                    />
                    <span className="text-[10px] text-slate-400">
                      {sampleTemp < 0.1 ? 'ArgMax (Greedy)' : sampleTemp <= 0.8 ? 'Dengeli / Odaklı' : 'Yüksek Yaratıcılık'}
                    </span>
                  </div>

                  {/* Top-K */}
                  <div>
                    <div className="flex justify-between text-xs mb-1">
                      <span className="font-semibold text-slate-300">Top-K</span>
                      <span className="font-mono font-bold text-cyan-300">{sampleTopK}</span>
                    </div>
                    <input
                      type="range"
                      min={1}
                      max={80}
                      step={1}
                      value={sampleTopK}
                      onChange={(e) => {
                        const v = parseInt(e.target.value);
                        setSampleTopK(v);
                        runSamplingSim(sampleTemp, v, sampleTopP, sampleMinP, sampleRepPenalty);
                      }}
                      className="w-full accent-cyan-500 cursor-pointer"
                    />
                    <span className="text-[10px] text-slate-400">En yüksek K logit tutulur</span>
                  </div>

                  {/* Top-P (Nucleus) */}
                  <div>
                    <div className="flex justify-between text-xs mb-1">
                      <span className="font-semibold text-slate-300">Top-P (Nucleus)</span>
                      <span className="font-mono font-bold text-cyan-300">{sampleTopP.toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min={0.1}
                      max={1.0}
                      step={0.05}
                      value={sampleTopP}
                      onChange={(e) => {
                        const v = parseFloat(e.target.value);
                        setSampleTopP(v);
                        runSamplingSim(sampleTemp, sampleTopK, v, sampleMinP, sampleRepPenalty);
                      }}
                      className="w-full accent-cyan-500 cursor-pointer"
                    />
                    <span className="text-[10px] text-slate-400">Kümülatif kütle eşiği</span>
                  </div>

                  {/* Min-P */}
                  <div>
                    <div className="flex justify-between text-xs mb-1">
                      <span className="font-semibold text-slate-300">Min-P</span>
                      <span className="font-mono font-bold text-cyan-300">{sampleMinP.toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min={0.0}
                      max={0.30}
                      step={0.01}
                      value={sampleMinP}
                      onChange={(e) => {
                        const v = parseFloat(e.target.value);
                        setSampleMinP(v);
                        runSamplingSim(sampleTemp, sampleTopK, sampleTopP, v, sampleRepPenalty);
                      }}
                      className="w-full accent-cyan-500 cursor-pointer"
                    />
                    <span className="text-[10px] text-slate-400">p &gt; min_p * max_p</span>
                  </div>

                  {/* Repetition Penalty */}
                  <div>
                    <div className="flex justify-between text-xs mb-1">
                      <span className="font-semibold text-slate-300">Tekrar Cezası (θ)</span>
                      <span className="font-mono font-bold text-cyan-300">{sampleRepPenalty.toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min={1.0}
                      max={1.50}
                      step={0.05}
                      value={sampleRepPenalty}
                      onChange={(e) => {
                        const v = parseFloat(e.target.value);
                        setSampleRepPenalty(v);
                        runSamplingSim(sampleTemp, sampleTopK, sampleTopP, sampleMinP, v);
                      }}
                      className="w-full accent-cyan-500 cursor-pointer"
                    />
                    <span className="text-[10px] text-slate-400">Daha önce geçen kelimeler</span>
                  </div>
                </div>

                {/* Sampling Result & Token Candidates Table */}
                {samplingResult && (
                  <div className="space-y-4">
                    {/* Selected Token Banner */}
                    <div className="glass-panel p-4 rounded-xl border border-cyan-500/30 bg-cyan-950/20 flex flex-col md:flex-row md:items-center justify-between gap-3">
                      <div className="flex items-center space-x-3">
                        <div className="w-10 h-10 rounded-lg bg-cyan-500/20 flex items-center justify-center text-cyan-300 font-bold font-mono">
                          {samplingResult.selected_token.token_id}
                        </div>
                        <div>
                          <div className="text-xs text-slate-400">Seçilen Token ({samplingResult.sampling_mode})</div>
                          <div className="text-lg font-bold text-white font-mono">
                            "{samplingResult.selected_token.token_str}"
                            <span className="ml-2 text-xs font-semibold px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">
                              Olasılık: %{(samplingResult.selected_token.probability * 100).toFixed(1)}
                            </span>
                          </div>
                        </div>
                      </div>
                      <div className="text-xs text-slate-400 max-w-xl">
                        {samplingResult.pedagogical_insight}
                      </div>
                    </div>

                    {/* Candidate Probabilities Table */}
                    <div className="glass-panel p-5 rounded-xl border border-slate-800">
                      <h4 className="text-xs font-semibold text-slate-200 mb-3 flex items-center justify-between">
                        <span>Aday Token Olasılık Dağılımı ve Filtreleme Durumu</span>
                        <span className="text-[10px] font-mono text-cyan-400">
                          {samplingResult.active_candidates_count} / {samplingResult.total_vocab_size} Aday Aktif
                        </span>
                      </h4>

                      <div className="overflow-x-auto rounded-lg border border-slate-800">
                        <table className="w-full text-left text-xs font-mono">
                          <thead className="bg-slate-900/90 text-slate-400">
                            <tr>
                              <th className="py-2 px-3">Token</th>
                              <th className="py-2 px-3">Ham Logit</th>
                              <th className="py-2 px-3">Ham Olasılık</th>
                              <th className="py-2 px-3">Tekrar Durumu</th>
                              <th className="py-2 px-3">Son Olasılık</th>
                              <th className="py-2 px-3">Durum</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-800/50">
                            {samplingResult.tokens.map((t: any, idx: number) => (
                              <tr
                                key={idx}
                                className={`transition-all ${
                                  t.is_selected
                                    ? 'bg-cyan-950/40 font-bold'
                                    : t.is_filtered_out
                                    ? 'opacity-40 bg-slate-900/30'
                                    : 'hover:bg-slate-800/30'
                                }`}
                              >
                                <td className="py-2 px-3 text-white">
                                  <span className="px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 mr-2 text-[10px]">
                                    {t.token_id}
                                  </span>
                                  "{t.token_str}"
                                </td>
                                <td className="py-2 px-3 text-slate-300">{t.raw_logit}</td>
                                <td className="py-2 px-3 text-slate-400">%{(t.raw_prob * 100).toFixed(1)}</td>
                                <td className="py-2 px-3">
                                  {t.is_repeated_in_context ? (
                                    <span className="text-[10px] px-1.5 py-0.5 rounded bg-rose-500/20 text-rose-300">
                                      Cezalandırıldı (Logit: {t.penalized_logit})
                                    </span>
                                  ) : (
                                    <span className="text-[10px] text-slate-500">-</span>
                                  )}
                                </td>
                                <td className="py-2 px-3 font-bold text-emerald-400">
                                  {t.is_filtered_out ? '0.0%' : `%${(t.final_prob * 100).toFixed(1)}`}
                                </td>
                                <td className="py-2 px-3">
                                  {t.is_selected ? (
                                    <span className="text-[10px] px-2 py-0.5 rounded bg-cyan-500/20 text-cyan-300 border border-cyan-500/30">
                                      ★ SEÇİLDİ
                                    </span>
                                  ) : t.is_filtered_out ? (
                                    <span className="text-[10px] text-rose-400">Filtrelendi (-inf)</span>
                                  ) : (
                                    <span className="text-[10px] text-slate-400">Aday</span>
                                  )}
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
            )}

            {/* SUBTAB 3: BEAM SEARCH TREE */}
            {servingSubTab === 'beam_search' && (
              <div className="space-y-6">
                {/* Beam Search Controls */}
                <div className="glass-panel p-5 rounded-xl border border-slate-800 flex flex-col md:flex-row md:items-center justify-between gap-4">
                  <div className="flex items-center space-x-3 text-xs">
                    <div>
                      <span className="text-slate-300 font-semibold block mb-1">Beam Genişliği (B):</span>
                      <div className="flex space-x-1.5">
                        {[2, 3, 4, 5].map((b) => (
                          <button
                            key={b}
                            onClick={() => {
                              setBeamWidth(b);
                              runBeamSearchSim(b, beamLengthAlpha);
                            }}
                            className={`px-3 py-1 rounded-lg font-mono font-bold transition-all border ${
                              beamWidth === b
                                ? 'bg-cyan-600 text-white border-cyan-500'
                                : 'bg-slate-900 text-slate-400 border-slate-800 hover:border-slate-700'
                            }`}
                          >
                            B={b}
                          </button>
                        ))}
                      </div>
                    </div>

                    <div className="ml-4">
                      <div className="flex justify-between text-xs mb-1">
                        <span className="text-slate-300 font-semibold">Uzunluk Cezası (α):</span>
                        <span className="font-mono font-bold text-cyan-300">{beamLengthAlpha.toFixed(2)}</span>
                      </div>
                      <input
                        type="range"
                        min={0.0}
                        max={1.0}
                        step={0.1}
                        value={beamLengthAlpha}
                        onChange={(e) => {
                          const v = parseFloat(e.target.value);
                          setBeamLengthAlpha(v);
                          runBeamSearchSim(beamWidth, v);
                        }}
                        className="w-36 accent-cyan-500 cursor-pointer"
                      />
                    </div>
                  </div>

                  {beamSearchResult && (
                    <div className="p-3 rounded-lg bg-cyan-950/30 border border-cyan-500/30 text-xs">
                      <span className="text-slate-400">En İyi Dizi: </span>
                      <strong className="text-cyan-300 font-mono text-sm">"{beamSearchResult.best_sequence}"</strong>
                      <span className="ml-2 text-slate-400 font-mono">(Skor: {beamSearchResult.best_score})</span>
                    </div>
                  )}
                </div>

                {/* Step-by-Step Beam Tree Cards */}
                {beamSearchResult && (
                  <div className="space-y-4">
                    <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                      {beamSearchResult.step_traces.map((trace: any, sidx: number) => (
                        <div key={sidx} className="glass-panel p-4 rounded-xl border border-slate-800 space-y-3">
                          <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                            <span className="font-bold text-xs text-white">Adım 0{trace.step} Genişlemesi</span>
                            <span className="text-[10px] px-2 py-0.5 rounded bg-cyan-500/20 text-cyan-300 font-mono">
                              Top {beamWidth} Beam
                            </span>
                          </div>

                          <div className="space-y-2">
                            {trace.active_beams.map((beam: any, bidx: number) => (
                              <div
                                key={bidx}
                                className={`p-2.5 rounded-lg border text-xs font-mono transition-all ${
                                  bidx === 0
                                    ? 'bg-emerald-950/30 border-emerald-500/40 text-emerald-200'
                                    : 'bg-slate-900 border-slate-800 text-slate-300'
                                }`}
                              >
                                <div className="flex justify-between items-center mb-1">
                                  <span className="font-bold font-sans truncate" title={beam.sequence}>
                                    "{beam.sequence}"
                                  </span>
                                  {bidx === 0 && (
                                    <span className="text-[9px] px-1.5 py-0.2 rounded bg-emerald-500/20 text-emerald-300">
                                      Lider
                                    </span>
                                  )}
                                </div>
                                <div className="flex justify-between text-[11px] text-slate-400">
                                  <span>LogP: {beam.cumulative_logp}</span>
                                  <span className="text-cyan-300 font-bold">Norm Skor: {beam.normalized_score}</span>
                                </div>
                              </div>
                            ))}
                          </div>
                        </div>
                      ))}
                    </div>

                    <div className="p-4 rounded-xl border border-slate-800 bg-slate-900/60 text-xs text-slate-400">
                      {beamSearchResult.explanation}
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* SUBTAB 4: CONTINUOUS BATCHING SIMULATOR */}
            {servingSubTab === 'continuous_batching' && (
              <div className="space-y-6">
                {/* Batching Comparison Top Banner */}
                {batchingResult && (
                  <div className="glass-panel p-5 rounded-xl border border-teal-500/30 bg-teal-950/20">
                    <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 mb-3">
                      <div className="flex items-center space-x-2">
                        <Zap className="w-5 h-5 text-teal-400" />
                        <h3 className="text-sm font-bold text-white">
                          Continuous Batching (Orca / vLLM) vs Static Batching Performans Karşılaştırması
                        </h3>
                      </div>
                      <div className="flex items-center space-x-2 text-xs">
                        <span className="text-slate-400">GPU Slot Kapasitesi:</span>
                        <div className="flex space-x-1">
                          {[2, 4, 8].map((s) => (
                            <button
                              key={s}
                              onClick={() => {
                                setBatchingMaxSlots(s);
                                runContinuousBatchingSim(s);
                              }}
                              className={`px-2.5 py-1 rounded text-xs font-mono font-bold border ${
                                batchingMaxSlots === s
                                  ? 'bg-teal-600 text-white border-teal-500'
                                  : 'bg-slate-900 text-slate-400 border-slate-800'
                              }`}
                            >
                              {s} Slot
                            </button>
                          ))}
                        </div>
                      </div>
                    </div>

                    {/* Comparative Stats Grid */}
                    <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-center mb-3">
                      <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
                        <div className="text-[11px] text-slate-400">Throughput Artışı</div>
                        <div className="text-xl font-bold text-emerald-400 font-mono">
                          {batchingResult.comparison.throughput_speedup}
                        </div>
                      </div>
                      <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
                        <div className="text-[11px] text-slate-400">Ortalama İstek Gecikmesi</div>
                        <div className="text-xl font-bold text-teal-400 font-mono">
                          -%{batchingResult.comparison.latency_reduction_pct}
                        </div>
                      </div>
                      <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
                        <div className="text-[11px] text-slate-400">Kazanılan İterasyon Adımı</div>
                        <div className="text-xl font-bold text-cyan-400 font-mono">
                          {batchingResult.comparison.steps_saved} Adım
                        </div>
                      </div>
                      <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
                        <div className="text-[11px] text-slate-400">GPU Kabarcık Tasarrufu</div>
                        <div className="text-xl font-bold text-amber-400 font-mono">
                          %{batchingResult.comparison.bubble_eliminated_pct}
                        </div>
                      </div>
                    </div>

                    <div className="text-xs text-slate-300">
                      {batchingResult.comparison.pedagogical_verdict}
                    </div>
                  </div>
                )}

                {/* Side-by-Side Execution Cards */}
                {batchingResult && (
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    {/* Static Batching Card */}
                    <div className="glass-panel p-5 rounded-xl border border-slate-800 space-y-3">
                      <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                        <span className="font-bold text-xs text-rose-300 flex items-center space-x-1.5">
                          <span className="w-2 h-2 rounded-full bg-rose-400" />
                          <span>Static Batching (Geleneksel)</span>
                        </span>
                        <span className="text-[10px] font-mono text-slate-400">
                          {batchingResult.static_batching.total_steps} İterasyon
                        </span>
                      </div>

                      <div className="space-y-1.5 text-xs">
                        <div className="flex justify-between text-slate-400">
                          <span>Ortalama İstek Gecikmesi:</span>
                          <span className="font-mono text-white">{batchingResult.static_batching.average_request_latency_steps} adım</span>
                        </div>
                        <div className="flex justify-between text-slate-400">
                          <span>GPU Kabarcık İsrafı (Bubbles):</span>
                          <span className="font-mono text-rose-400 font-bold">%{batchingResult.static_batching.bubble_waste_pct}</span>
                        </div>
                        <div className="flex justify-between text-slate-400">
                          <span>Throughput:</span>
                          <span className="font-mono text-slate-200">{batchingResult.static_batching.effective_throughput_tok_step} tok/adım</span>
                        </div>
                      </div>

                      {/* Request Breakdown */}
                      <div className="space-y-1.5 pt-2 border-t border-slate-800">
                        <div className="text-[11px] font-semibold text-slate-400">İstek Tamamlanma Çizelgesi:</div>
                        {batchingResult.static_batching.completed_requests.map((r: any, idx: number) => (
                          <div key={idx} className="p-2 rounded bg-slate-900 text-[11px] font-mono flex justify-between">
                            <span className="text-slate-300">{r.id}: {r.prompt_len} tok prompt + {r.target_gen_len} tok</span>
                            <span className="text-slate-400">Bitiş: {r.finish_step}. Adım</span>
                          </div>
                        ))}
                      </div>
                    </div>

                    {/* Continuous Batching Card */}
                    <div className="glass-panel p-5 rounded-xl border border-teal-500/30 bg-slate-900/40 space-y-3">
                      <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                        <span className="font-bold text-xs text-emerald-300 flex items-center space-x-1.5">
                          <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
                          <span>Continuous Batching (vLLM / Orca)</span>
                        </span>
                        <span className="text-[10px] font-mono text-emerald-300 font-bold">
                          {batchingResult.continuous_batching.total_steps} İterasyon ({batchingResult.comparison.throughput_speedup} Hızlı)
                        </span>
                      </div>

                      <div className="space-y-1.5 text-xs">
                        <div className="flex justify-between text-slate-400">
                          <span>Ortalama İstek Gecikmesi:</span>
                          <span className="font-mono text-emerald-300 font-bold">{batchingResult.continuous_batching.average_request_latency_steps} adım</span>
                        </div>
                        <div className="flex justify-between text-slate-400">
                          <span>GPU Kabarcık İsrafı (Bubbles):</span>
                          <span className="font-mono text-emerald-400 font-bold">%{batchingResult.continuous_batching.bubble_waste_pct}</span>
                        </div>
                        <div className="flex justify-between text-slate-400">
                          <span>Throughput:</span>
                          <span className="font-mono text-emerald-300 font-bold">{batchingResult.continuous_batching.effective_throughput_tok_step} tok/adım</span>
                        </div>
                      </div>

                      {/* Request Breakdown */}
                      <div className="space-y-1.5 pt-2 border-t border-slate-800">
                        <div className="text-[11px] font-semibold text-slate-400">Dinamik Slot Doldurma Çizelgesi:</div>
                        {batchingResult.continuous_batching.completed_requests.map((r: any, idx: number) => (
                          <div key={idx} className="p-2 rounded bg-slate-900 text-[11px] font-mono flex justify-between border border-teal-500/20">
                            <span className="text-teal-300 font-bold">{r.id}: {r.prompt_len} tok prompt + {r.target_gen_len} tok</span>
                            <span className="text-emerald-300">Başla: {r.start_step} • Bitiş: {r.finish_step}. Adım</span>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* SUBTAB 5: SERVING METRICS & RUNTIMES ATLAS */}
            {servingSubTab === 'runtimes_metrics' && (
              <div className="space-y-6">
                {/* Real-Time Token Streaming Emulator */}
                <div className="glass-panel p-5 rounded-xl border border-slate-800 space-y-4">
                  <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
                    <div className="flex items-center space-x-2">
                      <Activity className="w-4 h-4 text-cyan-400 animate-pulse" />
                      <h3 className="text-sm font-semibold text-white">
                        Server-Sent Events (SSE) Token Streaming Emülatörü
                      </h3>
                    </div>

                    <div className="flex items-center space-x-2">
                      <button
                        id="btn-run-stream-sim"
                        onClick={() => runStreamingSim(streamPrompt)}
                        disabled={streamLoading}
                        className="py-1.5 px-4 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white font-semibold text-xs transition-all shadow-md shadow-cyan-600/30 flex items-center space-x-1.5"
                      >
                        {streamLoading ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
                        <span>Streaming Başlat</span>
                      </button>
                    </div>
                  </div>

                  <input
                    type="text"
                    value={streamPrompt}
                    onChange={(e) => setStreamPrompt(e.target.value)}
                    className="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-xs text-white"
                  />

                  {/* Streaming Metrics Cards */}
                  {streamResult && (
                    <div className="space-y-4">
                      <div className="grid grid-cols-2 md:grid-cols-5 gap-3 text-center">
                        <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
                          <div className="text-[11px] text-slate-400">TTFT (First Token)</div>
                          <div className="text-lg font-bold text-blue-400 font-mono">
                            {streamResult.metrics.ttft_ms} ms
                          </div>
                        </div>
                        <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
                          <div className="text-[11px] text-slate-400">Ortalama ITL</div>
                          <div className="text-lg font-bold text-amber-400 font-mono">
                            {streamResult.metrics.average_itl_ms} ms
                          </div>
                        </div>
                        <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
                          <div className="text-[11px] text-slate-400">Gecikme P90</div>
                          <div className="text-lg font-bold text-purple-400 font-mono">
                            {streamResult.metrics.itl_p90_ms} ms
                          </div>
                        </div>
                        <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
                          <div className="text-[11px] text-slate-400">Gecikme P99</div>
                          <div className="text-lg font-bold text-rose-400 font-mono">
                            {streamResult.metrics.itl_p99_ms} ms
                          </div>
                        </div>
                        <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
                          <div className="text-[11px] text-slate-400">Üretim Hızı (TPS)</div>
                          <div className="text-lg font-bold text-emerald-400 font-mono">
                            {streamResult.metrics.generation_tps} tok/s
                          </div>
                        </div>
                      </div>

                      {/* Streamed Chunks Stream View */}
                      <div className="p-4 rounded-xl bg-black/60 border border-slate-800 font-mono text-xs text-slate-200">
                        <div className="text-[10px] text-slate-500 mb-2 font-sans flex justify-between">
                          <span>Canlı Token Akışı:</span>
                          <span>Toplam Süre: {streamResult.total_elapsed_ms} ms</span>
                        </div>
                        <div className="flex flex-wrap gap-1 leading-relaxed">
                          {streamResult.chunks_preview.map((c: any, cidx: number) => (
                            <span
                              key={cidx}
                              className={`px-1.5 py-0.5 rounded transition-all ${
                                c.is_first_token
                                  ? 'bg-blue-500/20 text-blue-300 border border-blue-500/30 font-bold'
                                  : 'bg-slate-800 text-slate-200'
                              }`}
                              title={`Adım: ${c.step} • Gecikme: ${c.delta_ms} ms`}
                            >
                              {c.token}
                            </span>
                          ))}
                        </div>
                      </div>
                    </div>
                  )}
                </div>

                {/* Runtime Comparison Matrix (Bölüm 33.4) */}
                <div className="glass-panel p-5 rounded-xl border border-slate-800 space-y-4">
                  <div className="flex items-center space-x-2">
                    <Server className="w-4 h-4 text-cyan-400" />
                    <h3 className="text-sm font-semibold text-white">
                      Inference Engine & Runtime Karşılaştırması (Bölüm 33.4)
                    </h3>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                    {servingRuntimes.map((rt: any) => (
                      <div
                        key={rt.id}
                        className="p-4 rounded-xl border border-slate-800 bg-slate-900/50 hover:border-slate-700 transition-all flex flex-col justify-between"
                      >
                        <div>
                          <div className="flex items-center justify-between mb-2">
                            <span className="font-bold text-sm text-white">{rt.name}</span>
                            <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-cyan-500/20 text-cyan-300 border border-cyan-500/30">
                              {rt.relative_throughput_tps.split('(')[0]}
                            </span>
                          </div>

                          <div className="text-xs text-slate-400 mb-2">
                            <strong>Donanım:</strong> {rt.target_hardware}
                          </div>

                          <p className="text-xs text-slate-300 mb-3 leading-relaxed">
                            <strong>Bellek:</strong> {rt.memory_architecture}
                          </p>

                          <div className="p-2.5 rounded-lg bg-slate-950/60 border border-slate-800 text-[11px] text-slate-400 mb-3">
                            <strong className="text-slate-300">Zamanlama:</strong> {rt.batching_mechanism}
                          </div>
                        </div>

                        <div>
                          <div className="text-[11px] font-semibold text-cyan-400 mb-1">Optimizasyonlar:</div>
                          <ul className="text-[11px] text-slate-400 space-y-1 list-disc list-inside">
                            {rt.kernel_optimizations.slice(0, 3).map((opt: string, oidx: number) => (
                              <li key={oidx} className="truncate" title={opt}>{opt}</li>
                            ))}
                          </ul>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}
          </div>
  );
}
