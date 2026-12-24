'use client';

import React from 'react';
import {
  CheckCircle2,
  Code2,
  FileCheck,
  Flame,
  HardDrive,
  Layers,
  Lightbulb,
  Play,
  RefreshCw,
  Sliders,
  Sparkles,
  Table,
  Target,
  Zap
} from 'lucide-react';

export function FinetuningTab({ ctx }: { ctx: any }) {
  const {
    ftSubTab,
    handleToggleMerge,
    isMergedState,
    loraAlpha,
    loraApplyLoading,
    loraApplyResult,
    loraDropout,
    loraRank,
    loraTargetModules,
    mergeLoading,
    mergeResult,
    qloraBenchmarkTable,
    runApplyLoRA,
    runSftTraining,
    selectedSftSampleIdx,
    setFtSubTab,
    setLoraAlpha,
    setLoraRank,
    setLoraTargetModules,
    setSelectedSftSampleIdx,
    setSftEpochs,
    setSftLr,
    setSftStepsPerEpoch,
    sftEpochs,
    sftLr,
    sftSamples,
    sftStepsPerEpoch,
    sftTrainLoading,
    sftTrainResult,
  } = ctx;

  return (
          <div className="space-y-6">
            {/* Phase 11 Header */}
            <div className="glass-panel p-6 rounded-2xl border border-purple-500/20 bg-gradient-to-r from-purple-950/20 via-slate-900/40 to-slate-900/60 shadow-xl shadow-purple-950/10">
              <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
                <div className="space-y-1">
                  <div className="flex items-center space-x-3">
                    <div className="p-2.5 rounded-xl bg-purple-500/20 border border-purple-500/30 text-purple-400 shadow-inner">
                      <Sliders className="w-6 h-6" />
                    </div>
                    <div>
                      <div className="flex items-center space-x-2">
                        <span className="text-xs font-mono font-semibold px-2 py-0.5 rounded bg-purple-500/20 text-purple-300 border border-purple-500/30">
                          FAZ 11
                        </span>
                        <span className="text-xs text-slate-400 font-mono">Bölüm 37 & 38</span>
                        <span className="text-xs px-2 py-0.5 rounded bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 flex items-center space-x-1">
                          <CheckCircle2 className="w-3 h-3 inline mr-1" />
                          <span>Parametre Azaltımı: ~%98</span>
                        </span>
                      </div>
                      <h2 className="text-2xl font-bold tracking-tight text-white mt-1">
                        Fine-Tuning Lab & Model Adaptasyonu
                      </h2>
                    </div>
                  </div>
                  <p className="text-sm text-slate-400 max-w-3xl">
                    Düşük Dereceli Adaptasyon (LoRA), 4-bit NormalFloat (QLoRA) bellek tasarrufu, ChatML formatlı SFT veri seti loss maskelemesi (<code className="text-purple-300 font-mono">label = -100</code>) ve üretim ortamı için sıfır gecikmeli (zero-latency) model birleştirme motoru.
                  </p>
                </div>

                <div className="flex flex-wrap md:flex-col items-end gap-2 text-xs font-mono">
                  <div className="px-3 py-1.5 rounded-lg bg-slate-900/80 border border-purple-500/30 text-purple-300">
                    <span className="text-slate-400">Aktif LoRA Rank:</span> r={loraRank} (Scaling: {(loraAlpha / loraRank).toFixed(2)}x)
                  </div>
                  <div className="px-3 py-1.5 rounded-lg bg-slate-900/80 border border-cyan-500/30 text-cyan-300">
                    <span className="text-slate-400">QLoRA Mac16GB:</span> Feasible (4.8 GB VRAM)
                  </div>
                </div>
              </div>

              {/* Subtab Navigation */}
              <div className="flex flex-wrap items-center gap-2 mt-6 pt-4 border-t border-slate-800/80">
                <button
                  id="tab-lora-arch"
                  onClick={() => setFtSubTab('lora_architecture')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-sm font-medium transition-all ${
                    ftSubTab === 'lora_architecture'
                      ? 'bg-purple-600 text-white shadow-lg shadow-purple-600/30'
                      : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
                  }`}
                >
                  <Sliders className="w-4 h-4 text-purple-400" />
                  <span>LoRA Mimarisi & Parametre Analizi</span>
                </button>
                <button
                  id="tab-sft-trainer"
                  onClick={() => setFtSubTab('sft_trainer')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-sm font-medium transition-all ${
                    ftSubTab === 'sft_trainer'
                      ? 'bg-purple-600 text-white shadow-lg shadow-purple-600/30'
                      : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
                  }`}
                >
                  <FileCheck className="w-4 h-4 text-emerald-400" />
                  <span>SFT Eğitimi & Prompt Maskeleme</span>
                </button>
                <button
                  id="tab-qlora-vram"
                  onClick={() => setFtSubTab('qlora_vram_lab')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-sm font-medium transition-all ${
                    ftSubTab === 'qlora_vram_lab'
                      ? 'bg-purple-600 text-white shadow-lg shadow-purple-600/30'
                      : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
                  }`}
                >
                  <HardDrive className="w-4 h-4 text-cyan-400" />
                  <span>QLoRA & 4-bit VRAM Laboratuvarı</span>
                </button>
                <button
                  id="tab-adapter-mgr"
                  onClick={() => setFtSubTab('adapter_manager')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-sm font-medium transition-all ${
                    ftSubTab === 'adapter_manager'
                      ? 'bg-purple-600 text-white shadow-lg shadow-purple-600/30'
                      : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
                  }`}
                >
                  <Zap className="w-4 h-4 text-amber-400" />
                  <span>Adaptör Yönetimi & Zero-Latency Merge</span>
                </button>
              </div>
            </div>

            {/* ================================================================ */}
            {/* SUBTAB 1: LoRA Architecture & Mathematical Reduction             */}
            {/* ================================================================ */}
            {ftSubTab === 'lora_architecture' && (
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                {/* Sol Kolon: LoRA Parametreleri ve Formül */}
                <div className="lg:col-span-5 space-y-6">
                  <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4">
                    <h3 className="text-base font-semibold text-white flex items-center justify-between">
                      <span className="flex items-center space-x-2">
                        <Sliders className="w-4 h-4 text-purple-400" />
                        <span>LoRA Hiperparametreleri</span>
                      </span>
                      <span className="text-xs text-purple-400 font-mono">Bölüm 37</span>
                    </h3>

                    {/* Rank Slider */}
                    <div className="space-y-2">
                      <div className="flex items-center justify-between text-xs">
                        <span className="text-slate-300 font-medium">İç Derece (Rank r):</span>
                        <span className="font-mono text-purple-300 font-bold bg-purple-950/50 px-2 py-0.5 rounded border border-purple-500/30">
                          r = {loraRank}
                        </span>
                      </div>
                      <input
                        type="range"
                        min="1"
                        max="64"
                        step="1"
                        value={loraRank}
                        onChange={(e) => setLoraRank(parseInt(e.target.value))}
                        className="w-full accent-purple-500 bg-slate-800 rounded-lg cursor-pointer"
                      />
                      <div className="flex items-center gap-1.5 pt-1">
                        {[4, 8, 16, 32].map((presetR) => (
                          <button
                            key={presetR}
                            onClick={() => {
                              setLoraRank(presetR);
                              setLoraAlpha(presetR * 2);
                            }}
                            className={`text-[10px] font-mono px-2 py-1 rounded transition-colors ${
                              loraRank === presetR
                                ? 'bg-purple-600 text-white'
                                : 'bg-slate-800 text-slate-400 hover:bg-slate-700 hover:text-slate-200'
                            }`}
                          >
                            r={presetR}
                          </button>
                        ))}
                      </div>
                    </div>

                    {/* Alpha Slider */}
                    <div className="space-y-2">
                      <div className="flex items-center justify-between text-xs">
                        <span className="text-slate-300 font-medium">Ölçek Katsayısı (Alpha α):</span>
                        <span className="font-mono text-purple-300 font-bold bg-purple-950/50 px-2 py-0.5 rounded border border-purple-500/30">
                          α = {loraAlpha} (Scaling: {(loraAlpha / loraRank).toFixed(2)})
                        </span>
                      </div>
                      <input
                        type="range"
                        min="1"
                        max="64"
                        step="1"
                        value={loraAlpha}
                        onChange={(e) => setLoraAlpha(parseFloat(e.target.value))}
                        className="w-full accent-purple-500 bg-slate-800 rounded-lg cursor-pointer"
                      />
                      <p className="text-[11px] text-slate-400">
                        Adaptör gradyanlarının ana ağırlık matrisine etki oranını belirler: <code className="text-purple-300 font-mono">scaling = α / r</code>.
                      </p>
                    </div>

                    {/* Target Modules */}
                    <div className="space-y-2">
                      <span className="text-xs text-slate-300 font-medium">Hedef Dikkat Matrisleri (Target Modules):</span>
                      <div className="grid grid-cols-2 gap-2">
                        {[
                          { id: 'q_proj', label: 'Query (W_q)', desc: 'Sorgu projeksiyonu' },
                          { id: 'v_proj', label: 'Value (W_v)', desc: 'Değer projeksiyonu' },
                          { id: 'k_proj', label: 'Key (W_k)', desc: 'Anahtar matrisi' },
                          { id: 'o_proj', label: 'Output (W_o)', desc: 'Çıktı projeksiyonu' }
                        ].map((m) => {
                          const isChecked = loraTargetModules.includes(m.id);
                          return (
                            <label
                              key={m.id}
                              className={`flex items-start space-x-2 p-2.5 rounded-xl border cursor-pointer transition-all ${
                                isChecked
                                  ? 'bg-purple-950/30 border-purple-500/40 text-purple-200'
                                  : 'bg-slate-900/50 border-slate-800 text-slate-400 hover:bg-slate-800/40'
                              }`}
                            >
                              <input
                                type="checkbox"
                                checked={isChecked}
                                onChange={(e) => {
                                  if (e.target.checked) {
                                    setLoraTargetModules([...loraTargetModules, m.id]);
                                  } else {
                                    setLoraTargetModules(loraTargetModules.filter((x: any) => x !== m.id));
                                  }
                                }}
                                className="mt-0.5 accent-purple-500"
                              />
                              <div>
                                <div className="text-xs font-mono font-semibold">{m.label}</div>
                                <div className="text-[10px] text-slate-400">{m.desc}</div>
                              </div>
                            </label>
                          );
                        })}
                      </div>
                    </div>

                    <button
                      id="apply-lora-btn"
                      onClick={() => runApplyLoRA(loraRank, loraAlpha, loraDropout, loraTargetModules)}
                      disabled={loraApplyLoading || loraTargetModules.length === 0}
                      className="w-full py-2.5 rounded-xl bg-purple-600 hover:bg-purple-500 text-white font-medium text-xs flex items-center justify-center space-x-2 shadow-lg shadow-purple-600/30 transition-all disabled:opacity-50"
                    >
                      {loraApplyLoading ? (
                        <>
                          <RefreshCw className="w-4 h-4 animate-spin" />
                          <span>LoRA Hesaplanıyor...</span>
                        </>
                      ) : (
                        <>
                          <Play className="w-4 h-4" />
                          <span>LoRA Katmanını Enjekte Et & Hesapla</span>
                        </>
                      )}
                    </button>
                  </div>

                  {/* Matematiksel Temel */}
                  <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-3">
                    <h4 className="text-xs font-semibold text-purple-300 font-mono flex items-center space-x-2">
                      <Code2 className="w-4 h-4 text-purple-400" />
                      <span>Matematiksel Formülasyon & İspat</span>
                    </h4>
                    <div className="p-3 rounded-xl bg-slate-950/80 border border-slate-800 font-mono text-xs text-purple-200 space-y-2">
                      <div className="text-white font-bold">W' = W_0 + ΔW = W_0 + (α / r) · (B · A)</div>
                      <div className="text-slate-400 text-[11px] leading-relaxed">
                        • <span className="text-slate-200">W_0 ∈ ℝ^(d×k)</span>: Orijinal dondurulmuş (frozen) model ağırlıkları.<br />
                        • <span className="text-purple-300">A ∈ ℝ^(r×k)</span>: <code className="text-purple-400">N(0, 1/r)</code> ile başlatılır.<br />
                        • <span className="text-purple-300">B ∈ ℝ^(d×r)</span>: <code className="text-purple-400">0</code> matrisi ile başlatılır.<br />
                        • <span className="text-emerald-400">ΔW_0 = B · A = 0</span>: Eğitim başlangıcında model tam olarak önceden eğitilmiş temel modelle özdeştir!
                      </div>
                    </div>
                  </div>
                </div>

                {/* Sağ Kolon: Parametre Analizi, Tensör Boyutları ve Pedagoji */}
                <div className="lg:col-span-7 space-y-6">
                  {loraApplyResult && (
                    <div className="space-y-6">
                      {/* Parametre Tasarruf Kartı */}
                      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                        <div className="glass-panel p-4 rounded-xl border border-slate-800 bg-slate-900/40">
                          <span className="text-xs text-slate-400">Dondurulmuş Temel Parametreler</span>
                          <div className="text-xl font-bold font-mono text-slate-200 mt-1">
                            {loraApplyResult.parameter_analysis.base_frozen_parameters.toLocaleString()}
                          </div>
                          <span className="text-[10px] text-slate-500 font-mono">FP16 Donduruldu (No Gradients)</span>
                        </div>
                        <div className="glass-panel p-4 rounded-xl border border-purple-500/30 bg-purple-950/20">
                          <span className="text-xs text-purple-300">Eğitilebilir LoRA Parametreleri</span>
                          <div className="text-xl font-bold font-mono text-purple-200 mt-1">
                            {loraApplyResult.parameter_analysis.lora_trainable_parameters.toLocaleString()}
                          </div>
                          <span className="text-[10px] text-purple-400 font-mono">
                            Toplamın %{loraApplyResult.parameter_analysis.trainable_percentage} kadarı
                          </span>
                        </div>
                        <div className="glass-panel p-4 rounded-xl border border-emerald-500/30 bg-emerald-950/20">
                          <span className="text-xs text-emerald-300">Parametre Tasarrufu</span>
                          <div className="text-xl font-bold font-mono text-emerald-400 mt-1">
                            %{loraApplyResult.parameter_analysis.parameter_reduction_percentage}
                          </div>
                          <span className="text-[10px] text-emerald-400 font-mono">AdamW Belleği Engellendi</span>
                        </div>
                      </div>

                      {/* Tensör Görselleştirmesi */}
                      <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4">
                        <h4 className="text-xs font-semibold text-slate-200 font-mono uppercase tracking-wider flex items-center space-x-2">
                          <Layers className="w-4 h-4 text-purple-400" />
                          <span>LoRA Katman Mimarisi & Tensör Boyutları</span>
                        </h4>

                        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-center">
                          {/* Matrix W0 */}
                          <div className="p-4 rounded-xl bg-slate-950/60 border border-slate-800 space-y-2">
                            <span className="text-xs font-mono font-bold text-slate-300">W_0 (Dondurulmuş)</span>
                            <div className="h-20 rounded-lg bg-slate-900 border border-dashed border-slate-700 flex items-center justify-center text-xs font-mono text-slate-400">
                              768 × 768<br />(589,824 params)
                            </div>
                            <span className="text-[10px] text-slate-500 font-mono">requires_grad = False</span>
                          </div>

                          {/* Matrix B */}
                          <div className="p-4 rounded-xl bg-purple-950/30 border border-purple-500/30 space-y-2">
                            <span className="text-xs font-mono font-bold text-purple-300">Matris B (Yukarı Projeksiyon)</span>
                            <div className="h-20 rounded-lg bg-purple-900/30 border border-purple-500/50 flex items-center justify-center text-xs font-mono text-purple-200">
                              [{loraApplyResult.adapter_tensors.matrix_B_shape.join(' × ')}]<br />(B = 0 init)
                            </div>
                            <span className="text-[10px] text-purple-400 font-mono">Eğitilebilir Adapter</span>
                          </div>

                          {/* Matrix A */}
                          <div className="p-4 rounded-xl bg-purple-950/30 border border-purple-500/30 space-y-2">
                            <span className="text-xs font-mono font-bold text-purple-300">Matris A (Aşağı Projeksiyon)</span>
                            <div className="h-20 rounded-lg bg-purple-900/30 border border-purple-500/50 flex items-center justify-center text-xs font-mono text-purple-200">
                              [{loraApplyResult.adapter_tensors.matrix_A_shape.join(' × ')}]<br />(Kaiming Normal init)
                            </div>
                            <span className="text-[10px] text-purple-400 font-mono">Eğitilebilir Adapter</span>
                          </div>
                        </div>
                      </div>

                      {/* Pedagoji Kartı */}
                      <div className="glass-panel p-5 rounded-2xl border border-purple-500/20 bg-purple-950/10 space-y-3">
                        <div className="flex items-center space-x-2 text-xs font-semibold text-purple-300 font-mono">
                          <Lightbulb className="w-4 h-4 text-purple-400" />
                          <span>Neden Full Fine-Tuning Yerine LoRA?</span>
                        </div>
                        <p className="text-xs text-slate-300 leading-relaxed">
                          {loraApplyResult.pedagogy.why_done}
                        </p>
                        <div className="text-[11px] text-emerald-400 font-mono bg-emerald-950/30 p-2.5 rounded-lg border border-emerald-500/20">
                          ⚡ <span className="font-bold">Donanım Etkisi:</span> {loraApplyResult.pedagogy.hardware_gain}
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* ================================================================ */}
            {/* SUBTAB 2: SFT Trainer & Prompt Loss Masking                      */}
            {/* ================================================================ */}
            {ftSubTab === 'sft_trainer' && (
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                {/* Sol Kolon: ChatML Formatı & Maskeleme Görselleştiricisi */}
                <div className="lg:col-span-6 space-y-6">
                  <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4">
                    <div className="flex items-center justify-between">
                      <h3 className="text-base font-semibold text-white flex items-center space-x-2">
                        <FileCheck className="w-4 h-4 text-emerald-400" />
                        <span>ChatML & Prompt Token Maskeleme</span>
                      </h3>
                      <span className="text-xs text-emerald-400 font-mono">Bölüm 38</span>
                    </div>

                    <div className="p-3 rounded-xl bg-slate-950/80 border border-slate-800 text-xs text-slate-300 space-y-2">
                      <div className="text-purple-300 font-mono font-semibold">
                        Prompt Maskeleme Kuralı: System & User Tokenları (Label = -100)
                      </div>
                      <p className="text-[11px] text-slate-400 leading-relaxed">
                        PyTorch'ta <code className="text-purple-300 font-mono">CrossEntropyLoss(ignore_index=-100)</code> varsayılandır. Model, kullanıcının promptunu ezberlemeye çalışarak kapasite harcamaz; gradyanlar yalnızca asistan çıktısından akar.
                      </p>
                    </div>

                    {/* SFT Samples List */}
                    <div className="space-y-3">
                      <div className="flex items-center justify-between text-xs text-slate-400 font-mono">
                        <span>messages.jsonl Örnekleri ({sftSamples.length} adet):</span>
                        <span>Seçili: #{selectedSftSampleIdx + 1}</span>
                      </div>

                      <div className="flex items-center gap-2 overflow-x-auto pb-1">
                        {sftSamples.map((sample: any, idx: number) => (
                          <button
                            key={sample.id}
                            onClick={() => setSelectedSftSampleIdx(idx)}
                            className={`px-3 py-1.5 rounded-lg text-xs font-mono transition-all whitespace-nowrap ${
                              selectedSftSampleIdx === idx
                                ? 'bg-emerald-600 text-white font-bold'
                                : 'bg-slate-800 text-slate-400 hover:bg-slate-700 hover:text-slate-200'
                            }`}
                          >
                            Örnek #{sample.id}
                          </button>
                        ))}
                      </div>

                      {sftSamples[selectedSftSampleIdx] && (
                        <div className="space-y-3 p-4 rounded-xl bg-slate-950/80 border border-slate-800">
                          {/* Maskeli Prompt Alanı */}
                          <div className="space-y-1">
                            <div className="flex items-center justify-between text-[11px]">
                              <span className="font-mono text-slate-400">Prompt Girdisi (System + User):</span>
                              <span className="px-1.5 py-0.5 rounded bg-rose-500/20 text-rose-300 text-[10px] font-mono border border-rose-500/30">
                                [Maskelendi: Label = -100] • {sftSamples[selectedSftSampleIdx].prompt_tokens_count} token
                              </span>
                            </div>
                            <pre className="p-3 rounded-lg bg-slate-900 border border-rose-500/20 text-[11px] text-slate-300 font-mono whitespace-pre-wrap">
                              {sftSamples[selectedSftSampleIdx].formatted_prompt}
                            </pre>
                          </div>

                          {/* Aktif Hedef Alanı */}
                          <div className="space-y-1">
                            <div className="flex items-center justify-between text-[11px]">
                              <span className="font-mono text-emerald-400 font-semibold">Hedef Asistan Çıktısı (Target):</span>
                              <span className="px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300 text-[10px] font-mono border border-emerald-500/30">
                                [Aktif Loss Gradienti] • {sftSamples[selectedSftSampleIdx].target_tokens_count} token
                              </span>
                            </div>
                            <div className="p-3 rounded-lg bg-emerald-950/20 border border-emerald-500/30 text-xs text-emerald-200 leading-relaxed font-sans">
                              {sftSamples[selectedSftSampleIdx].assistant_target}
                            </div>
                          </div>

                          <div className="flex items-center justify-between pt-2 border-t border-slate-800 text-[11px] text-slate-400 font-mono">
                            <span>Toplam Token: {sftSamples[selectedSftSampleIdx].total_tokens}</span>
                            <span className="text-purple-300">Maskeleme Oranı: %{sftSamples[selectedSftSampleIdx].mask_ratio_pct}</span>
                          </div>
                        </div>
                      )}
                    </div>
                  </div>
                </div>

                {/* Sağ Kolon: SFT Eğitim Simülatörü ve Yakınsama Grafiği */}
                <div className="lg:col-span-6 space-y-6">
                  <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4">
                    <h3 className="text-base font-semibold text-white flex items-center justify-between">
                      <span className="flex items-center space-x-2">
                        <Flame className="w-4 h-4 text-orange-400" />
                        <span>SFT & LoRA Eğitim Simülatörü</span>
                      </span>
                      <span className="text-xs text-orange-400 font-mono">Iteratif Yakınsama</span>
                    </h3>

                    {/* Controls */}
                    <div className="grid grid-cols-3 gap-3 text-xs">
                      <div className="space-y-1">
                        <span className="text-slate-400">Epoch:</span>
                        <input
                          type="number"
                          min="1"
                          max="10"
                          value={sftEpochs}
                          onChange={(e) => setSftEpochs(parseInt(e.target.value) || 1)}
                          className="w-full px-2.5 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-white font-mono"
                        />
                      </div>
                      <div className="space-y-1">
                        <span className="text-slate-400">Steps / Epoch:</span>
                        <input
                          type="number"
                          min="5"
                          max="50"
                          value={sftStepsPerEpoch}
                          onChange={(e) => setSftStepsPerEpoch(parseInt(e.target.value) || 5)}
                          className="w-full px-2.5 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-white font-mono"
                        />
                      </div>
                      <div className="space-y-1">
                        <span className="text-slate-400">Learning Rate:</span>
                        <input
                          type="number"
                          step="0.0001"
                          value={sftLr}
                          onChange={(e) => setSftLr(parseFloat(e.target.value) || 0.0002)}
                          className="w-full px-2.5 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-white font-mono"
                        />
                      </div>
                    </div>

                    <button
                      id="run-sft-train-btn"
                      onClick={() => runSftTraining(sftEpochs, sftStepsPerEpoch, sftLr, loraRank)}
                      disabled={sftTrainLoading}
                      className="w-full py-2.5 rounded-xl bg-orange-600 hover:bg-orange-500 text-white font-medium text-xs flex items-center justify-center space-x-2 shadow-lg shadow-orange-600/30 transition-all disabled:opacity-50"
                    >
                      {sftTrainLoading ? (
                        <>
                          <RefreshCw className="w-4 h-4 animate-spin" />
                          <span>SFT Eğitimi Simüle Ediliyor...</span>
                        </>
                      ) : (
                        <>
                          <Play className="w-4 h-4" />
                          <span>SFT LoRA Eğitimini Başlat ({sftEpochs * sftStepsPerEpoch} Adım)</span>
                        </>
                      )}
                    </button>

                    {/* SFT Training Results */}
                    {sftTrainResult && (
                      <div className="space-y-4 pt-2">
                        {/* Özet Metrikler */}
                        <div className="grid grid-cols-3 gap-2 text-center">
                          <div className="p-2.5 rounded-lg bg-slate-900/60 border border-slate-800">
                            <span className="text-[10px] text-slate-400">Başlangıç Loss</span>
                            <div className="text-base font-bold font-mono text-rose-400">
                              {sftTrainResult.training_data.initial_loss}
                            </div>
                          </div>
                          <div className="p-2.5 rounded-lg bg-slate-900/60 border border-slate-800">
                            <span className="text-[10px] text-slate-400">Final Loss</span>
                            <div className="text-base font-bold font-mono text-emerald-400">
                              {sftTrainResult.training_data.final_loss}
                            </div>
                          </div>
                          <div className="p-2.5 rounded-lg bg-slate-900/60 border border-slate-800">
                            <span className="text-[10px] text-slate-400">Loss Azaltımı</span>
                            <div className="text-base font-bold font-mono text-purple-300">
                              %{sftTrainResult.training_data.loss_reduction_pct}
                            </div>
                          </div>
                        </div>

                        {/* Sonuç Karşılaştırması (Öncesi / Sonrası) */}
                        <div className="p-4 rounded-xl bg-slate-950/80 border border-purple-500/30 space-y-3">
                          <div className="text-xs font-mono font-bold text-purple-300 flex items-center space-x-2">
                            <Sparkles className="w-3.5 h-3.5 text-purple-400" />
                            <span>Adaptasyon Başarısı: Öncesi vs Sonrası</span>
                          </div>
                          <div className="space-y-2 text-xs">
                            <div className="text-slate-400">
                              <span className="font-semibold text-slate-300">Test Sorusu:</span> "{sftTrainResult.training_data.eval_comparison.test_prompt}"
                            </div>
                            <div className="p-2.5 rounded-lg bg-rose-950/20 border border-rose-500/30 text-rose-200">
                              <span className="font-mono font-bold text-[10px] text-rose-400 block mb-0.5">ÖNCE (Temel Model):</span>
                              {sftTrainResult.training_data.eval_comparison.before_lora_output}
                            </div>
                            <div className="p-2.5 rounded-lg bg-emerald-950/20 border border-emerald-500/30 text-emerald-200">
                              <span className="font-mono font-bold text-[10px] text-emerald-400 block mb-0.5">SONRA (LoRA SFT Adaptasyonu):</span>
                              {sftTrainResult.training_data.eval_comparison.after_lora_output}
                            </div>
                            <div className="text-[11px] text-purple-300 font-mono">
                              ✓ {sftTrainResult.training_data.eval_comparison.adaptation_gain}
                            </div>
                          </div>
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              </div>
            )}

            {/* ================================================================ */}
            {/* SUBTAB 3: QLoRA & 4-bit VRAM Laboratory                          */}
            {/* ================================================================ */}
            {ftSubTab === 'qlora_vram_lab' && (
              <div className="space-y-6">
                {/* NF4 ve Double Quantization Teorisi */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                  <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-3">
                    <h3 className="text-base font-semibold text-white flex items-center space-x-2">
                      <HardDrive className="w-4 h-4 text-cyan-400" />
                      <span>4-bit NormalFloat (NF4) Dağılımı</span>
                    </h3>
                    <p className="text-xs text-slate-300 leading-relaxed">
                      Standart INT4 kuantizasyonu eşit aralıklı ızgara (uniform grid) kullanır. Ancak derin öğrenme ağırlıkları Gauss dağılımına <code className="text-cyan-300 font-mono">N(0, σ²)</code> uyar. NF4, her kuantize kovasında (bin) eşit sayıda parametre bulunacak şekilde optimize edilmiş 16 kuantil seviyesidir.
                    </p>
                    {/* NF4 Quantiles Bar */}
                    <div className="space-y-1.5 pt-2">
                      <div className="text-[10px] font-mono text-slate-400">16 Adet Optimal NF4 Kuantil Noktası:</div>
                      <div className="grid grid-cols-8 sm:grid-cols-16 gap-1">
                        {[-1.0, -0.69, -0.52, -0.39, -0.28, -0.18, -0.09, 0.0, 0.08, 0.16, 0.25, 0.34, 0.44, 0.56, 0.72, 1.0].map((q, idx) => (
                          <div
                            key={idx}
                            title={`NF4 Seviye ${idx}: ${q}`}
                            className="p-1 rounded bg-cyan-950/40 border border-cyan-500/30 text-center font-mono text-[9px] text-cyan-300"
                          >
                            {q}
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>

                  <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-3">
                    <h3 className="text-base font-semibold text-white flex items-center space-x-2">
                      <Zap className="w-4 h-4 text-amber-400" />
                      <span>Double Quantization & Paged Optimizers</span>
                    </h3>
                    <p className="text-xs text-slate-300 leading-relaxed">
                      • <span className="text-amber-300 font-bold">Double Quantization:</span> Kuantizasyon ölçekleme katsayılarını (FP32) FP8 formatına indirgeyerek parametre başına 0.37 bit ek tasarruf sağlar.<br />
                      • <span className="text-cyan-300 font-bold">Paged Optimizers:</span> CUDA / Unified Memory bellek aşımı (OOM) ani sıçramalarında optimizer durumlarını CPU RAM'e sayfalayarak çöküşü önler.
                    </p>
                    <div className="p-3 rounded-xl bg-slate-950/80 border border-slate-800 text-xs text-slate-300">
                      <span className="text-emerald-400 font-mono font-bold">Mac Unified Memory Uyumu:</span> Apple Silicon M1/M2/M3/M4 cihazlarda 16 GB birleşik bellek, 8B modellerin yerel donanımda eğitilmesini olanaklı kılar!
                    </div>
                  </div>
                </div>

                {/* VRAM Karşılaştırma Tablosu */}
                <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4">
                  <div className="flex items-center justify-between">
                    <h4 className="text-sm font-semibold text-white font-mono flex items-center space-x-2">
                      <Table className="w-4 h-4 text-purple-400" />
                      <span>Model Ölçeklerine Göre VRAM Ayak İzi (Full FT vs LoRA vs QLoRA)</span>
                    </h4>
                    <span className="text-xs text-slate-400 font-mono">16 Byte vs 2 Byte vs 0.7 Byte/param</span>
                  </div>

                  <div className="overflow-x-auto rounded-xl border border-slate-800">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-slate-950/80 text-slate-400 font-mono border-b border-slate-800">
                        <tr>
                          <th className="py-3 px-4">Model Adı</th>
                          <th className="py-3 px-4">Parametre</th>
                          <th className="py-3 px-4 text-rose-400">Full Fine-Tuning</th>
                          <th className="py-3 px-4 text-purple-300">LoRA (FP16 Base)</th>
                          <th className="py-3 px-4 text-cyan-300 font-bold">QLoRA (4-bit NF4)</th>
                          <th className="py-3 px-4 text-emerald-400">QLoRA Tasarrufu</th>
                          <th className="py-3 px-4 text-center">Mac 16GB Uyumu</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/60 font-mono">
                        {qloraBenchmarkTable.map((row: any, idx: number) => (
                          <tr key={idx} className="hover:bg-slate-800/30 transition-colors">
                            <td className="py-3 px-4 font-bold text-white">{row.model}</td>
                            <td className="py-3 px-4 text-slate-300">{row.params}</td>
                            <td className="py-3 px-4 text-rose-300 font-medium">{row.full_vram}</td>
                            <td className="py-3 px-4 text-purple-300">{row.lora_vram}</td>
                            <td className="py-3 px-4 text-cyan-300 font-bold bg-cyan-950/20">{row.qlora_vram}</td>
                            <td className="py-3 px-4 text-emerald-400 font-bold">{row.qlora_savings}</td>
                            <td className="py-3 px-4 text-center">
                              <span className="px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 text-[10px] border border-emerald-500/30">
                                {row.runnable_on_mac16}
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            )}

            {/* ================================================================ */}
            {/* SUBTAB 4: Adapter Manager & Zero-Latency Merging                 */}
            {/* ================================================================ */}
            {ftSubTab === 'adapter_manager' && (
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                {/* Sol Kolon: Zero-Latency Merge Açıklaması ve Kontroller */}
                <div className="lg:col-span-6 space-y-6">
                  <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4">
                    <div className="flex items-center justify-between">
                      <h3 className="text-base font-semibold text-white flex items-center space-x-2">
                        <Zap className="w-4 h-4 text-amber-400" />
                        <span>Zero-Latency Inference: Ağırlık Katlama (Merge)</span>
                      </h3>
                      <span className="text-xs text-amber-400 font-mono">Bölüm 37</span>
                    </div>

                    <p className="text-xs text-slate-300 leading-relaxed">
                      Eğitim sırasında adaptör matrislerini (A ve B) ayrı tutmak modülerlik sağlar. Ancak üretimde (serving) her ileri geçişte ayrı matris çarpımı yapmak inference gecikmesini artırır.
                    </p>

                    <div className="p-3.5 rounded-xl bg-slate-950/80 border border-slate-800 font-mono text-xs text-amber-200 space-y-1.5">
                      <div className="text-white font-bold">W_merged = W_0 + (α / r) · (B · A)</div>
                      <div className="text-slate-400 text-[11px]">
                        Ağırlıklar bir kez temel modele katlandığında, model saf bir temel model gibi çalışır; <span className="text-emerald-400 font-bold">ekstra latency maliyeti kesinlikle 0 ms'dir!</span>
                      </div>
                    </div>

                    {/* Merge / Unmerge Action Buttons */}
                    <div className="space-y-3 pt-2">
                      <div className="flex items-center justify-between text-xs font-mono">
                        <span className="text-slate-400">Mevcut Durum:</span>
                        <span className={`px-2 py-0.5 rounded font-bold ${
                          isMergedState
                            ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                            : 'bg-purple-500/20 text-purple-300 border border-purple-500/30'
                        }`}>
                          {isMergedState ? '✓ KATLANMIŞ (MERGED) - 0 MS GECİKME' : 'AYRIK (UNMERGED) - MODÜLER ADAPTÖR'}
                        </span>
                      </div>

                      <div className="grid grid-cols-2 gap-3">
                        <button
                          id="btn-merge-lora"
                          onClick={() => handleToggleMerge('merge')}
                          disabled={mergeLoading || isMergedState}
                          className="py-2.5 px-3 rounded-xl bg-amber-600 hover:bg-amber-500 text-white font-medium text-xs flex items-center justify-center space-x-2 transition-all disabled:opacity-40"
                        >
                          <Zap className="w-4 h-4" />
                          <span>Ağırlıkları Katla (Merge)</span>
                        </button>
                        <button
                          id="btn-unmerge-lora"
                          onClick={() => handleToggleMerge('unmerge')}
                          disabled={mergeLoading || !isMergedState}
                          className="py-2.5 px-3 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 font-medium text-xs flex items-center justify-center space-x-2 transition-all disabled:opacity-40"
                        >
                          <RefreshCw className="w-4 h-4" />
                          <span>Geri Al (Unmerge)</span>
                        </button>
                      </div>

                      {mergeResult && (
                        <div className="p-3 rounded-xl bg-slate-950/60 border border-amber-500/30 text-xs font-mono text-amber-200 space-y-1.5">
                          <div className="font-bold text-white">İşlem Başarılı:</div>
                          <div className="text-slate-300 text-[11px]">{mergeResult.details}</div>
                          {mergeResult.sample_weight_slice && (
                            <div className="text-[10px] text-slate-400">
                              Ağırlık Tensörü Örnek Kesit: [{mergeResult.sample_weight_slice.join(', ')}]
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  </div>
                </div>

                {/* Sağ Kolon: Çoklu Adaptör Mimarisi (Multi-Tenant LoRA Hub) */}
                <div className="lg:col-span-6 space-y-6">
                  <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4">
                    <h3 className="text-base font-semibold text-white flex items-center space-x-2">
                      <Layers className="w-4 h-4 text-purple-400" />
                      <span>Çoklu Adaptör Servisi (Multi-Tenant LoRA Hub)</span>
                    </h3>

                    <p className="text-xs text-slate-300 leading-relaxed">
                      LoRA adaptörleri küçük dosya boyutuna sahiptir (~12 MB). RAM'de tek bir dondurulmuş temel model (7B/8B) barındırılırken, gelen kullanıcı sorgusuna göre anında ilgili LoRA adaptör başlığı devreye sokulabilir.
                    </p>

                    <div className="space-y-2.5">
                      {[
                        { title: 'Tıbbi Teşhis Adaptörü', rank: 'r=16', size: '12.4 MB', status: 'Hazır' },
                        { title: 'Hukuki Mevzuat Analizi', rank: 'r=8', size: '6.2 MB', status: 'Hazır' },
                        { title: 'Python Kodlama Asistanı', rank: 'r=32', size: '24.8 MB', status: 'Hazır' }
                      ].map((ad, idx) => (
                        <div
                          key={idx}
                          className="flex items-center justify-between p-3 rounded-xl bg-slate-950/60 border border-slate-800 text-xs"
                        >
                          <div>
                            <div className="font-semibold text-white">{ad.title}</div>
                            <div className="text-[10px] text-slate-400 font-mono">Derece: {ad.rank} • Boyut: {ad.size}</div>
                          </div>
                          <span className="px-2 py-0.5 rounded bg-purple-500/20 text-purple-300 font-mono text-[10px] border border-purple-500/30">
                            {ad.status}
                          </span>
                        </div>
                      ))}
                    </div>

                    <div className="p-3 rounded-xl bg-purple-950/20 border border-purple-500/30 text-xs text-purple-300">
                      💡 <span className="font-bold">Özet:</span> Her müşteri veya kullanım senaryosu için ayrı bir 16 GB model çoğaltmak yerine, yalnızca 12 MB'lık adaptörler değiştirilerek yüzlerce uzman model tek GPU'da servis edilir.
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>
  );
}
