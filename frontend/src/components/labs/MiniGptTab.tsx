'use client';

import React from 'react';
import {
  Bot,
  Gauge,
  Layers,
  Lightbulb,
  Play,
  RefreshCw,
  Sliders,
  Sparkles,
  Table
} from 'lucide-react';

export function MiniGptTab({ ctx }: { ctx: any }) {
  const {
    evalLoading,
    evalResult,
    evalText,
    genLoading,
    genMaxTokens,
    genPrompt,
    genRepetitionPenalty,
    genResult,
    genTemperature,
    genTopK,
    genTopP,
    miniGptSubTab,
    ntpData,
    ntpInput,
    ntpLoading,
    runLossEvaluation,
    runNextTokenPrediction,
    runTextGeneration,
    selectedGenStep,
    setEvalText,
    setGenMaxTokens,
    setGenPrompt,
    setGenRepetitionPenalty,
    setGenTemperature,
    setGenTopK,
    setGenTopP,
    setMiniGptSubTab,
    setNtpInput,
    setSelectedGenStep,
  } = ctx;

  return (
          <div className="space-y-6">
            {/* Top Sub-navigation */}
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-800 pb-3">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  id="tab-btn-gpt-gen"
                  onClick={() => setMiniGptSubTab('generate')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-sm font-medium transition-all ${
                    miniGptSubTab === 'generate'
                      ? 'bg-purple-600 text-white shadow-lg shadow-purple-600/30'
                      : 'text-slate-400 hover:text-white hover:bg-slate-900'
                  }`}
                >
                  <Bot className="w-4 h-4" />
                  <span>1. İnteraktif Metin Üretimi</span>
                </button>
                <button
                  id="tab-btn-gpt-ntp"
                  onClick={() => setMiniGptSubTab('next_token')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-sm font-medium transition-all ${
                    miniGptSubTab === 'next_token'
                      ? 'bg-purple-600 text-white shadow-lg shadow-purple-600/30'
                      : 'text-slate-400 hover:text-white hover:bg-slate-900'
                  }`}
                >
                  <Sparkles className="w-4 h-4" />
                  <span>2. Next-Token &amp; Logits</span>
                </button>
                <button
                  id="tab-btn-gpt-sampling"
                  onClick={() => setMiniGptSubTab('sampling_lab')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-sm font-medium transition-all ${
                    miniGptSubTab === 'sampling_lab'
                      ? 'bg-purple-600 text-white shadow-lg shadow-purple-600/30'
                      : 'text-slate-400 hover:text-white hover:bg-slate-900'
                  }`}
                >
                  <Sliders className="w-4 h-4" />
                  <span>3. Örnekleme Stratejileri</span>
                </button>
                <button
                  id="tab-btn-gpt-arch"
                  onClick={() => setMiniGptSubTab('architecture')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-sm font-medium transition-all ${
                    miniGptSubTab === 'architecture'
                      ? 'bg-purple-600 text-white shadow-lg shadow-purple-600/30'
                      : 'text-slate-400 hover:text-white hover:bg-slate-900'
                  }`}
                >
                  <Layers className="w-4 h-4" />
                  <span>4. Mini-GPT Mimarisi &amp; PPL</span>
                </button>
              </div>

              <div className="flex items-center space-x-2 text-xs font-mono text-slate-400 bg-slate-900/60 px-3 py-1.5 rounded-lg border border-slate-800">
                <span className="w-2 h-2 rounded-full bg-purple-400 animate-pulse" />
                <span>Faz 7: Causal Language Modeling &amp; Autoregressive Engine Aktif</span>
              </div>
            </div>

            {/* SUBTAB 1: AUTOREGRESSIVE GENERATION */}
            {miniGptSubTab === 'generate' && (
              <div className="space-y-6">
                {/* Pedagogical Header Panel */}
                <div className="glass-panel p-5 rounded-2xl border border-purple-500/20 bg-gradient-to-r from-purple-950/20 via-slate-900/40 to-slate-900/30">
                  <div className="flex items-start space-x-3.5">
                    <div className="p-2.5 rounded-xl bg-purple-500/10 border border-purple-500/30 text-purple-400 shrink-0">
                      <Lightbulb className="w-5 h-5" />
                    </div>
                    <div className="space-y-1">
                      <h3 className="font-semibold text-purple-200 text-sm">
                        Oto-regresif Üretim (Autoregressive Generation) Nasıl Çalışır?
                      </h3>
                      <p className="text-xs text-slate-300 leading-relaxed">
                        Causal GPT modelleri tüm cevabı tek seferde üretmez. Her adımda mevcut bağlama bakar, bir sonraki token için kelime dağarcığı üzerindeki olasılık dağılımını hesaplar (Next-Token Prediction), örnekleme stratejisiyle (Greedy, Temperature, Top-K/Top-P) tek bir token seçer, bu token&apos;ı girdi bağlamına ekler ve süreç tekrarlanır.
                      </p>
                    </div>
                  </div>
                </div>

                {/* Generator Controls */}
                <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4">
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                    <div className="md:col-span-2 space-y-1.5">
                      <label className="text-xs text-slate-400 font-mono block">Prompt Girdisi:</label>
                      <input
                        id="gpt-prompt-input"
                        type="text"
                        value={genPrompt}
                        onChange={(e) => setGenPrompt(e.target.value)}
                        placeholder="Örn: yapay zeka, türkiye, derin öğrenme"
                        className="w-full bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-sm text-slate-100 font-mono focus:outline-none focus:border-purple-500"
                      />
                    </div>

                    <div className="flex items-end">
                      <button
                        id="btn-run-generate"
                        onClick={() => runTextGeneration()}
                        disabled={genLoading}
                        className="w-full py-2.5 px-4 rounded-xl bg-gradient-to-r from-purple-600 to-indigo-600 hover:from-purple-500 hover:to-indigo-500 text-white font-medium text-xs font-mono shadow-lg shadow-purple-600/30 flex items-center justify-center space-x-2 transition-all"
                      >
                        {genLoading ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4 fill-current" />}
                        <span>Metin Üret (Generate)</span>
                      </button>
                    </div>
                  </div>

                  {/* Hyperparameters Sliders */}
                  <div className="grid grid-cols-2 sm:grid-cols-5 gap-4 pt-3 border-t border-slate-800 text-xs font-mono">
                    <div>
                      <div className="flex justify-between text-slate-400 mb-1">
                        <span>Max Tokens:</span>
                        <span className="text-purple-300 font-bold">{genMaxTokens}</span>
                      </div>
                      <input
                        type="range"
                        min={4}
                        max={48}
                        value={genMaxTokens}
                        onChange={(e) => setGenMaxTokens(parseInt(e.target.value))}
                        className="w-full accent-purple-500"
                      />
                    </div>

                    <div>
                      <div className="flex justify-between text-slate-400 mb-1">
                        <span>Temperature:</span>
                        <span className="text-purple-300 font-bold">{genTemperature}</span>
                      </div>
                      <input
                        type="range"
                        min={0.1}
                        max={2.0}
                        step={0.1}
                        value={genTemperature}
                        onChange={(e) => setGenTemperature(parseFloat(e.target.value))}
                        className="w-full accent-purple-500"
                      />
                    </div>

                    <div>
                      <div className="flex justify-between text-slate-400 mb-1">
                        <span>Top-K:</span>
                        <span className="text-purple-300 font-bold">{genTopK}</span>
                      </div>
                      <input
                        type="range"
                        min={1}
                        max={30}
                        value={genTopK}
                        onChange={(e) => setGenTopK(parseInt(e.target.value))}
                        className="w-full accent-purple-500"
                      />
                    </div>

                    <div>
                      <div className="flex justify-between text-slate-400 mb-1">
                        <span>Top-P (Nucleus):</span>
                        <span className="text-purple-300 font-bold">{genTopP}</span>
                      </div>
                      <input
                        type="range"
                        min={0.1}
                        max={1.0}
                        step={0.05}
                        value={genTopP}
                        onChange={(e) => setGenTopP(parseFloat(e.target.value))}
                        className="w-full accent-purple-500"
                      />
                    </div>

                    <div>
                      <div className="flex justify-between text-slate-400 mb-1">
                        <span>Repetition Pen:</span>
                        <span className="text-purple-300 font-bold">{genRepetitionPenalty}</span>
                      </div>
                      <input
                        type="range"
                        min={1.0}
                        max={2.0}
                        step={0.1}
                        value={genRepetitionPenalty}
                        onChange={(e) => setGenRepetitionPenalty(parseFloat(e.target.value))}
                        className="w-full accent-purple-500"
                      />
                    </div>
                  </div>
                </div>

                {/* Generation Output Display Card */}
                {genResult && (
                  <div className="space-y-6">
                    <div className="glass-panel p-6 rounded-2xl border border-purple-500/30 bg-purple-950/10 space-y-4 font-mono">
                      <div className="flex items-center justify-between border-b border-slate-800 pb-3">
                        <span className="text-xs text-purple-400 uppercase tracking-wider font-bold flex items-center space-x-1.5">
                          <Bot className="w-4 h-4" />
                          <span>MODEL ÇIKTISI (GENERATION OUTPUT)</span>
                        </span>
                        <div className="flex items-center space-x-2 text-xs">
                          <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-300">
                            Prompt: {genResult.prompt_length} tok
                          </span>
                          <span className="px-2 py-0.5 rounded bg-purple-500/20 text-purple-300">
                            + {genResult.generated_length} yeni tok
                          </span>
                        </div>
                      </div>

                      {/* Display Text with Highlighted Tokens */}
                      <div className="p-4 rounded-xl bg-black/50 border border-slate-800 text-sm leading-relaxed whitespace-pre-wrap">
                        <span className="text-slate-400">{genResult.prompt}</span>
                        <span className="text-emerald-300 font-bold bg-emerald-950/40 px-1 py-0.5 rounded ml-1 border border-emerald-500/30 shadow-sm shadow-emerald-500/20">
                          {genResult.new_text}
                        </span>
                      </div>

                      {/* Loss & Perplexity Banner */}
                      {genResult.loss_eval && (
                        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs pt-2">
                          <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
                            <span className="text-slate-500 block text-[10px]">Cross-Entropy Kaybı</span>
                            <span className="text-slate-200 font-bold">{genResult.loss_eval.loss}</span>
                          </div>
                          <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
                            <span className="text-slate-500 block text-[10px]">Perplexity (PPL = exp(Loss))</span>
                            <span className="text-purple-300 font-bold">{genResult.loss_eval.perplexity}</span>
                          </div>
                          <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
                            <span className="text-slate-500 block text-[10px]">Örnekleme Stratejisi</span>
                            <span className="text-slate-200 font-bold">
                              T={genResult.hyperparameters.temperature}, K={genResult.hyperparameters.top_k}, P={genResult.hyperparameters.top_p}
                            </span>
                          </div>
                        </div>
                      )}
                    </div>

                    {/* Step-by-Step Autoregressive Trace Stepper */}
                    {genResult.steps && (
                      <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4">
                        <div className="flex items-center justify-between text-xs font-mono text-slate-400">
                          <span>Adım Adım Üretim İzi (Her Adımda Seçilen Token ve Olasılık):</span>
                          <span className="text-purple-400">{genResult.steps.length} Üretim Adımı</span>
                        </div>

                        {/* Step Pills */}
                        <div className="flex flex-wrap gap-2">
                          {genResult.steps.map((st: any, idx: number) => {
                            const isSel = selectedGenStep === idx;
                            return (
                              <button
                                key={idx}
                                id={`btn-gen-step-${idx}`}
                                onClick={() => setSelectedGenStep(idx)}
                                className={`px-3 py-1.5 rounded-lg border text-xs font-mono flex items-center space-x-1.5 transition-all ${
                                  isSel
                                    ? 'bg-purple-600 border-purple-500 text-white font-bold shadow-md shadow-purple-600/30'
                                    : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200'
                                }`}
                              >
                                <span className="text-[10px] opacity-60">#{st.step_index}</span>
                                <span>&quot;{st.generated_token_str}&quot;</span>
                                <span className="text-[10px] px-1 rounded bg-black/40 text-purple-300">
                                  {(st.probability * 100).toFixed(1)}%
                                </span>
                              </button>
                            );
                          })}
                        </div>

                        {/* Selected Step Deep-Dive Card */}
                        {genResult.steps[selectedGenStep] && (
                          <div className="mt-4 p-4 rounded-xl bg-slate-900/60 border border-purple-500/30 space-y-3 font-mono">
                            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-xs border-b border-slate-800 pb-2">
                              <div>
                                <span className="text-purple-400 font-bold">
                                  Adım #{genResult.steps[selectedGenStep].step_index}:
                                </span>
                                <span className="text-slate-300 ml-2">
                                  Seçilen Token: <strong>&quot;{genResult.steps[selectedGenStep].generated_token_str}&quot;</strong> (ID: {genResult.steps[selectedGenStep].generated_token_id})
                                </span>
                              </div>
                              <span className="text-slate-400 text-[11px]">
                                {genResult.steps[selectedGenStep].sampling_mode}
                              </span>
                            </div>

                            {/* Top-5 Candidates Horizontal Bar Visualizer */}
                            <div className="space-y-2 pt-1">
                              <span className="text-[11px] text-slate-400 block">
                                Bu Adımda Modelin Değerlendirdiği En Yüksek 5 Aday:
                              </span>
                              <div className="space-y-1.5">
                                {genResult.steps[selectedGenStep].top_candidates.map((cand: any, cIdx: number) => {
                                  const isWinner = cand.token_id === genResult.steps[selectedGenStep].generated_token_id;
                                  return (
                                    <div key={cIdx} className="space-y-1">
                                      <div className="flex justify-between text-xs">
                                        <span className={`font-bold ${isWinner ? 'text-emerald-300' : 'text-slate-300'}`}>
                                          #{cIdx + 1} &quot;{cand.token_str}&quot;
                                          {isWinner && <span className="text-[10px] ml-1.5 text-emerald-400 font-normal">← Seçildi</span>}
                                        </span>
                                        <span className="text-slate-400">
                                          {cand.percentage}% (Logit: {cand.raw_logit})
                                        </span>
                                      </div>
                                      <div className="h-1.5 w-full bg-slate-800 rounded-full overflow-hidden">
                                        <div
                                          className={`h-full rounded-full transition-all ${
                                            isWinner ? 'bg-emerald-500' : 'bg-purple-500/70'
                                          }`}
                                          style={{ width: `${Math.max(cand.percentage, 2)}%` }}
                                        />
                                      </div>
                                    </div>
                                  );
                                })}
                              </div>
                            </div>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

            {/* SUBTAB 2: NEXT-TOKEN PREDICTION & LOGITS */}
            {miniGptSubTab === 'next_token' && (
              <div className="space-y-6">
                <div className="glass-panel p-5 rounded-2xl border border-indigo-500/20 bg-gradient-to-r from-indigo-950/20 via-slate-900/40 to-slate-900/30">
                  <div className="flex items-start space-x-3.5">
                    <div className="p-2.5 rounded-xl bg-indigo-500/10 border border-indigo-500/30 text-indigo-400 shrink-0">
                      <Sparkles className="w-5 h-5" />
                    </div>
                    <div className="space-y-1">
                      <h3 className="font-semibold text-indigo-200 text-sm">
                        Next-Token Prediction &amp; Logits Dağılımı
                      </h3>
                      <p className="text-xs text-slate-300 leading-relaxed">
                        Causal dil modelleri, her cümlenin son pozisyonundaki gizli durumu (hidden state) LM Head matrisi ile çarparak tüm kelime dağarcığı için ham skorlar (Logits) üretir. Bu skorlar Softmax ile olasılık dağılımına dönüştürülür.
                      </p>
                    </div>
                  </div>
                </div>

                {/* NTP Input */}
                <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4 font-mono text-xs">
                  <div className="flex flex-col sm:flex-row gap-3">
                    <input
                      id="ntp-text-input"
                      type="text"
                      value={ntpInput}
                      onChange={(e) => setNtpInput(e.target.value)}
                      placeholder="Örn: yapay zeka modelleri"
                      className="flex-1 bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-sm text-slate-100 font-mono focus:outline-none focus:border-indigo-500"
                    />
                    <button
                      id="btn-run-ntp"
                      onClick={() => runNextTokenPrediction()}
                      disabled={ntpLoading}
                      className="px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white font-medium shadow-lg shadow-indigo-600/30 flex items-center justify-center space-x-1.5"
                    >
                      {ntpLoading ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Sparkles className="w-4 h-4" />}
                      <span>Tahmin Et (Predict)</span>
                    </button>
                  </div>
                </div>

                {/* NTP Prediction Output */}
                {ntpData && (
                  <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 font-mono text-xs">
                    {/* Top Candidates Table & Bars */}
                    <div className="lg:col-span-2 glass-panel p-5 rounded-2xl border border-indigo-500/30 bg-slate-900/60 space-y-4">
                      <div className="flex items-center justify-between border-b border-slate-800 pb-3">
                        <span className="font-bold text-indigo-300">
                          Sonraki Token Tahmin Sıralaması (Top Adaylar):
                        </span>
                        <span className="text-slate-400 text-[11px]">
                          Toplam {ntpData.token_count} Token Analiz Edildi
                        </span>
                      </div>

                      <div className="space-y-3">
                        {ntpData.top_candidates.map((cand: any, idx: number) => (
                          <div key={idx} className="space-y-1">
                            <div className="flex justify-between items-center text-xs">
                              <span className="font-bold text-slate-200">
                                #{idx + 1} &quot;{cand.token_str}&quot;
                              </span>
                              <div className="flex items-center space-x-3 text-slate-400">
                                <span>Logit: {cand.raw_logit}</span>
                                <span className="font-bold text-indigo-400">{cand.percentage}%</span>
                              </div>
                            </div>
                            <div className="h-2 w-full bg-slate-800 rounded-full overflow-hidden">
                              <div
                                className="h-full bg-gradient-to-r from-indigo-500 to-purple-500 rounded-full"
                                style={{ width: `${Math.max(cand.percentage, 2)}%` }}
                              />
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>

                    {/* Stats & Entropy Card */}
                    <div className="space-y-6">
                      <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4">
                        <h4 className="font-bold text-slate-200">Dağılım İstatistikleri:</h4>
                        <div className="space-y-2">
                          <div className="p-3 rounded-lg bg-black/40 border border-slate-800">
                            <span className="text-[10px] text-slate-500 block">En Olası Token:</span>
                            <span className="text-base font-bold text-emerald-300">
                              &quot;{ntpData.selected_token_str}&quot;
                            </span>
                          </div>
                          <div className="p-3 rounded-lg bg-black/40 border border-slate-800">
                            <span className="text-[10px] text-slate-500 block">Shannon Entropisi:</span>
                            <span className="text-base font-bold text-indigo-300">
                              {ntpData.entropy} bits
                            </span>
                            <span className="text-[10px] text-slate-500 block mt-0.5">
                              Düşük entropi = Model kararlı; Yüksek entropi = Kararsızlık
                            </span>
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* SUBTAB 3: SAMPLING STRATEGIES */}
            {miniGptSubTab === 'sampling_lab' && (
              <div className="space-y-6">
                <div className="glass-panel p-5 rounded-2xl border border-amber-500/20 bg-gradient-to-r from-amber-950/20 via-slate-900/40 to-slate-900/30">
                  <div className="flex items-start space-x-3.5">
                    <div className="p-2.5 rounded-xl bg-amber-500/10 border border-amber-500/30 text-amber-400 shrink-0">
                      <Sliders className="w-5 h-5" />
                    </div>
                    <div className="space-y-1">
                      <h3 className="font-semibold text-amber-200 text-sm">
                        Örnekleme Stratejileri Laboratuvarı: Olasılık Dağılımını Yönetmek
                      </h3>
                      <p className="text-xs text-slate-300 leading-relaxed">
                        Modelin ürettiği logit skorları doğrudan kullanılamaz; örnekleme teknikleriyle filtrelenir ve şekillendirilir.
                      </p>
                    </div>
                  </div>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-6 font-mono text-xs">
                  {/* Greedy Search */}
                  <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-3">
                    <div className="flex items-center justify-between">
                      <span className="font-bold text-amber-300">GREEDY SEARCH (ArgMax)</span>
                      <span className="text-[10px] px-2 py-0.5 rounded bg-amber-500/20 text-amber-300">T → 0</span>
                    </div>
                    <p className="text-slate-400 leading-relaxed">
                      Her adımda en yüksek logit değerine sahip tek token seçilir (P=1.0).
                    </p>
                    <div className="p-3 rounded-xl bg-black/40 border border-slate-800 text-slate-300 space-y-1">
                      <div><strong>Avantajı:</strong> Hızlı, deterministik, matematiksel sorgular için ideal.</div>
                      <div><strong>Dezavantajı:</strong> Yaratıcılığı öldürür, sonsuz döngülere ve tekrarlara takılır.</div>
                    </div>
                  </div>

                  {/* Temperature Scaling */}
                  <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-3">
                    <div className="flex items-center justify-between">
                      <span className="font-bold text-cyan-300">TEMPERATURE SCALING (τ)</span>
                      <span className="text-[10px] px-2 py-0.5 rounded bg-cyan-500/20 text-cyan-300">z / τ</span>
                    </div>
                    <p className="text-slate-400 leading-relaxed">
                      Tüm logit değerleri τ katsayısına bölünür. τ &lt; 1 olasılıkları sivrileştirirken, τ &gt; 1 dağılımı düzleştirir.
                    </p>
                    <div className="p-3 rounded-xl bg-black/40 border border-slate-800 text-slate-300 space-y-1">
                      <div><strong>T = 0.2:</strong> Tutucu, odaklı yanıtlar (Kod yazımı, özetleme).</div>
                      <div><strong>T = 1.2:</strong> Yaratıcı, sürprizli yanıtlar (Şiir, hikaye).</div>
                    </div>
                  </div>

                  {/* Top-K Sampling */}
                  <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-3">
                    <div className="flex items-center justify-between">
                      <span className="font-bold text-violet-300">TOP-K SAMPLING</span>
                      <span className="text-[10px] px-2 py-0.5 rounded bg-violet-500/20 text-violet-300">Fan et al., 2018</span>
                    </div>
                    <p className="text-slate-400 leading-relaxed">
                      Sadece en yüksek olasılıklı K adet token havuzda tutulur; kalan tüm kuyruk sıfırlanır.
                    </p>
                    <div className="p-3 rounded-xl bg-black/40 border border-slate-800 text-slate-300 space-y-1">
                      <div><strong>Amacı:</strong> Mantıksız veya alakasız kelimelerin seçilmesini donanımsal olarak engeller.</div>
                    </div>
                  </div>

                  {/* Top-P (Nucleus) Sampling */}
                  <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-3">
                    <div className="flex items-center justify-between">
                      <span className="font-bold text-emerald-300">TOP-P (NUCLEUS) SAMPLING</span>
                      <span className="text-[10px] px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300">Holtzman et al., 2019</span>
                    </div>
                    <p className="text-slate-400 leading-relaxed">
                      Sabit K sayısı yerine; kümülatif olasılık toplamı p değerine (örn. 0.90) ulaşana kadar en iyi token&apos;lar dinamik seçilir.
                    </p>
                    <div className="p-3 rounded-xl bg-black/40 border border-slate-800 text-slate-300 space-y-1">
                      <div><strong>Avantajı:</strong> Kesin bağlamlarda 2 token, belirsiz bağlamlarda 50 token seçerek akıllı uyum sağlar.</div>
                    </div>
                  </div>
                </div>
              </div>
            )}

            {/* SUBTAB 4: MINI-GPT ARCHITECTURE & PERPLEXITY */}
            {miniGptSubTab === 'architecture' && (
              <div className="space-y-6">
                <div className="glass-panel p-5 rounded-2xl border border-emerald-500/20 bg-gradient-to-r from-emerald-950/20 via-slate-900/40 to-slate-900/30">
                  <div className="flex items-start space-x-3.5">
                    <div className="p-2.5 rounded-xl bg-emerald-500/10 border border-emerald-500/30 text-emerald-400 shrink-0">
                      <Layers className="w-5 h-5" />
                    </div>
                    <div className="space-y-1">
                      <h3 className="font-semibold text-emerald-200 text-sm">
                        Mini-GPT Causal Decoder Mimarisi ve Perplexity Değerlendirmesi
                      </h3>
                      <p className="text-xs text-slate-300 leading-relaxed">
                        Mini-GPT; kelime gömmeleri (Embedding), sinüzoidal pozisyon kodlaması, 3 katmanlı Pre-LN / RMSNorm Transformer blokları ve ağırlık paylaşımlı (Weight-Tied) LM Head projeksiyonundan oluşur.
                      </p>
                    </div>
                  </div>
                </div>

                {/* Loss & Perplexity Interactive Evaluator */}
                <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4 font-mono text-xs">
                  <div className="space-y-1.5">
                    <label className="text-slate-400 block">Değerlendirilecek Metin:</label>
                    <div className="flex flex-col sm:flex-row gap-3">
                      <input
                        id="eval-text-input"
                        type="text"
                        value={evalText}
                        onChange={(e) => setEvalText(e.target.value)}
                        className="flex-1 bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-sm text-slate-100 font-mono focus:outline-none focus:border-emerald-500"
                      />
                      <button
                        id="btn-run-loss-eval"
                        onClick={() => runLossEvaluation()}
                        disabled={evalLoading}
                        className="px-4 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white font-medium shadow-lg shadow-emerald-600/30 flex items-center justify-center space-x-1.5"
                      >
                        {evalLoading ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Gauge className="w-4 h-4" />}
                        <span>PPL Hesapla</span>
                      </button>
                    </div>
                  </div>

                  {evalResult && (
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-3 border-t border-slate-800">
                      <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800 space-y-1">
                        <span className="text-[10px] text-slate-500 block">Cross-Entropy Loss:</span>
                        <span className="text-2xl font-bold text-slate-200">{evalResult.loss}</span>
                        <span className="text-[11px] text-slate-400 block">
                          Hedef token log-olasılıklarının negatif ortalaması
                        </span>
                      </div>
                      <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800 space-y-1">
                        <span className="text-[10px] text-slate-500 block">Perplexity (PPL):</span>
                        <span className="text-2xl font-bold text-emerald-400">{evalResult.perplexity}</span>
                        <span className="text-[11px] text-slate-400 block">
                          Model bir sonraki adımda ortalama {evalResult.perplexity} olası token arasında tereddüt ediyor
                        </span>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
  );
}
