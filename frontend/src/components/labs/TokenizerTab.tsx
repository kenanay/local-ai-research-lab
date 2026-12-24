'use client';

import React from 'react';
import {
  Binary,
  Box,
  CheckCircle2,
  Cpu,
  FileCode,
  Flame,
  Gauge,
  Hash,
  Layers,
  Lightbulb,
  Play,
  RefreshCw,
  Split,
  Table
} from 'lucide-react';

export function TokenizerTab({ ctx }: { ctx: any }) {
  const {
    activeModelName,
    canonicalRecords,
    compareLoading,
    compareResult,
    compareText,
    handleCompareTokenizers,
    handleSelectModel,
    handleTraceSteps,
    handleTrainTokenizer,
    runTokenizerSim,
    setCompareText,
    setStepWord,
    setTokSubTab,
    setTokenizerText,
    setTrainCustomCorpus,
    setTrainTokName,
    setTrainUseCanonical,
    setTrainVocabSize,
    stepLoading,
    stepTraceResult,
    stepWord,
    tokSubTab,
    tokenColors,
    tokenizerModels,
    tokenizerResult,
    tokenizerText,
    trainCustomCorpus,
    trainTokLoading,
    trainTokName,
    trainTokResult,
    trainUseCanonical,
    trainVocabSize,
    vocabStats,
  } = ctx;

  return (
          <div className="space-y-6">
            {/* Hero Banner */}
            <div className="relative overflow-hidden rounded-2xl glass-panel p-6 sm:p-8 border border-slate-800">
              <div className="absolute top-0 right-0 w-96 h-96 bg-cyan-500/10 rounded-full blur-3xl pointer-events-none -mr-20 -mt-20" />
              <div className="relative z-10 max-w-3xl space-y-3">
                <div className="inline-flex items-center space-x-2 text-xs font-semibold px-2.5 py-1 rounded-full bg-cyan-500/10 text-cyan-400 border border-cyan-500/20">
                  <Binary className="w-3.5 h-3.5" />
                  <span>Faz 3 — Tokenizer Lab & Vocab Derleyicisi</span>
                </div>
                <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-white">
                  Kelimelerden Sayılara: <span className="bg-gradient-to-r from-cyan-400 via-indigo-300 to-emerald-300 bg-clip-text text-transparent">Subword (BPE) & Paradigma Analizi</span>
                </h1>
                <p className="text-sm sm:text-base text-slate-300 leading-relaxed">
                  Karakter bazlı tokenizasyonun O(N²) Transformer dikkat patlaması ile kelime bazlı tokenizasyonun sonsuz sözlük ve OOV (&lt;unk&gt;) riskini dengeleyen Byte Pair Encoding (BPE) algoritmasını sıfırdan eğitin, yaşam döngüsünü adımlayın ve paradigmaları kıyaslayın.
                </p>
              </div>

              {/* Status Bar */}
              <div className="mt-6 pt-5 border-t border-slate-800/80 flex flex-wrap items-center justify-between gap-4 text-xs text-slate-400">
                <div className="flex flex-wrap items-center gap-3">
                  <div className="px-3 py-1.5 rounded-lg bg-slate-900/80 border border-slate-800 flex items-center space-x-2">
                    <span className="w-2 h-2 rounded-full bg-cyan-400 animate-pulse" />
                    <span className="text-slate-300 font-mono">Aktif Model: <strong>{activeModelName}</strong></span>
                  </div>
                  <div className="px-3 py-1.5 rounded-lg bg-slate-900/80 border border-slate-800 font-mono text-slate-300">
                    Sözlük: <strong className="text-cyan-300">{vocabStats?.total_vocab_size || 120}</strong> token
                  </div>
                  <div className="px-3 py-1.5 rounded-lg bg-slate-900/80 border border-slate-800 font-mono text-slate-300">
                    Merges: <strong className="text-indigo-300">{vocabStats?.merges_count || 82}</strong> kural
                  </div>
                </div>

                <div className="flex items-center space-x-2">
                  <span className="text-slate-400">Model Değiştir:</span>
                  <select
                    value={activeModelName}
                    onChange={(e) => handleSelectModel(e.target.value)}
                    className="bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1 text-xs text-cyan-300 font-mono focus:outline-none focus:border-cyan-500"
                  >
                    {tokenizerModels.map((m: any) => (
                      <option key={m.name} value={m.name}>
                        {m.name} ({m.vocab_size} vocab)
                      </option>
                    ))}
                  </select>
                </div>
              </div>
            </div>

            {/* Sub-Navigation Tabs */}
            <div className="flex flex-wrap items-center gap-2 border-b border-slate-800 pb-3">
              <button
                onClick={() => setTokSubTab('playground')}
                className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-xs sm:text-sm font-medium transition-all ${
                  tokSubTab === 'playground'
                    ? 'bg-cyan-600 text-white shadow-lg shadow-cyan-600/30 font-semibold'
                    : 'text-slate-400 hover:text-white hover:bg-slate-900'
                }`}
              >
                <Binary className="w-4 h-4" />
                <span>BPE Playground & Rozetler</span>
              </button>
              <button
                onClick={() => setTokSubTab('pipeline')}
                className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-xs sm:text-sm font-medium transition-all ${
                  tokSubTab === 'pipeline'
                    ? 'bg-cyan-600 text-white shadow-lg shadow-cyan-600/30 font-semibold'
                    : 'text-slate-400 hover:text-white hover:bg-slate-900'
                }`}
              >
                <Layers className="w-4 h-4" />
                <span>Yaşam Döngüsü (Pipeline)</span>
              </button>
              <button
                onClick={() => setTokSubTab('train')}
                className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-xs sm:text-sm font-medium transition-all ${
                  tokSubTab === 'train'
                    ? 'bg-cyan-600 text-white shadow-lg shadow-cyan-600/30 font-semibold'
                    : 'text-slate-400 hover:text-white hover:bg-slate-900'
                }`}
              >
                <Cpu className="w-4 h-4" />
                <span>Sözlük Eğitimi (Train BPE)</span>
              </button>
              <button
                onClick={() => setTokSubTab('trace')}
                className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-xs sm:text-sm font-medium transition-all ${
                  tokSubTab === 'trace'
                    ? 'bg-cyan-600 text-white shadow-lg shadow-cyan-600/30 font-semibold'
                    : 'text-slate-400 hover:text-white hover:bg-slate-900'
                }`}
              >
                <Split className="w-4 h-4" />
                <span>Adım Adım Merges (Trace)</span>
              </button>
              <button
                onClick={() => setTokSubTab('compare')}
                className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-xs sm:text-sm font-medium transition-all ${
                  tokSubTab === 'compare'
                    ? 'bg-cyan-600 text-white shadow-lg shadow-cyan-600/30 font-semibold'
                    : 'text-slate-400 hover:text-white hover:bg-slate-900'
                }`}
              >
                <Gauge className="w-4 h-4" />
                <span>3-Paradigma Kıyaslama</span>
              </button>
            </div>

            {/* 1. SUB-TAB: PLAYGROUND */}
            {tokSubTab === 'playground' && (
              <div className="space-y-6">
                <div className="glass-panel rounded-2xl p-6 border border-slate-800 space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div>
                      <h3 className="text-lg font-bold text-white flex items-center space-x-2">
                        <Binary className="w-5 h-5 text-cyan-400" />
                        <span>Canlı BPE Tokenizer & Rozet Ayrıştırıcı</span>
                      </h3>
                      <p className="text-xs text-slate-400">
                        Metnin tamsayı ID vektörlerine dönüştürülmesi ve sözlük sıkıştırma oranları
                      </p>
                    </div>

                    {/* Presets */}
                    <div className="flex flex-wrap items-center gap-1.5 text-xs">
                      <span className="text-slate-500 text-[11px]">Hazır Örnekler:</span>
                      {[
                        "Kütahya'da eğitim çalışmaları yürütülmektedir.",
                        "Transformer mimarisi dil modellerini kökten değiştirdi.",
                        "Çekoslovakyalılaştıramadıklarımızdanmışsınızcasına",
                        "Yapay zeka modelleri derin öğrenme ile eğitilir."
                      ].map((preset, idx) => (
                        <button
                          key={idx}
                          onClick={() => {
                            setTokenizerText(preset);
                            runTokenizerSim(preset);
                          }}
                          className="px-2 py-1 rounded-md bg-slate-800/80 hover:bg-slate-700 border border-slate-700/60 text-slate-300 text-[11px] font-mono transition-colors truncate max-w-[180px]"
                          title={preset}
                        >
                          {preset.split(' ')[0]}...
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="space-y-3">
                    <textarea
                      rows={3}
                      value={tokenizerText}
                      onChange={(e) => setTokenizerText(e.target.value)}
                      className="w-full bg-slate-900/90 border border-slate-700/80 rounded-xl px-4 py-3 text-sm text-white focus:outline-none focus:border-cyan-500 font-mono"
                      placeholder="Tokenize edilecek metni yazın..."
                    />
                    <div className="flex items-center justify-between text-xs text-slate-400">
                      <span>{tokenizerText.length} Karakter | {tokenizerText.split(/\s+/).filter(Boolean).length} Kelime</span>
                      <button
                        onClick={() => runTokenizerSim()}
                        className="px-6 py-2.5 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white font-medium text-sm transition-all flex items-center space-x-2 shadow-lg shadow-cyan-600/30"
                      >
                        <Play className="w-4 h-4 fill-white" />
                        <span>Tokenize Et</span>
                      </button>
                    </div>
                  </div>
                </div>

                {/* Metrics & Token Display */}
                {tokenizerResult && (
                  <div className="glass-panel rounded-2xl p-6 border border-slate-800 space-y-6">
                    <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
                      <div className="p-3.5 rounded-xl bg-slate-900/70 border border-slate-800">
                        <span className="text-[11px] text-slate-400 block">Karakter</span>
                        <span className="text-lg font-bold text-white font-mono">{tokenizerResult.character_count}</span>
                      </div>
                      <div className="p-3.5 rounded-xl bg-slate-900/70 border border-slate-800">
                        <span className="text-[11px] text-slate-400 block">Kelime</span>
                        <span className="text-lg font-bold text-cyan-300 font-mono">{tokenizerResult.word_count}</span>
                      </div>
                      <div className="p-3.5 rounded-xl bg-slate-900/70 border border-slate-800">
                        <span className="text-[11px] text-slate-400 block">Subword Token</span>
                        <span className="text-lg font-bold text-indigo-400 font-mono">{tokenizerResult.subword_token_count}</span>
                      </div>
                      <div className="p-3.5 rounded-xl bg-slate-900/70 border border-slate-800">
                        <span className="text-[11px] text-slate-400 block">Sıkıştırma</span>
                        <span className="text-lg font-bold text-emerald-400 font-mono">{tokenizerResult.compression_ratio}x</span>
                      </div>
                      <div className="p-3.5 rounded-xl bg-slate-900/70 border border-slate-800">
                        <span className="text-[11px] text-slate-400 block">Token / Kelime</span>
                        <span className="text-lg font-bold text-amber-300 font-mono">{tokenizerResult.tokens_per_word || (tokenizerResult.subword_token_count / Math.max(tokenizerResult.word_count, 1)).toFixed(2)}</span>
                      </div>
                      <div className="p-3.5 rounded-xl bg-slate-900/70 border border-slate-800">
                        <span className="text-[11px] text-slate-400 block">OOV (&lt;unk&gt;)</span>
                        <span className="text-lg font-bold text-emerald-300 font-mono">%{tokenizerResult.oov_rate || 0}</span>
                      </div>
                    </div>

                    {/* Token Badges */}
                    <div>
                      <div className="flex items-center justify-between mb-3">
                        <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                          Ayrıştırılan Subword Tokenlar ({tokenizerResult.tokens.length} Adet)
                        </h4>
                        <span className="text-[11px] text-slate-500 font-mono">
                          Her kutu model embedding tablosundaki tek bir girdiyi temsil eder
                        </span>
                      </div>
                      <div className="flex flex-wrap gap-2.5 p-4 rounded-xl bg-black/40 border border-slate-800/80 min-h-[90px]">
                        {tokenizerResult.tokens.map((t: any, idx: number) => {
                          const colorClass = tokenColors[t.color_index % tokenColors.length];
                          const hasWordEnd = t.token.includes('</w>');
                          const cleanDisplay = t.token.replace('</w>', '');
                          return (
                            <div
                              key={idx}
                              className={`px-3 py-1.5 rounded-lg border text-xs font-mono flex items-center space-x-2 transition-all hover:scale-105 shadow-sm ${colorClass}`}
                            >
                              <span className="font-semibold">{cleanDisplay}</span>
                              {hasWordEnd && (
                                <span className="text-[9px] text-slate-400 bg-slate-800/60 px-1 py-0.2 rounded" title="Kelime Sonu İşareti">
                                  _
                                </span>
                              )}
                              <span className="text-[10px] opacity-75 bg-black/40 px-1.5 py-0.5 rounded">
                                ID:{t.id}
                              </span>
                              <span className="text-[9px] opacity-60">
                                {t.bytes}B
                              </span>
                            </div>
                          );
                        })}
                      </div>
                    </div>

                    {/* Roundtrip Decode Verification */}
                    <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800 flex flex-wrap items-center justify-between gap-3 text-xs font-mono">
                      <div className="flex items-center space-x-2 text-emerald-400">
                        <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                        <span className="font-bold">Kayıpsız Rekonstrüksiyon Doğrulandı (Decode):</span>
                      </div>
                      <span className="text-slate-300 bg-black/50 px-3 py-1.5 rounded-lg border border-slate-800/60 text-xs truncate max-w-xl">
                        &quot;{tokenizerResult.decoded_verification || tokenizerResult.text}&quot;
                      </span>
                    </div>

                    {/* Pedagogical Note */}
                    <div className="p-4 rounded-xl bg-indigo-950/20 border border-indigo-800/30 flex items-start space-x-3 text-xs">
                      <Lightbulb className="w-5 h-5 text-indigo-400 shrink-0 mt-0.5" />
                      <div className="space-y-1">
                        <span className="font-bold text-indigo-300">Neden Subword (BPE) Seçildi?</span>
                        <p className="text-slate-300 leading-relaxed">
                          Türkçe sondan eklemeli bir dildir (&quot;çalışmaları&quot;, &quot;yürütülmektedir&quot;). Kelime bazlı tokenizasyon her ek için yeni kelime oluşturarak sözlüğü milyonlara ulaştırır ve bilinmeyen kelimeleri &lt;unk&gt; yapar. Karakter bazlı yöntem ise dizilim uzunluğunu aşırı uzatarak Transformer&apos;ın O(N²) dikkat hesaplamasını kilitler. BPE, sık geçen kök ve ekleri dinamik birleştirerek en optimum noktayı bulur.
                        </p>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* 2. SUB-TAB: PIPELINE (YAŞAM DÖNGÜSÜ) */}
            {tokSubTab === 'pipeline' && (
              <div className="space-y-6">
                <div className="glass-panel rounded-2xl p-6 border border-slate-800 space-y-4">
                  <div>
                    <h3 className="text-lg font-bold text-white flex items-center space-x-2">
                      <Layers className="w-5 h-5 text-cyan-400" />
                      <span>Uçtan Uca Tokenizasyon Yaşam Döngüsü (Pipeline)</span>
                    </h3>
                    <p className="text-xs text-slate-400">
                      Ham insan metninin model tensörlerine (input_ids) evrilmesinin 5 kritik adımı
                    </p>
                  </div>

                  {/* Stepper Flow */}
                  <div className="grid grid-cols-1 md:grid-cols-5 gap-3 pt-2">
                    <div className="p-4 rounded-xl bg-slate-900/80 border border-cyan-500/30 space-y-2">
                      <div className="flex items-center space-x-2 text-cyan-400 text-xs font-bold font-mono">
                        <span className="w-5 h-5 rounded-full bg-cyan-500/20 flex items-center justify-center">1</span>
                        <span>Ham Girdi</span>
                      </div>
                      <p className="text-[11px] text-slate-400">Kullanıcı veya dokümandan gelen saf string.</p>
                      <div className="p-2 rounded bg-black/60 font-mono text-[11px] text-slate-300 truncate">
                        &quot;{tokenizerText}&quot;
                      </div>
                    </div>

                    <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800 space-y-2">
                      <div className="flex items-center space-x-2 text-indigo-400 text-xs font-bold font-mono">
                        <span className="w-5 h-5 rounded-full bg-indigo-500/20 flex items-center justify-center">2</span>
                        <span>Normalizasyon</span>
                      </div>
                      <p className="text-[11px] text-slate-400">Unicode NFKC standartlaştırması ve boşluk düzeni.</p>
                      <div className="p-2 rounded bg-black/60 font-mono text-[11px] text-indigo-300 truncate">
                        NFKC: &quot;{tokenizerText.trim()}&quot;
                      </div>
                    </div>

                    <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800 space-y-2">
                      <div className="flex items-center space-x-2 text-amber-400 text-xs font-bold font-mono">
                        <span className="w-5 h-5 rounded-full bg-amber-500/20 flex items-center justify-center">3</span>
                        <span>Pre-Tokenization</span>
                      </div>
                      <p className="text-[11px] text-slate-400">Kelimelerin ve noktalamaların regex ile ayrıştırılması.</p>
                      <div className="p-2 rounded bg-black/60 font-mono text-[11px] text-amber-300 truncate">
                        [{tokenizerText.split(/\s+/).slice(0, 3).map((w: string) => `"${w}"`).join(', ')}...]
                      </div>
                    </div>

                    <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800 space-y-2">
                      <div className="flex items-center space-x-2 text-emerald-400 text-xs font-bold font-mono">
                        <span className="w-5 h-5 rounded-full bg-emerald-500/20 flex items-center justify-center">4</span>
                        <span>Subword BPE</span>
                      </div>
                      <p className="text-[11px] text-slate-400">Merges kurallarıyla alt kelime parçalarına birleştirme.</p>
                      <div className="p-2 rounded bg-black/60 font-mono text-[11px] text-emerald-300 truncate">
                        {tokenizerResult?.tokens ? `[${tokenizerResult.tokens.slice(0, 3).map((t: any) => `"${t.token}"`).join(', ')}...]` : 'Subwords'}
                      </div>
                    </div>

                    <div className="p-4 rounded-xl bg-slate-900/80 border border-purple-500/30 space-y-2">
                      <div className="flex items-center space-x-2 text-purple-400 text-xs font-bold font-mono">
                        <span className="w-5 h-5 rounded-full bg-purple-500/20 flex items-center justify-center">5</span>
                        <span>Token ID Vektörü</span>
                      </div>
                      <p className="text-[11px] text-slate-400">Vocab lookup eşlemesi: torch.LongTensor([B, S]).</p>
                      <div className="p-2 rounded bg-black/60 font-mono text-[11px] text-purple-300 truncate">
                        {tokenizerResult?.tokens ? `[${tokenizerResult.tokens.slice(0, 4).map((t: any) => t.id).join(', ')}...]` : '[2, 14, 52, 3]'}
                      </div>
                    </div>
                  </div>

                  {/* PyTorch Integration Code Box */}
                  <div className="mt-4 p-4 rounded-xl bg-black/60 border border-slate-800 font-mono text-xs text-slate-300 space-y-2">
                    <div className="text-slate-500 text-[11px] flex items-center space-x-2">
                      <FileCode className="w-4 h-4 text-cyan-400" />
                      <span>PyTorch Model Girişi Eşlemesi:</span>
                    </div>
                    <pre className="text-cyan-300">
{`# 1. Token ID tensörü oluşturma (Batch Size: 1, Sequence Length: ${tokenizerResult?.subword_token_count || 8})
input_ids = torch.tensor([[${tokenizerResult?.tokens ? tokenizerResult.tokens.map((t: any) => t.id).join(', ') : '2, 73, 76, 51, 3'}]], dtype=torch.long)

# 2. Embedding Katmanı (Vocab: ${vocabStats?.total_vocab_size || 120}, Dim: 768)
embedding = torch.nn.Embedding(num_embeddings=${vocabStats?.total_vocab_size || 120}, embedding_dim=768)
token_embeddings = embedding(input_ids)  # Shape: [1, ${tokenizerResult?.subword_token_count || 8}, 768]`}
                    </pre>
                  </div>
                </div>
              </div>
            )}

            {/* 3. SUB-TAB: TRAIN BPE (SÖZLÜK EĞİTİMİ) */}
            {tokSubTab === 'train' && (
              <div className="space-y-6">
                <div className="glass-panel rounded-2xl p-6 border border-slate-800 space-y-5">
                  <div>
                    <h3 className="text-lg font-bold text-white flex items-center space-x-2">
                      <Cpu className="w-5 h-5 text-cyan-400" />
                      <span>BPE Tokenizer Eğitimi (Vocab & Merges Derleyicisi)</span>
                    </h3>
                    <p className="text-xs text-slate-400">
                      Canonical Parquet veri setinden veya özel metin korpusundan frekans analiziyle iteratif merges kuralları üretin
                    </p>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-3 gap-6 pt-2">
                    <div className="space-y-2">
                      <label className="text-xs text-slate-400 block font-medium">Model Adı</label>
                      <input
                        type="text"
                        value={trainTokName}
                        onChange={(e) => setTrainTokName(e.target.value)}
                        className="w-full bg-slate-900 border border-slate-700 rounded-xl px-3.5 py-2 text-sm text-white font-mono focus:outline-none focus:border-cyan-500"
                        placeholder="Örn: mini-gpt-bpe"
                      />
                    </div>

                    <div className="space-y-2">
                      <div className="flex justify-between text-xs">
                        <span className="text-slate-400 font-medium">Hedef Sözlük Boyutu (Vocab Size):</span>
                        <span className="font-bold text-cyan-400 font-mono">{trainVocabSize} Token</span>
                      </div>
                      <input
                        type="range"
                        min="50"
                        max="1000"
                        step="25"
                        value={trainVocabSize}
                        onChange={(e) => setTrainVocabSize(Number(e.target.value))}
                        className="w-full accent-cyan-500 cursor-pointer"
                      />
                      <div className="flex justify-between text-[10px] text-slate-500 font-mono">
                        <span>50 (Minimal)</span>
                        <span>500 (Dengeli)</span>
                        <span>1000 (Geniş)</span>
                      </div>
                    </div>

                    <div className="space-y-2">
                      <label className="text-xs text-slate-400 block font-medium">Korpus Kaynağı</label>
                      <button
                        onClick={() => setTrainUseCanonical(!trainUseCanonical)}
                        className={`w-full py-2 px-3.5 rounded-xl border text-xs font-mono flex items-center justify-between transition-colors ${
                          trainUseCanonical 
                            ? 'bg-cyan-500/10 border-cyan-500/40 text-cyan-300' 
                            : 'bg-slate-900 border-slate-700 text-slate-400'
                        }`}
                      >
                        <span>{trainUseCanonical ? '✓ Canonical Veri Seti (Parquet)' : 'Özel Metin Korpusu'}</span>
                        <span className="text-[10px] opacity-75">{canonicalRecords.length} Örnek</span>
                      </button>
                    </div>
                  </div>

                  {!trainUseCanonical && (
                    <div className="space-y-2 pt-2">
                      <label className="text-xs text-slate-400 block">Özel Türkçe Korpus Metni (Eğitim için):</label>
                      <textarea
                        rows={3}
                        value={trainCustomCorpus}
                        onChange={(e) => setTrainCustomCorpus(e.target.value)}
                        className="w-full bg-slate-900 border border-slate-700 rounded-xl px-4 py-2.5 text-xs text-white font-mono focus:outline-none focus:border-cyan-500"
                        placeholder="Eğitim korpusunu buraya yapıştırın..."
                      />
                    </div>
                  )}

                  <div className="flex justify-end pt-2">
                    <button
                      onClick={handleTrainTokenizer}
                      disabled={trainTokLoading}
                      className="px-6 py-2.5 rounded-xl bg-cyan-600 hover:bg-cyan-500 disabled:opacity-50 text-white font-medium text-sm transition-all flex items-center space-x-2 shadow-lg shadow-cyan-600/30"
                    >
                      <RefreshCw className={`w-4 h-4 ${trainTokLoading ? 'animate-spin' : ''}`} />
                      <span>{trainTokLoading ? 'BPE Eğitiliyor...' : 'BPE Modelini Eğit & Kaydet'}</span>
                    </button>
                  </div>
                </div>

                {/* Train Result & Merges Table */}
                {trainTokResult && (
                  <div className="glass-panel rounded-2xl p-6 border border-slate-800 space-y-6">
                    <div className="p-4 rounded-xl bg-emerald-950/20 border border-emerald-500/30 flex items-start space-x-3">
                      <CheckCircle2 className="w-5 h-5 text-emerald-400 shrink-0 mt-0.5" />
                      <div>
                        <h4 className="text-sm font-bold text-white">{trainTokResult.pedagogy.title}</h4>
                        <p className="text-xs text-slate-300 mt-1">{trainTokResult.pedagogy.what_done}</p>
                        <p className="text-[11px] text-emerald-400 font-mono mt-2">{trainTokResult.pedagogy.storage}</p>
                      </div>
                    </div>

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                      {/* Top Merges Table */}
                      <div className="space-y-3">
                        <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 flex items-center space-x-2">
                          <Table className="w-4 h-4 text-indigo-400" />
                          <span>İlk 10 Birleştirme Kuralı (Top Merges)</span>
                        </h4>
                        <div className="overflow-x-auto rounded-xl border border-slate-800">
                          <table className="w-full text-left text-xs font-mono">
                            <thead className="bg-slate-900/80 text-slate-400 text-[11px]">
                              <tr>
                                <th className="p-2.5">Adım</th>
                                <th className="p-2.5">Sol Token</th>
                                <th className="p-2.5">Sağ Token</th>
                                <th className="p-2.5">Birleşen</th>
                                <th className="p-2.5 text-right">Frekans</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-800/60 bg-black/30">
                              {trainTokResult.stats.top_merges.map((m: any, idx: number) => (
                                <tr key={idx} className="hover:bg-slate-900/50">
                                  <td className="p-2.5 text-slate-500">#{m.step}</td>
                                  <td className="p-2.5 text-cyan-300">&quot;{m.pair[0]}&quot;</td>
                                  <td className="p-2.5 text-indigo-300">&quot;{m.pair[1]}&quot;</td>
                                  <td className="p-2.5 text-emerald-300 font-bold">&quot;{m.merged_token}&quot;</td>
                                  <td className="p-2.5 text-right text-amber-300">{m.frequency}x</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>

                      {/* Longest Subwords in Vocab */}
                      <div className="space-y-3">
                        <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 flex items-center space-x-2">
                          <Hash className="w-4 h-4 text-emerald-400" />
                          <span>Sözlükteki En Uzun Alt-Kelimeler</span>
                        </h4>
                        <div className="flex flex-wrap gap-2 p-4 rounded-xl bg-black/40 border border-slate-800 min-h-[160px]">
                          {vocabStats?.longest_tokens?.map((tok: string, idx: number) => (
                            <span
                              key={idx}
                              className="px-2.5 py-1 rounded-lg bg-emerald-500/10 border border-emerald-500/30 text-emerald-300 font-mono text-xs"
                            >
                              {tok}
                            </span>
                          )) || (
                            <span className="text-slate-500 text-xs">Yükleniyor...</span>
                          )}
                        </div>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* 4. SUB-TAB: TRACE (ADIM ADIM BİRLEŞTİRME) */}
            {tokSubTab === 'trace' && (
              <div className="space-y-6">
                <div className="glass-panel rounded-2xl p-6 border border-slate-800 space-y-4">
                  <div>
                    <h3 className="text-lg font-bold text-white flex items-center space-x-2">
                      <Split className="w-5 h-5 text-cyan-400" />
                      <span>Kelime Üzerinde Adım Adım BPE Merges İzleyici</span>
                    </h3>
                    <p className="text-xs text-slate-400">
                      Tek bir kelimenin BPE kuralları uygulandıkça karakter seviyesinden alt kelimelere nasıl evrildiğinin izini sürün
                    </p>
                  </div>

                  <div className="flex flex-wrap items-center gap-3">
                    <input
                      type="text"
                      value={stepWord}
                      onChange={(e) => setStepWord(e.target.value)}
                      className="bg-slate-900 border border-slate-700 rounded-xl px-4 py-2 text-sm text-white font-mono focus:outline-none focus:border-cyan-500 min-w-[240px]"
                      placeholder="Kelime girin (örn: modelleri)"
                    />
                    <button
                      onClick={() => handleTraceSteps()}
                      disabled={stepLoading}
                      className="px-5 py-2 rounded-xl bg-cyan-600 hover:bg-cyan-500 disabled:opacity-50 text-white font-medium text-sm transition-all flex items-center space-x-2 shadow-lg shadow-cyan-600/30"
                    >
                      <Play className="w-4 h-4 fill-white" />
                      <span>{stepLoading ? 'İzleniyor...' : 'Adım Adım İzle'}</span>
                    </button>

                    <div className="flex items-center gap-1 text-xs text-slate-400">
                      <span className="text-slate-500">Örnekler:</span>
                      {['modelleri', 'öğrenmektedir', 'yürütülmektedir', 'yapay', 'dikkat'].map((w) => (
                        <button
                          key={w}
                          onClick={() => {
                            setStepWord(w);
                            handleTraceSteps(w);
                          }}
                          className="px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 font-mono text-[11px]"
                        >
                          {w}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>

                {/* Trace Step Cards */}
                {stepTraceResult && (
                  <div className="glass-panel rounded-2xl p-6 border border-slate-800 space-y-4">
                    <div className="flex items-center justify-between border-b border-slate-800 pb-3">
                      <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                        Kelime: &quot;<strong className="text-white">{stepTraceResult.word}</strong>&quot; — Toplam {stepTraceResult.total_steps} Merge Adımı
                      </h4>
                      <span className="text-xs text-cyan-400 font-mono">
                        Nihai: [{stepTraceResult.final_tokens.map((t: string) => `"${t}"`).join(', ')}]
                      </span>
                    </div>

                    <div className="space-y-2.5">
                      {stepTraceResult.history.map((h: any, idx: number) => {
                        const isInitial = h.step === 0;
                        const isFinal = idx === stepTraceResult.history.length - 1;
                        return (
                          <div
                            key={idx}
                            className={`p-3.5 rounded-xl border flex flex-col sm:flex-row sm:items-center justify-between gap-3 ${
                              isFinal
                                ? 'bg-emerald-950/20 border-emerald-500/40 text-emerald-200'
                                : isInitial
                                ? 'bg-slate-900/60 border-slate-800 text-slate-400'
                                : 'bg-slate-900/80 border-slate-800 text-slate-300'
                            }`}
                          >
                            <div className="flex items-center space-x-3">
                              <span className={`text-[11px] font-mono px-2 py-0.5 rounded font-bold ${
                                isFinal ? 'bg-emerald-500/20 text-emerald-400' : 'bg-slate-800 text-cyan-400'
                              }`}>
                                Adım {h.step}
                              </span>
                              <span className="text-xs font-mono font-medium">{h.rule}</span>
                            </div>

                            <div className="flex flex-wrap gap-1.5 font-mono text-xs">
                              {h.tokens.map((tok: string, tIdx: number) => (
                                <span
                                  key={tIdx}
                                  className={`px-2.5 py-1 rounded-md border ${
                                    isFinal
                                      ? 'bg-emerald-500/20 border-emerald-500/40 text-emerald-300 font-bold'
                                      : 'bg-black/50 border-slate-700/80 text-cyan-300'
                                  }`}
                                >
                                  {tok}
                                </span>
                              ))}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* 5. SUB-TAB: COMPARE (3-PARADİGMA KIYASLAMA) */}
            {tokSubTab === 'compare' && (
              <div className="space-y-6">
                <div className="glass-panel rounded-2xl p-6 border border-slate-800 space-y-4">
                  <div>
                    <h3 className="text-lg font-bold text-white flex items-center space-x-2">
                      <Gauge className="w-5 h-5 text-cyan-400" />
                      <span>3 Temel Tokenizer Paradigması Karşılaştırması</span>
                    </h3>
                    <p className="text-xs text-slate-400">
                      Karakter vs Kelime vs Alt Kelime (BPE) yöntemlerinin aynı metin üzerindeki bellek, OOV ve dikkat matrisi hesaplamaları
                    </p>
                  </div>

                  <div className="space-y-3">
                    <textarea
                      rows={2}
                      value={compareText}
                      onChange={(e) => setCompareText(e.target.value)}
                      className="w-full bg-slate-900 border border-slate-700 rounded-xl px-4 py-2.5 text-sm text-white font-mono focus:outline-none focus:border-cyan-500"
                      placeholder="Karşılaştırılacak metni yazın..."
                    />
                    <div className="flex justify-end">
                      <button
                        onClick={handleCompareTokenizers}
                        disabled={compareLoading}
                        className="px-6 py-2 rounded-xl bg-cyan-600 hover:bg-cyan-500 disabled:opacity-50 text-white font-medium text-sm transition-all flex items-center space-x-2 shadow-lg shadow-cyan-600/30"
                      >
                        <RefreshCw className={`w-4 h-4 ${compareLoading ? 'animate-spin' : ''}`} />
                        <span>Paradigmaları Canlı Kıyasla</span>
                      </button>
                    </div>
                  </div>
                </div>

                {compareResult && (
                  <div className="space-y-6">
                    {/* 3 Columns */}
                    <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                      {compareResult.paradigms.map((p: any, idx: number) => {
                        const isBPE = idx === 2;
                        const isChar = idx === 0;
                        return (
                          <div
                            key={idx}
                            className={`glass-panel rounded-2xl p-6 border space-y-4 relative ${
                              isBPE 
                                ? 'border-cyan-500/40 bg-cyan-950/10 shadow-xl shadow-cyan-500/5' 
                                : 'border-slate-800 bg-surface'
                            }`}
                          >
                            {isBPE && (
                              <div className="absolute -top-3 right-4 px-2.5 py-0.5 rounded-full bg-cyan-500 text-slate-950 text-[10px] font-extrabold uppercase tracking-wider">
                                Sektör Standardı
                              </div>
                            )}

                            <div>
                              <h4 className="font-bold text-white text-base">{p.name}</h4>
                              <p className="text-xs text-slate-400 mt-0.5">Sözlük İhtiyacı: {p.vocab_size_needed}</p>
                            </div>

                            <div className="grid grid-cols-2 gap-3 font-mono">
                              <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
                                <span className="text-[10px] text-slate-400 block">Token Sayısı</span>
                                <span className="text-base font-bold text-white">{p.token_count}</span>
                              </div>
                              <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
                                <span className="text-[10px] text-slate-400 block">Sıkıştırma</span>
                                <span className="text-base font-bold text-emerald-400">{p.compression_ratio}x</span>
                              </div>
                              <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
                                <span className="text-[10px] text-slate-400 block">Token/Kelime</span>
                                <span className="text-base font-bold text-indigo-400">{p.tokens_per_word}</span>
                              </div>
                              <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
                                <span className="text-[10px] text-slate-400 block">Dikkat Hücreleri</span>
                                <span className={`text-base font-bold ${isChar ? 'text-rose-400' : 'text-cyan-300'}`}>
                                  {p.attention_matrix_cells}
                                </span>
                              </div>
                            </div>

                            <div className="space-y-1.5 text-xs">
                              <div className="flex justify-between">
                                <span className="text-slate-400">OOV (&lt;unk&gt;) Riski:</span>
                                <span className={`font-mono font-bold ${p.oov_percent > 0 ? 'text-rose-400' : 'text-emerald-400'}`}>
                                  {p.oov_risk}
                                </span>
                              </div>
                              <div className="flex justify-between">
                                <span className="text-slate-400">Hesaplama Yükü:</span>
                                <span className="font-mono text-slate-300">{p.relative_compute_load}</span>
                              </div>
                            </div>

                            <div className="space-y-2 text-xs pt-2 border-t border-slate-800">
                              <div className="text-emerald-400 leading-relaxed">
                                <span className="font-bold">✓ Avantaj:</span> {p.pros}
                              </div>
                              <div className="text-rose-400 leading-relaxed">
                                <span className="font-bold">✗ Dezavantaj:</span> {p.cons}
                              </div>
                            </div>

                            <div>
                              <span className="text-[11px] text-slate-500 block mb-1.5 font-mono">Örnek Tokenlar:</span>
                              <div className="flex flex-wrap gap-1 font-mono text-[11px]">
                                {p.sample_tokens.map((tok: string, tIdx: number) => (
                                  <span key={tIdx} className="px-1.5 py-0.5 rounded bg-black/40 border border-slate-800 text-slate-300">
                                    {tok}
                                  </span>
                                ))}
                              </div>
                            </div>
                          </div>
                        );
                      })}
                    </div>

                    {/* Attention Cost Comparison Hardware Box */}
                    <div className="p-6 rounded-2xl glass-panel border border-slate-800 space-y-3">
                      <div className="flex items-center space-x-2 text-amber-400 text-sm font-bold">
                        <Flame className="w-5 h-5" />
                        <span>Transformer Donanım Etkisi: O(N²) Attention Matris Patlaması</span>
                      </div>
                      <p className="text-xs text-slate-300 leading-relaxed">
                        Transformer modellerinde dikkat matrisinin bellek ve FLOPs maliyeti <strong className="font-mono text-amber-300">Complexity = N²</strong> olarak artar. Karakter tokenizasyonunda {compareResult.paradigms[0].attention_matrix_cells} hücrelik matris üretilirken, BPE ile bu sayı {compareResult.paradigms[2].attention_matrix_cells} hücreye iner ({compareResult.attention_comparison.bpe_vs_char_speedup}). Bu sayede GPU/Metal bellek bant genişliği korunur.
                      </p>
                      <div className="p-3 rounded-xl bg-black/50 border border-slate-800 font-mono text-xs text-cyan-300">
                        {compareResult.verdict}
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
  );
}
