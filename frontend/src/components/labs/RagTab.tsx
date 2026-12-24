'use client';

import React from 'react';
import {
  AlertTriangle,
  Bot,
  CheckCircle2,
  Compass,
  Database,
  FileCode,
  FileText,
  Info,
  Layers,
  RefreshCw,
  Scissors,
  Sliders,
  Table
} from 'lucide-react';

export function RagTab({ ctx }: { ctx: any }) {
  const {
    chunkInputText,
    chunkLoading,
    chunkOverlap,
    chunkResults,
    chunkSize,
    chunkStrategy,
    decCompute,
    decDataFreq,
    decDataType,
    decGoal,
    decisionResult,
    handleIndexCurrentChunks,
    hybridWeight,
    loadRAGStats,
    ragGenLoading,
    ragQuery,
    ragResponse,
    ragStats,
    ragSubTab,
    runDocumentChunking,
    runRAGDecision,
    runRAGGeneration,
    runVectorSearch,
    searchLoading,
    searchQuery,
    searchResults,
    searchTopK,
    selectedChunkIdx,
    setChunkInputText,
    setChunkOverlap,
    setChunkSize,
    setChunkStrategy,
    setDecCompute,
    setDecDataFreq,
    setDecDataType,
    setDecGoal,
    setRagQuery,
    setRagSubTab,
    setSearchQuery,
    setSearchTopK,
    setSelectedChunkIdx,
  } = ctx;

  return (
          <div className="space-y-6">
            {/* Header Pedagogical Banner */}
            <div className="p-6 rounded-2xl bg-gradient-to-r from-cyan-950/40 via-slate-900 to-indigo-950/40 border border-cyan-500/30 glass-panel shadow-2xl relative overflow-hidden">
              <div className="absolute top-0 right-0 w-96 h-96 bg-cyan-500/5 rounded-full blur-3xl pointer-events-none" />
              <div className="relative z-10 flex flex-col md:flex-row md:items-center justify-between gap-4">
                <div className="space-y-2">
                  <div className="flex items-center space-x-3">
                    <div className="p-2.5 rounded-xl bg-cyan-500/20 text-cyan-400 border border-cyan-500/30 shadow-lg shadow-cyan-500/10">
                      <Database className="w-7 h-7" />
                    </div>
                    <div>
                      <div className="flex items-center space-x-2">
                        <h2 className="text-2xl font-bold text-white tracking-tight">Faz 10: RAG & Chunking Studio</h2>
                        <span className="text-xs px-2.5 py-0.5 rounded-full bg-cyan-500/20 text-cyan-300 font-mono border border-cyan-500/30 font-semibold">
                          Bölüm 34, 35 & 74 • Production Ready
                        </span>
                      </div>
                      <p className="text-sm text-slate-400">
                        Doğrulanabilir Doküman Zenginleştirme • 5 Parçalama Stratejisi, Dense Vektör İndeksleme, Hibrit Arama & Halüsinasyonsuz Üretim
                      </p>
                    </div>
                  </div>
                </div>

                <div className="flex items-center space-x-3">
                  <div className="px-4 py-2 rounded-xl bg-slate-900/80 border border-slate-800 text-right">
                    <div className="text-[10px] text-slate-500 font-mono uppercase tracking-wider">Vektör İndeksi</div>
                    <div className="text-sm font-bold text-cyan-400 font-mono">
                      {ragStats?.total_chunks || 0} Chunk • {ragStats?.total_documents || 0} Doküman
                    </div>
                  </div>
                  <div className="px-4 py-2 rounded-xl bg-slate-900/80 border border-slate-800 text-right">
                    <div className="text-[10px] text-slate-500 font-mono uppercase tracking-wider">Arama Türü</div>
                    <div className="text-sm font-bold text-indigo-400 font-mono">Dense + Lexical Hibrit</div>
                  </div>
                </div>
              </div>

              {/* Pedagogy Architecture Cards */}
              <div className="mt-6 grid grid-cols-1 md:grid-cols-5 gap-3 pt-4 border-t border-slate-800/80">
                <div className="p-3 rounded-xl bg-slate-900/60 border border-slate-800">
                  <div className="text-[10px] font-bold text-cyan-400 uppercase tracking-wider mb-1">1. Ne Yapıyoruz?</div>
                  <p className="text-xs text-slate-300 leading-relaxed">
                    Ham metinleri anlamsal parçalara (chunks) bölüp vektör uzayına indeksliyor, sorguya en yakın bağlamı buluyoruz.
                  </p>
                </div>
                <div className="p-3 rounded-xl bg-slate-900/60 border border-slate-800">
                  <div className="text-[10px] font-bold text-emerald-400 uppercase tracking-wider mb-1">2. Neden Yapıyoruz?</div>
                  <p className="text-xs text-slate-300 leading-relaxed">
                    Modeller güncel veya şirket içi özel verileri bilmez. RAG, her cevabı doğrulanabilir kaynak alıntılarıyla (citation) destekler.
                  </p>
                </div>
                <div className="p-3 rounded-xl bg-slate-900/60 border border-slate-800">
                  <div className="text-[10px] font-bold text-purple-400 uppercase tracking-wider mb-1">3. Matematiksel Teori</div>
                  <p className="text-xs text-slate-300 leading-relaxed font-mono">
                    Cosine Sim: (u·v)/(||u||·||v||), Hibrit: a·Dense + (1-a)·Lexical.
                  </p>
                </div>
                <div className="p-3 rounded-xl bg-slate-900/60 border border-slate-800">
                  <div className="text-[10px] font-bold text-amber-400 uppercase tracking-wider mb-1">4. Kod Mimarisi</div>
                  <p className="text-xs text-slate-300 leading-relaxed">
                    <code className="text-amber-300">src/rag/chunking.py</code>, <code className="text-amber-300">vector_store.py</code>, <code className="text-amber-300">pipeline.py</code>.
                  </p>
                </div>
                <div className="p-3 rounded-xl bg-slate-900/60 border border-slate-800">
                  <div className="text-[10px] font-bold text-rose-400 uppercase tracking-wider mb-1">5. Bölüm 74 Karar</div>
                  <p className="text-xs text-slate-300 leading-relaxed">
                    Sık değişen veri için RAG, sabit üslup/format için LoRA/SFT, tablolar için SQL/DuckDB analitiği.
                  </p>
                </div>
              </div>
            </div>

            {/* Sub-tab Navigation */}
            <div className="flex flex-wrap items-center gap-2 p-1.5 rounded-xl bg-slate-900/80 border border-slate-800">
              <button
                id="tab-btn-rag-chunking"
                onClick={() => setRagSubTab('chunking_studio')}
                className={`flex items-center space-x-2 px-4 py-2 rounded-lg text-sm font-semibold transition-all ${
                  ragSubTab === 'chunking_studio'
                    ? 'bg-cyan-600 text-white shadow-lg shadow-cyan-600/30'
                    : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
                }`}
              >
                <Scissors className="w-4 h-4" />
                <span>1. Chunking Studio (Bölüm 35)</span>
                <span className="text-[10px] px-1.5 py-0.5 rounded bg-cyan-500/20 text-cyan-300 font-mono">5 Strateji</span>
              </button>
              <button
                id="tab-btn-rag-vector"
                onClick={() => {
                  setRagSubTab('vector_store');
                  loadRAGStats();
                }}
                className={`flex items-center space-x-2 px-4 py-2 rounded-lg text-sm font-semibold transition-all ${
                  ragSubTab === 'vector_store'
                    ? 'bg-cyan-600 text-white shadow-lg shadow-cyan-600/30'
                    : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
                }`}
              >
                <Layers className="w-4 h-4" />
                <span>2. Vector Store & k-NN Arama (Bölüm 34)</span>
                <span className="text-[10px] px-1.5 py-0.5 rounded bg-indigo-500/20 text-indigo-300 font-mono">Hibrit k-NN</span>
              </button>
              <button
                id="tab-btn-rag-compare"
                onClick={() => {
                  setRagSubTab('rag_generation');
                  if (!ragResponse) runRAGGeneration();
                }}
                className={`flex items-center space-x-2 px-4 py-2 rounded-lg text-sm font-semibold transition-all ${
                  ragSubTab === 'rag_generation'
                    ? 'bg-cyan-600 text-white shadow-lg shadow-cyan-600/30'
                    : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
                }`}
              >
                <Bot className="w-4 h-4" />
                <span>3. RAG vs Non-RAG Karşılaştırma Laboratuvarı</span>
                <span className="text-[10px] px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300 font-mono">Alıntılar & Risk</span>
              </button>
              <button
                id="tab-btn-rag-decision"
                onClick={() => {
                  setRagSubTab('decision_advisor');
                  if (!decisionResult) runRAGDecision();
                }}
                className={`flex items-center space-x-2 px-4 py-2 rounded-lg text-sm font-semibold transition-all ${
                  ragSubTab === 'decision_advisor'
                    ? 'bg-cyan-600 text-white shadow-lg shadow-cyan-600/30'
                    : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
                }`}
              >
                <Compass className="w-4 h-4" />
                <span>4. Bölüm 74: RAG vs Fine-Tuning Karar Sistemi</span>
                <span className="text-[10px] px-1.5 py-0.5 rounded bg-purple-500/20 text-purple-300 font-mono">Bölüm 74</span>
              </button>
            </div>

            {/* ========================================================
                SUBTAB 1: CHUNKING STUDIO (BÖLÜM 35)
                ======================================================== */}
            {ragSubTab === 'chunking_studio' && (
              <div className="space-y-6">
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                  {/* Left Column: Inputs & Controls */}
                  <div className="lg:col-span-6 space-y-4">
                    <div className="p-6 rounded-2xl bg-slate-900/60 border border-slate-800 glass-panel space-y-4">
                      <div className="flex items-center justify-between">
                        <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center space-x-2">
                          <FileText className="w-4 h-4 text-cyan-400" />
                          <span>Metin Parçalama (Chunking) Girdisi</span>
                        </h3>
                        <div className="flex items-center space-x-1.5">
                          <button
                            onClick={() => {
                              const t = '# Attention ve Transformer\nAttention tüm kelimeler arası ilişkiyi hesaplar.\n\n## FlashAttention\nSRAM üzerinde tiling ile N x N matrisi HBM belleğe yazılmaz.\n\n## AdamW\nAğırlık azalımı gradyandan ayrıştırılmıştır.';
                              setChunkInputText(t);
                              runDocumentChunking(t, 'markdown', chunkSize, chunkOverlap);
                            }}
                            className="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 text-[10px] font-mono"
                          >
                            Markdown
                          </button>
                          <button
                            onClick={() => {
                              const t = 'Yapay zeka modelleri günümüzde doğal dil işleme, görüntü tanıma ve pekiştirmeli öğrenme alanlarında çığır açmaktadır. Transformer mimarisi bu dönüşümün kalbinde yer alır. Dikkat mekanizması kelimeler arasındaki uzak mesafeli bağları kolaylıkla kurar.';
                              setChunkInputText(t);
                              runDocumentChunking(t, 'sentence', 120, 20);
                            }}
                            className="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 text-[10px] font-mono"
                          >
                            Cümleler
                          </button>
                        </div>
                      </div>

                      <textarea
                        id="input-chunk-text"
                        rows={6}
                        value={chunkInputText}
                        onChange={(e) => setChunkInputText(e.target.value)}
                        className="w-full p-3 rounded-xl bg-slate-950 border border-slate-700 text-white font-mono text-xs focus:outline-none focus:border-cyan-500 leading-relaxed"
                        placeholder="Parçalanacak metni giriniz..."
                      />

                      {/* Strategy Selection */}
                      <div className="space-y-1.5">
                        <label className="text-[11px] font-mono text-slate-400 uppercase">PARÇALAMA STRATEJİSİ</label>
                        <div className="grid grid-cols-5 gap-1.5">
                          {(['fixed', 'sentence', 'paragraph', 'markdown', 'semantic'] as const).map((strat) => (
                            <button
                              key={strat}
                              onClick={() => {
                                setChunkStrategy(strat);
                                runDocumentChunking(chunkInputText, strat, chunkSize, chunkOverlap);
                              }}
                              className={`py-2 px-1 rounded-xl text-xs font-mono font-semibold transition-all border text-center ${
                                chunkStrategy === strat
                                  ? 'bg-cyan-600/30 border-cyan-500 text-cyan-300 shadow-md shadow-cyan-600/20'
                                  : 'bg-slate-950 border-slate-800 text-slate-400 hover:text-slate-200 hover:border-slate-700'
                              }`}
                            >
                              {strat}
                            </button>
                          ))}
                        </div>
                      </div>

                      {/* Sliders: Chunk Size & Overlap */}
                      <div className="grid grid-cols-2 gap-4 pt-2">
                        <div className="space-y-1.5">
                          <div className="flex justify-between text-xs font-mono">
                            <span className="text-slate-400">CHUNK BOYUTU:</span>
                            <span className="text-cyan-400 font-bold">{chunkSize} karakter</span>
                          </div>
                          <input
                            type="range"
                            min="64"
                            max="800"
                            step="32"
                            value={chunkSize}
                            onChange={(e) => {
                              const sz = parseInt(e.target.value);
                              setChunkSize(sz);
                              runDocumentChunking(chunkInputText, chunkStrategy, sz, chunkOverlap);
                            }}
                            className="w-full accent-cyan-500 bg-slate-800 rounded-lg cursor-pointer"
                          />
                        </div>

                        <div className="space-y-1.5">
                          <div className="flex justify-between text-xs font-mono">
                            <span className="text-slate-400">ÖRTÜŞME (OVERLAP):</span>
                            <span className="text-indigo-400 font-bold">{chunkOverlap} karakter</span>
                          </div>
                          <input
                            type="range"
                            min="0"
                            max="150"
                            step="10"
                            value={chunkOverlap}
                            onChange={(e) => {
                              const ov = parseInt(e.target.value);
                              setChunkOverlap(ov);
                              runDocumentChunking(chunkInputText, chunkStrategy, chunkSize, ov);
                            }}
                            className="w-full accent-indigo-500 bg-slate-800 rounded-lg cursor-pointer"
                          />
                        </div>
                      </div>

                      {/* Action Buttons */}
                      <div className="flex items-center gap-3 pt-2">
                        <button
                          id="btn-run-chunking"
                          onClick={() => runDocumentChunking()}
                          disabled={chunkLoading}
                          className="flex-1 py-2.5 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white font-bold text-xs shadow-lg shadow-cyan-600/30 flex items-center justify-center space-x-2 transition-all disabled:opacity-50"
                        >
                          <Scissors className={`w-3.5 h-3.5 ${chunkLoading ? 'animate-spin' : ''}`} />
                          <span>{chunkLoading ? 'Dilimleniyor...' : 'Belgeyi Dilimle (Chunk)'}</span>
                        </button>

                        <button
                          id="btn-index-chunks"
                          onClick={handleIndexCurrentChunks}
                          className="py-2.5 px-4 rounded-xl bg-indigo-600/30 hover:bg-indigo-600/50 text-indigo-300 border border-indigo-500/40 font-bold text-xs flex items-center space-x-2 transition-all"
                        >
                          <Database className="w-3.5 h-3.5" />
                          <span>İndekse Ekle</span>
                        </button>
                      </div>
                    </div>
                  </div>

                  {/* Right Column: Chunk Visualizer */}
                  <div className="lg:col-span-6 space-y-4">
                    {chunkResults ? (
                      <div className="p-6 rounded-2xl bg-slate-900/60 border border-slate-800 glass-panel space-y-4">
                        {/* Summary Metrics */}
                        <div className="grid grid-cols-3 gap-3">
                          <div className="p-3 rounded-xl bg-slate-950 border border-slate-800 text-center">
                            <div className="text-[10px] text-slate-500 font-mono">TOPLAM CHUNK</div>
                            <div className="text-xl font-black text-cyan-400 font-mono">{chunkResults.total_chunks} adet</div>
                          </div>
                          <div className="p-3 rounded-xl bg-slate-950 border border-slate-800 text-center">
                            <div className="text-[10px] text-slate-500 font-mono">TOPLAM TOKEN</div>
                            <div className="text-xl font-black text-indigo-400 font-mono">~{chunkResults.total_tokens}</div>
                          </div>
                          <div className="p-3 rounded-xl bg-slate-950 border border-slate-800 text-center">
                            <div className="text-[10px] text-slate-500 font-mono">ORTALAMA BOYUT</div>
                            <div className="text-xl font-black text-emerald-400 font-mono">{chunkResults.avg_chunk_tokens} tok</div>
                          </div>
                        </div>

                        <div className="text-xs text-slate-400 font-medium px-1 flex items-center space-x-1.5">
                          <Info className="w-3.5 h-3.5 text-cyan-400" />
                          <span>{chunkResults.pedagogy}</span>
                        </div>

                        {/* Chunk Cards Carousel / List */}
                        <div className="space-y-2.5 max-h-[460px] overflow-y-auto pr-1">
                          {chunkResults.chunks.map((c: any, idx: number) => {
                            const isSelected = selectedChunkIdx === idx;
                            return (
                              <div
                                key={c.id || idx}
                                onClick={() => setSelectedChunkIdx(idx)}
                                className={`p-4 rounded-xl border transition-all cursor-pointer ${
                                  isSelected
                                    ? 'bg-cyan-950/40 border-cyan-500/60 shadow-md shadow-cyan-950/50'
                                    : 'bg-slate-950/70 border-slate-800 hover:bg-slate-900/70 hover:border-slate-700'
                                }`}
                              >
                                <div className="flex items-center justify-between mb-2">
                                  <div className="flex items-center space-x-2">
                                    <span className="text-xs font-mono font-bold text-cyan-300">Chunk #{idx + 1}</span>
                                    {c.metadata?.heading && (
                                      <span className="text-[10px] px-2 py-0.5 rounded bg-purple-500/20 text-purple-300 border border-purple-500/30 font-mono">
                                        {c.metadata.heading}
                                      </span>
                                    )}
                                  </div>
                                  <div className="flex items-center space-x-2 text-[10px] font-mono text-slate-400">
                                    <span>{c.text.length} karakter</span>
                                    <span>•</span>
                                    <span className="text-emerald-400 font-semibold">~{c.token_count} token</span>
                                  </div>
                                </div>
                                <p className="text-xs text-slate-200 leading-relaxed font-mono whitespace-pre-wrap">
                                  {c.text}
                                </p>
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    ) : (
                      <div className="p-8 text-center text-slate-500 bg-slate-900/40 rounded-xl border border-slate-800">
                        Metin parçalama sonuçlarını görmek için sol taraftaki butona tıklayınız.
                      </div>
                    )}
                  </div>
                </div>
              </div>
            )}

            {/* ========================================================
                SUBTAB 2: VECTOR STORE & k-NN RETRIEVAL (BÖLÜM 34)
                ======================================================== */}
            {ragSubTab === 'vector_store' && (
              <div className="space-y-6">
                {/* Vector DB Stats Header */}
                <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                  <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800 glass-panel text-center">
                    <div className="text-[10px] text-slate-400 font-mono uppercase">İndekslenmiş Chunk</div>
                    <div className="text-2xl font-black text-cyan-400 font-mono mt-1">{ragStats?.total_chunks || 0}</div>
                    <div className="text-[10px] text-slate-500">Parçalı Vektör Sayısı</div>
                  </div>
                  <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800 glass-panel text-center">
                    <div className="text-[10px] text-slate-400 font-mono uppercase">Kaynak Dokümanlar</div>
                    <div className="text-2xl font-black text-indigo-400 font-mono mt-1">{ragStats?.total_documents || 0}</div>
                    <div className="text-[10px] text-slate-500">Farklı Dosya</div>
                  </div>
                  <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800 glass-panel text-center">
                    <div className="text-[10px] text-slate-400 font-mono uppercase">Vektör Boyutu (d)</div>
                    <div className="text-2xl font-black text-emerald-400 font-mono mt-1">{ragStats?.embedding_dim || 128}</div>
                    <div className="text-[10px] text-slate-500">Dense Embedding Uzayı</div>
                  </div>
                  <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800 glass-panel text-center">
                    <div className="text-[10px] text-slate-400 font-mono uppercase">Bellek Tüketimi</div>
                    <div className="text-2xl font-black text-purple-300 font-mono mt-1">{ragStats?.vector_memory_kb || 0} KB</div>
                    <div className="text-[10px] text-slate-500">In-Memory FAISS-style</div>
                  </div>
                </div>

                {/* Search Bar Panel */}
                <div className="p-6 rounded-2xl bg-slate-900/60 border border-slate-800 glass-panel space-y-4">
                  <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
                    <div className="space-y-1">
                      <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center space-x-2">
                        <Layers className="w-4 h-4 text-cyan-400" />
                        <span>Hibrit (Dense Cosine + Lexical Keyword) k-NN Arama</span>
                      </h3>
                      <p className="text-xs text-slate-400">
                        Sorgu vektörünü tüm chunk vektörleriyle matris çarpımına tabi tutarak en yakın k komşuyu getirir.
                      </p>
                    </div>

                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-[11px] font-mono text-slate-500">Hızlı Sorgular:</span>
                      <button
                        onClick={() => {
                          const q = 'FlashAttention algoritması nasıl çalışır?';
                          setSearchQuery(q);
                          runVectorSearch(q, searchTopK, hybridWeight);
                        }}
                        className="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs font-mono"
                      >
                        FlashAttention
                      </button>
                      <button
                        onClick={() => {
                          const q = 'AdamW ağırlık azaltımı gradyandan nasıl ayrılır?';
                          setSearchQuery(q);
                          runVectorSearch(q, searchTopK, hybridWeight);
                        }}
                        className="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs font-mono"
                      >
                        AdamW
                      </button>
                      <button
                        onClick={() => {
                          const q = 'MiniGPT-20M modelinin hız ve VRAM değerleri nelerdir?';
                          setSearchQuery(q);
                          runVectorSearch(q, searchTopK, hybridWeight);
                        }}
                        className="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs font-mono"
                      >
                        MiniGPT-20M
                      </button>
                    </div>
                  </div>

                  {/* Input Search Controls */}
                  <div className="grid grid-cols-1 md:grid-cols-12 gap-3 pt-2">
                    <div className="md:col-span-7">
                      <input
                        id="input-rag-search"
                        type="text"
                        value={searchQuery}
                        onChange={(e) => setSearchQuery(e.target.value)}
                        className="w-full px-4 py-2.5 rounded-xl bg-slate-950 border border-slate-700 text-sm text-white focus:outline-none focus:border-cyan-500 font-medium"
                        placeholder="Vektör veritabanında semantik arama yapın..."
                      />
                    </div>

                    <div className="md:col-span-2">
                      <select
                        value={searchTopK}
                        onChange={(e) => setSearchTopK(parseInt(e.target.value))}
                        className="w-full px-3 py-2.5 rounded-xl bg-slate-950 border border-slate-700 text-xs text-white focus:outline-none focus:border-cyan-500 font-mono"
                      >
                        <option value={1}>Top 1 Chunk</option>
                        <option value={2}>Top 2 Chunk</option>
                        <option value={3}>Top 3 Chunk</option>
                        <option value={5}>Top 5 Chunk</option>
                      </select>
                    </div>

                    <div className="md:col-span-3">
                      <button
                        id="btn-search-vector"
                        onClick={() => runVectorSearch()}
                        disabled={searchLoading}
                        className="w-full py-2.5 rounded-xl bg-gradient-to-r from-cyan-600 to-indigo-600 hover:from-cyan-500 hover:to-indigo-500 text-white font-bold text-xs shadow-lg shadow-cyan-600/30 flex items-center justify-center space-x-2 transition-all disabled:opacity-50"
                      >
                        <RefreshCw className={`w-3.5 h-3.5 ${searchLoading ? 'animate-spin' : ''}`} />
                        <span>{searchLoading ? 'Aranıyor...' : 'k-NN Arama Yap'}</span>
                      </button>
                    </div>
                  </div>
                </div>

                {/* Ranked Results Grid */}
                {searchResults && searchResults.results && (
                  <div className="space-y-3">
                    <div className="flex items-center justify-between px-1 text-xs font-mono text-slate-400">
                      <span>BULUNAN İLGİLİ BAĞLAM PARÇALARI ({searchResults.results.length})</span>
                      <span className="text-cyan-400">Hibrit Ağırlık: %{Math.round(searchResults.hybrid_weight * 100)} Dense</span>
                    </div>

                    <div className="grid grid-cols-1 gap-3">
                      {searchResults.results.map((res: any, idx: number) => (
                        <div
                          key={res.chunk.id || idx}
                          className="p-5 rounded-2xl bg-slate-900/60 border border-slate-800 glass-panel space-y-2.5 relative overflow-hidden"
                        >
                          <div className="flex items-center justify-between">
                            <div className="flex items-center space-x-2">
                              <span className="w-6 h-6 rounded-lg bg-cyan-600/20 text-cyan-400 border border-cyan-500/30 flex items-center justify-center text-xs font-mono font-bold">
                                #{res.rank}
                              </span>
                              <span className="text-xs font-mono font-semibold text-white">
                                {res.chunk.source_doc}
                              </span>
                              <span className="text-[10px] px-2 py-0.5 rounded bg-slate-800 text-slate-400 font-mono">
                                Chunk #{res.chunk.chunk_index + 1}
                              </span>
                            </div>

                            <div className="flex items-center space-x-2">
                              <div className="px-3 py-1 rounded-xl bg-cyan-500/10 border border-cyan-500/30 text-cyan-300 font-mono text-xs font-bold">
                                Benzerlik Skoru: %{Math.round(res.score * 100)}
                              </div>
                            </div>
                          </div>

                          <p className="text-xs text-slate-200 leading-relaxed font-mono bg-slate-950/80 p-3.5 rounded-xl border border-slate-800/80">
                            {res.chunk.text}
                          </p>

                          <div className="flex items-center justify-between text-[11px] text-slate-500 font-mono pt-1">
                            <span>Karakter Aralığı: {res.chunk.start_char} - {res.chunk.end_char}</span>
                            <span>Strateji: {res.chunk.strategy}</span>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* ========================================================
                SUBTAB 3: RAG VS NON-RAG COMPARISON LAB (BÖLÜM 34)
                ======================================================== */}
            {ragSubTab === 'rag_generation' && (
              <div className="space-y-6">
                <div className="p-6 rounded-2xl bg-slate-900/60 border border-slate-800 glass-panel space-y-4">
                  <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
                    <div className="space-y-1">
                      <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center space-x-2">
                        <Bot className="w-4 h-4 text-emerald-400" />
                        <span>RAG Destekli Doğrulama ve Yan Yana Halüsinasyon Kıyaslaması</span>
                      </h3>
                      <p className="text-xs text-slate-400">
                        Aynı soruya hem dokümandan alıntı yapan RAG pipeline'ı ile hem de saf parametrik bellek yanıtı üretilir.
                      </p>
                    </div>

                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-[11px] font-mono text-slate-500">Hazır Sorular:</span>
                      <button
                        onClick={() => {
                          const q = "Mini-GPT modelinde 20M parametre için üretim hızı ve VRAM nedir?";
                          setRagQuery(q);
                          runRAGGeneration(q, 2);
                        }}
                        className="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs font-mono"
                      >
                        MiniGPT Hız & VRAM
                      </button>
                      <button
                        onClick={() => {
                          const q = "FlashAttention algoritması bellek trafiğini neden ve nasıl azaltır?";
                          setRagQuery(q);
                          runRAGGeneration(q, 2);
                        }}
                        className="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs font-mono"
                      >
                        FlashAttention Nedir?
                      </button>
                      <button
                        onClick={() => {
                          const q = "RMSNorm Layer Normalization'a göre hangi hesaplama avantajını sunar?";
                          setRagQuery(q);
                          runRAGGeneration(q, 2);
                        }}
                        className="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs font-mono"
                      >
                        RMSNorm Avantajı
                      </button>
                    </div>
                  </div>

                  <div className="flex flex-col sm:flex-row items-center gap-3 pt-2">
                    <input
                      id="input-rag-gen-query"
                      type="text"
                      value={ragQuery}
                      onChange={(e) => setRagQuery(e.target.value)}
                      className="flex-1 px-4 py-2.5 rounded-xl bg-slate-950 border border-slate-700 text-sm text-white focus:outline-none focus:border-cyan-500 font-medium"
                      placeholder="Model ve dokümanlar hakkında bir soru sorunuz..."
                    />

                    <button
                      id="btn-run-rag-generate"
                      onClick={() => runRAGGeneration()}
                      disabled={ragGenLoading}
                      className="px-6 py-2.5 rounded-xl bg-gradient-to-r from-emerald-600 to-cyan-600 hover:from-emerald-500 hover:to-cyan-500 text-white font-bold text-xs shadow-lg shadow-emerald-600/30 flex items-center justify-center space-x-2 transition-all disabled:opacity-50"
                    >
                      <RefreshCw className={`w-3.5 h-3.5 ${ragGenLoading ? 'animate-spin' : ''}`} />
                      <span>{ragGenLoading ? 'Üretiliyor...' : 'RAG vs Non-RAG Karşılaştır'}</span>
                    </button>
                  </div>
                </div>

                {/* 2-Column Side-by-Side Comparison */}
                {ragResponse && (
                  <div className="space-y-6">
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                      {/* Left Column: RAG Grounded Answer */}
                      <div className="p-6 rounded-2xl bg-gradient-to-b from-emerald-950/30 to-slate-900/60 border border-emerald-500/40 glass-panel space-y-4">
                        <div className="flex items-center justify-between pb-3 border-b border-emerald-500/20">
                          <div className="flex items-center space-x-2">
                            <CheckCircle2 className="w-5 h-5 text-emerald-400" />
                            <h4 className="text-sm font-bold text-white uppercase tracking-wider">
                              RAG Destekli Doğrulanmış Yanıt
                            </h4>
                          </div>
                          <span className="text-[10px] px-2 py-0.5 rounded-full bg-emerald-500/20 text-emerald-300 font-mono font-bold border border-emerald-500/30">
                            Halüsinasyon Riski: {ragResponse.hallucination_analysis.rag_hallucination_risk}
                          </span>
                        </div>

                        <div className="p-4 rounded-xl bg-slate-950/80 border border-emerald-500/30 text-xs text-emerald-100 font-mono leading-relaxed">
                          {ragResponse.rag_answer}
                        </div>

                        <p className="text-[11px] text-slate-400 leading-relaxed">
                          <strong>Gerekçe:</strong> {ragResponse.hallucination_analysis.rag_reason}
                        </p>

                        {/* Citations List */}
                        {ragResponse.citations && ragResponse.citations.length > 0 && (
                          <div className="space-y-2 pt-2 border-t border-slate-800">
                            <div className="text-[11px] font-mono text-emerald-400 uppercase font-semibold">
                              Alıntılanan Kaynak Parçaları (Citations)
                            </div>
                            <div className="space-y-2">
                              {ragResponse.citations.map((cite: any, i: number) => (
                                <div key={i} className="p-2.5 rounded-lg bg-slate-950 border border-slate-800 text-[11px] font-mono space-y-1">
                                  <div className="flex justify-between text-cyan-300 font-bold">
                                    <span>{cite.citation_id} • {cite.source_doc}</span>
                                    <span>Uyum: %{cite.score_pct}</span>
                                  </div>
                                  <p className="text-slate-400 text-[10px] italic">
                                    "{cite.snippet}"
                                  </p>
                                </div>
                              ))}
                            </div>
                          </div>
                        )}
                      </div>

                      {/* Right Column: Non-RAG Hallucination Risk Answer */}
                      <div className="p-6 rounded-2xl bg-gradient-to-b from-rose-950/30 to-slate-900/60 border border-rose-500/40 glass-panel space-y-4">
                        <div className="flex items-center justify-between pb-3 border-b border-rose-500/20">
                          <div className="flex items-center space-x-2">
                            <AlertTriangle className="w-5 h-5 text-rose-400" />
                            <h4 className="text-sm font-bold text-white uppercase tracking-wider">
                              Non-RAG Doğrudan Model Yanıtı
                            </h4>
                          </div>
                          <span className="text-[10px] px-2 py-0.5 rounded-full bg-rose-500/20 text-rose-300 font-mono font-bold border border-rose-500/30">
                            Halüsinasyon Riski: {ragResponse.hallucination_analysis.non_rag_hallucination_risk}
                          </span>
                        </div>

                        <div className="p-4 rounded-xl bg-slate-950/80 border border-rose-500/30 text-xs text-rose-200 font-mono leading-relaxed">
                          {ragResponse.non_rag_answer}
                        </div>

                        <p className="text-[11px] text-slate-400 leading-relaxed">
                          <strong>Gerekçe:</strong> {ragResponse.hallucination_analysis.non_rag_reason}
                        </p>

                        <div className="p-3 rounded-xl bg-rose-950/20 border border-rose-500/30 text-[11px] text-slate-300 space-y-1">
                          <div className="font-bold text-rose-400">Parametrik Belleğin Sınırı:</div>
                          <p className="text-slate-400 text-[10px]">
                            Model eğitim checkpoint'i sonrasında değişen veya özel belgelere erişemez; bu nedenle kesin rakam veya şirket içi spesifikasyon sorulduğunda genel tahminler üretir.
                          </p>
                        </div>
                      </div>
                    </div>

                    {/* Augmented Prompt Inspection View */}
                    <div className="p-5 rounded-2xl bg-slate-900/60 border border-slate-800 glass-panel space-y-3">
                      <div className="flex items-center justify-between">
                        <div className="flex items-center space-x-2 text-xs font-bold text-white uppercase tracking-wider">
                          <FileCode className="w-4 h-4 text-cyan-400" />
                          <span>Modele Gönderilen Tam Augmented RAG Prompt Şablonu</span>
                        </div>
                        <div className="flex items-center space-x-2">
                          <span className={`text-[10px] px-2 py-0.5 rounded font-mono font-bold ${
                            ragResponse.injection_safety.is_safe
                              ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                              : 'bg-rose-500/20 text-rose-300 border border-rose-500/30'
                          }`}>
                            Güvenlik: {ragResponse.injection_safety.note}
                          </span>
                        </div>
                      </div>

                      <pre className="p-4 rounded-xl bg-slate-950 border border-slate-800 text-[11px] text-slate-300 font-mono whitespace-pre-wrap leading-relaxed max-h-48 overflow-y-auto">
                        {ragResponse.augmented_prompt}
                      </pre>
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* ========================================================
                SUBTAB 4: SECTION 74 DECISION ADVISOR (BÖLÜM 74)
                ======================================================== */}
            {ragSubTab === 'decision_advisor' && (
              <div className="space-y-6">
                <div className="p-6 rounded-2xl bg-slate-900/60 border border-slate-800 glass-panel space-y-4">
                  <div className="flex items-center justify-between">
                    <div>
                      <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center space-x-2">
                        <Compass className="w-4 h-4 text-purple-400" />
                        <span>Bölüm 74: RAG vs Fine-Tuning vs Pretraining vs SQL Karar Sistemi</span>
                      </h3>
                      <p className="text-xs text-slate-400 mt-0.5">
                        Projenizin gereksinimlerine göre en doğru yapay zeka mimarisini belirleyen karar motoru.
                      </p>
                    </div>
                  </div>

                  {/* Scenario Inputs Grid */}
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 pt-2">
                    <div>
                      <label className="text-[11px] font-mono text-slate-400 block mb-1">VERİ DEĞİŞİM SIKLIĞI</label>
                      <select
                        value={decDataFreq}
                        onChange={(e) => {
                          setDecDataFreq(e.target.value);
                          runRAGDecision(e.target.value, decGoal, decDataType, decCompute);
                        }}
                        className="w-full px-3 py-2 rounded-xl bg-slate-950 border border-slate-700 text-xs text-white focus:outline-none focus:border-purple-500 font-medium"
                      >
                        <option value="daily">Canlı / Günlük Değişen (Daily)</option>
                        <option value="static">Nadir Değişen / Statik (Static)</option>
                        <option value="streaming">Sürekli Akış (Streaming)</option>
                        <option value="monthly">Aylık Raporlama (Monthly)</option>
                      </select>
                    </div>

                    <div>
                      <label className="text-[11px] font-mono text-slate-400 block mb-1">TEMEL HEDEF / AMAC</label>
                      <select
                        value={decGoal}
                        onChange={(e) => {
                          setDecGoal(e.target.value);
                          runRAGDecision(decDataFreq, e.target.value, decDataType, decCompute);
                        }}
                        className="w-full px-3 py-2 rounded-xl bg-slate-950 border border-slate-700 text-xs text-white focus:outline-none focus:border-purple-500 font-medium"
                      >
                        <option value="factual_qa">Doğrulanabilir Soru-Cevap (Fact QA)</option>
                        <option value="style_tone">Özel Üslup / Katı JSON Formatı</option>
                        <option value="tabular_math">Tablo Hesaplama & Sayısal Mantık</option>
                        <option value="new_language">Sıfırdan Yeni Dil / Alfabe</option>
                      </select>
                    </div>

                    <div>
                      <label className="text-[11px] font-mono text-slate-400 block mb-1">VERİ TÜRÜ</label>
                      <select
                        value={decDataType}
                        onChange={(e) => {
                          setDecDataType(e.target.value);
                          runRAGDecision(decDataFreq, decGoal, e.target.value, decCompute);
                        }}
                        className="w-full px-3 py-2 rounded-xl bg-slate-950 border border-slate-700 text-xs text-white focus:outline-none focus:border-purple-500 font-medium"
                      >
                        <option value="unstructured_text">Serbest Metin / PDF / Notlar</option>
                        <option value="structured_table">İlişkisel Tablo (CSV / XLSX / DB)</option>
                        <option value="code_repo">Kaynak Kod Reposu</option>
                      </select>
                    </div>

                    <div>
                      <label className="text-[11px] font-mono text-slate-400 block mb-1">HESAPLAMA (COMPUTE) BÜTÇESİ</label>
                      <select
                        value={decCompute}
                        onChange={(e) => {
                          setDecCompute(e.target.value);
                          runRAGDecision(decDataFreq, decGoal, decDataType, e.target.value);
                        }}
                        className="w-full px-3 py-2 rounded-xl bg-slate-950 border border-slate-700 text-xs text-white focus:outline-none focus:border-purple-500 font-medium"
                      >
                        <option value="low">Düşük (Yerel Mac / CPU)</option>
                        <option value="medium">Orta (Tek Tüketici GPU)</option>
                        <option value="high">Yüksek (GPU Cluster)</option>
                      </select>
                    </div>
                  </div>
                </div>

                {/* Decision Results Panel */}
                {decisionResult && (
                  <div className="space-y-6">
                    {/* Recommendation Highlight Banner */}
                    <div className="p-6 rounded-2xl bg-gradient-to-r from-purple-950/40 via-slate-900 to-cyan-950/40 border border-purple-500/40 glass-panel">
                      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
                        <div className="space-y-1">
                          <span className="text-[10px] font-mono uppercase text-purple-300 font-bold">ÖNERİLEN SİSTEM MİMARİSİ</span>
                          <h4 className="text-2xl font-black text-white tracking-tight flex items-center space-x-2">
                            <span>{decisionResult.recommended_strategy}</span>
                          </h4>
                          <p className="text-xs text-slate-400">
                            Girilen problem parametrelerine göre en yüksek verim ve en düşük maliyeti sağlayan mimari tespit edildi.
                          </p>
                        </div>

                        <div className="px-5 py-3 rounded-xl bg-purple-600/20 border border-purple-500/40 text-right">
                          <div className="text-[10px] text-purple-300 font-mono uppercase">Karar Güven Skoru</div>
                          <div className="text-2xl font-black text-emerald-400 font-mono">%{decisionResult.confidence_pct}</div>
                        </div>
                      </div>

                      {/* Gerekçeler */}
                      <div className="mt-4 pt-4 border-t border-slate-800/80 space-y-2">
                        <div className="text-xs font-mono text-cyan-400 font-bold uppercase">Karar Gerekçeleri:</div>
                        <ul className="space-y-1.5 text-xs text-slate-300">
                          {decisionResult.reasons.map((r: string, i: number) => (
                            <li key={i} className="flex items-start space-x-2">
                              <span className="text-purple-400 font-bold mt-0.5">•</span>
                              <span>{r}</span>
                            </li>
                          ))}
                        </ul>
                      </div>
                    </div>

                    {/* Section 74 Comparison Matrix Table */}
                    <div className="p-6 rounded-2xl bg-slate-900/60 border border-slate-800 glass-panel space-y-4">
                      <h4 className="text-sm font-bold text-white uppercase tracking-wider flex items-center space-x-2">
                        <Table className="w-4 h-4 text-cyan-400" />
                        <span>Bölüm 74 Dört Temel Mimari Karşılaştırma Matrisi</span>
                      </h4>

                      <div className="overflow-x-auto">
                        <table className="w-full text-left border-collapse text-xs">
                          <thead>
                            <tr className="border-b border-slate-800 bg-slate-950/60 text-slate-400 font-mono">
                              <th className="py-3 px-4 font-semibold">Mimari</th>
                              <th className="py-3 px-4 font-semibold text-emerald-400">Güçlü Yanları</th>
                              <th className="py-3 px-4 font-semibold text-rose-400">Zayıf / Kısıtlı Yanları</th>
                              <th className="py-3 px-4 font-semibold">İdeal Kullanım Senaryosu</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-800/60">
                            {decisionResult.comparison_matrix.map((row: any, i: number) => (
                              <tr key={i} className="hover:bg-slate-800/30 transition-colors">
                                <td className="py-3 px-4 font-bold text-white font-mono whitespace-nowrap">
                                  {row.mimari}
                                </td>
                                <td className="py-3 px-4 text-slate-200">
                                  {row.guclu_yan}
                                </td>
                                <td className="py-3 px-4 text-slate-400">
                                  {row.zayif_yan}
                                </td>
                                <td className="py-3 px-4 text-cyan-300 font-medium">
                                  {row.ideal_kullanim}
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
          </div>
  );
}
