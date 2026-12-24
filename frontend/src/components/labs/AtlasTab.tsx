'use client';

import React from 'react';
import {
  AlertTriangle,
  BarChart3,
  Binary,
  CheckCircle2,
  Code2,
  Compass,
  Lightbulb,
  Play
} from 'lucide-react';

export function AtlasTab({ ctx }: { ctx: any }) {
  const {
    atlasCatalog,
    atlasCategoryFilter,
    atlasCompareList,
    atlasCompareResult,
    atlasSimLoading,
    atlasSimParams,
    atlasSimResult,
    atlasSubTab,
    loadAtlasDetail,
    runAtlasCompare,
    runAtlasSim,
    selectedAtlasArchId,
    selectedAtlasDetail,
    setAtlasCategoryFilter,
    setAtlasCompareList,
    setAtlasSimParams,
    setAtlasSubTab,
    setSelectedAtlasArchId,
  } = ctx;

  return (
          <div className="space-y-8 animate-in fade-in duration-500">
            {/* Header */}
            <div className="glass-panel p-6 sm:p-8 rounded-3xl border border-amber-500/20 bg-gradient-to-br from-slate-900/90 via-slate-900/60 to-amber-950/20 relative overflow-hidden">
              <div className="absolute top-0 right-0 w-96 h-96 bg-amber-500/10 rounded-full blur-3xl -z-10 pointer-events-none" />
              <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
                <div className="space-y-2">
                  <div className="flex items-center space-x-3">
                    <span className="p-2.5 rounded-2xl bg-amber-500/20 border border-amber-500/30 text-amber-400">
                      <Compass className="w-6 h-6" />
                    </span>
                    <div>
                      <div className="flex items-center space-x-2">
                        <span className="text-xs font-mono font-bold px-2 py-0.5 rounded bg-amber-500/20 text-amber-300 border border-amber-500/30">
                          Faz 14
                        </span>
                        <span className="text-xs text-slate-400 font-mono">Bölüm 100 • Architecture Atlas</span>
                      </div>
                      <h2 className="text-2xl font-bold tracking-tight text-white mt-1">
                        Architecture Atlas: Deep Learning & AI Paradigms
                      </h2>
                    </div>
                  </div>
                  <p className="text-sm text-slate-400 max-w-3xl">
                    Transformer dışındaki 10 temel yapay zeka mimarisini (MLP, CNN, RNN/LSTM, ViT, VAE, GAN, Diffusion, GNN, MoE, SSM/Mamba) matematiksel temelleri, gerçek PyTorch kodları, canlı simülasyonları ve Transformer ile yan yana karşılaştırma matrisiyle inceleyin.
                  </p>
                </div>

                <div className="flex flex-wrap md:flex-col items-end gap-2 text-xs font-mono">
                  <div className="px-3 py-1.5 rounded-lg bg-slate-900/80 border border-amber-500/30 text-amber-300">
                    <span className="text-slate-400">Seçili Mimari:</span> {selectedAtlasDetail?.acronym || 'SSM/Mamba'} ({selectedAtlasDetail?.name || 'Mamba'})
                  </div>
                  <div className="px-3 py-1.5 rounded-lg bg-slate-900/80 border border-cyan-500/30 text-cyan-300">
                    <span className="text-slate-400">Kategori:</span> {selectedAtlasDetail?.category || 'Advanced Modern'}
                  </div>
                  <div className="px-3 py-1.5 rounded-lg bg-slate-900/80 border border-purple-500/30 text-purple-300">
                    <span className="text-slate-400">Öncüler:</span> {selectedAtlasDetail?.pioneers || 'Albert Gu & Tri Dao'}
                  </div>
                </div>
              </div>

              {/* Subtab Navigation */}
              <div className="flex flex-wrap gap-2 mt-6 pt-6 border-t border-slate-800/80">
                <button
                  id="tab-atlas-cards"
                  onClick={() => setAtlasSubTab('overview_cards')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-xs font-semibold transition-all ${
                    atlasSubTab === 'overview_cards'
                      ? 'bg-amber-600 text-white shadow-lg shadow-amber-600/30'
                      : 'bg-slate-900/60 text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 border border-slate-800'
                  }`}
                >
                  <Compass className="w-4 h-4" />
                  <span>1. Mimari Kataloğu (10 Model)</span>
                </button>
                <button
                  id="tab-atlas-math"
                  onClick={() => setAtlasSubTab('math_and_code')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-xs font-semibold transition-all ${
                    atlasSubTab === 'math_and_code'
                      ? 'bg-amber-600 text-white shadow-lg shadow-amber-600/30'
                      : 'bg-slate-900/60 text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 border border-slate-800'
                  }`}
                >
                  <Code2 className="w-4 h-4" />
                  <span>2. Matematiksel Teori & PyTorch Kodu</span>
                </button>
                <button
                  id="tab-atlas-sim"
                  onClick={() => setAtlasSubTab('interactive_sim')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-xs font-semibold transition-all ${
                    atlasSubTab === 'interactive_sim'
                      ? 'bg-amber-600 text-white shadow-lg shadow-amber-600/30'
                      : 'bg-slate-900/60 text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 border border-slate-800'
                  }`}
                >
                  <Play className="w-4 h-4" />
                  <span>3. Canlı Parametrik Simülatör</span>
                </button>
                <button
                  id="tab-atlas-compare"
                  onClick={() => setAtlasSubTab('transformer_comparison')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-xs font-semibold transition-all ${
                    atlasSubTab === 'transformer_comparison'
                      ? 'bg-amber-600 text-white shadow-lg shadow-amber-600/30'
                      : 'bg-slate-900/60 text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 border border-slate-800'
                  }`}
                >
                  <BarChart3 className="w-4 h-4" />
                  <span>4. Transformer Karşılaştırma Matrisi & Radar</span>
                </button>
              </div>
            </div>

            {/* ================================================================= */}
            {/* SUBTAB 1: ARCHITECTURE CARDS CATALOG                               */}
            {/* ================================================================= */}
            {atlasSubTab === 'overview_cards' && (
              <div className="space-y-6">
                {/* Category Filter Pills */}
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-xs text-slate-400 font-mono mr-1">Kategori Filtresi:</span>
                  {['All', 'Foundational', 'Computer Vision', 'Sequential', 'Generative', 'Advanced Modern'].map((cat) => (
                    <button
                      key={cat}
                      onClick={() => setAtlasCategoryFilter(cat)}
                      className={`px-3 py-1.5 rounded-xl text-xs font-mono font-medium transition-all ${
                        atlasCategoryFilter === cat
                          ? 'bg-amber-500/20 text-amber-300 border border-amber-500/40 shadow-md shadow-amber-500/10'
                          : 'bg-slate-900/60 text-slate-400 hover:text-slate-200 hover:bg-slate-800 border border-slate-800'
                      }`}
                    >
                      {cat === 'All' ? 'Tüm Mimariler (10)' : cat}
                    </button>
                  ))}
                </div>

                {/* 10 Architecture Cards Grid */}
                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                  {atlasCatalog
                    .filter((arch: any) => atlasCategoryFilter === 'All' || arch.category === atlasCategoryFilter)
                    .map((arch: any) => {
                      const isSelected = selectedAtlasArchId === arch.id;
                      return (
                        <div
                          key={arch.id}
                          className={`glass-panel p-5 rounded-2xl border transition-all flex flex-col justify-between space-y-4 ${
                            isSelected
                              ? 'border-amber-500 shadow-xl shadow-amber-500/15 bg-amber-950/20'
                              : 'border-slate-800 bg-slate-900/40 hover:border-slate-700'
                          }`}
                        >
                          <div className="space-y-2.5">
                            <div className="flex items-center justify-between">
                              <span className="text-base font-bold text-white font-mono flex items-center space-x-2">
                                <span className="px-2 py-0.5 rounded bg-amber-500/20 text-amber-300 border border-amber-500/30 text-xs">
                                  {arch.acronym}
                                </span>
                                <span>{arch.invention_year}</span>
                              </span>
                              <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-slate-800 text-slate-400">
                                {arch.category}
                              </span>
                            </div>

                            <div>
                              <h4 className="text-sm font-semibold text-white">{arch.name}</h4>
                              <p className="text-[11px] text-slate-400 font-mono mt-0.5">
                                Öncüler: {arch.pioneers}
                              </p>
                            </div>

                            {/* Complexity & Inductive Bias */}
                            <div className="space-y-1.5 pt-1 text-[11px] font-mono">
                              <div className="p-2 rounded-lg bg-slate-950/80 border border-slate-800/80 flex items-center justify-between">
                                <span className="text-slate-400">Zaman Karmaşıklığı:</span>
                                <span className="text-cyan-300 font-bold">{arch.complexity_time}</span>
                              </div>
                              <div className="p-2 rounded-lg bg-slate-950/80 border border-slate-800/80 flex items-center justify-between">
                                <span className="text-slate-400">İndüktif Önyargı:</span>
                                <span className="text-emerald-300">{arch.inductive_bias.split(':')[0]}</span>
                              </div>
                            </div>

                            {/* Use cases tags */}
                            <div className="flex flex-wrap gap-1 pt-1">
                              {arch.use_cases.slice(0, 2).map((uc: string, uidx: number) => (
                                <span key={uidx} className="text-[10px] px-2 py-0.5 rounded bg-slate-800/60 text-slate-300 font-mono">
                                  {uc}
                                </span>
                              ))}
                            </div>
                          </div>

                          <div className="pt-2 flex items-center gap-2">
                            <button
                              id={`btn-select-arch-${arch.id}`}
                              onClick={() => {
                                setSelectedAtlasArchId(arch.id);
                                loadAtlasDetail(arch.id);
                                setAtlasSubTab('math_and_code');
                              }}
                              className="flex-1 py-2 rounded-xl bg-amber-600/90 hover:bg-amber-600 text-white font-medium text-xs flex items-center justify-center space-x-1.5 shadow-md shadow-amber-600/20 transition-all"
                            >
                              <Code2 className="w-3.5 h-3.5" />
                              <span>Teori & Kodu İncele</span>
                            </button>
                            <button
                              onClick={() => {
                                setSelectedAtlasArchId(arch.id);
                                loadAtlasDetail(arch.id);
                                runAtlasSim(arch.id);
                                setAtlasSubTab('interactive_sim');
                              }}
                              className="px-3 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-300 font-medium text-xs flex items-center justify-center transition-all"
                              title="Canlı Simülasyonu Başlat"
                            >
                              <Play className="w-3.5 h-3.5 fill-current" />
                            </button>
                          </div>
                        </div>
                      );
                    })}
                </div>
              </div>
            )}

            {/* ================================================================= */}
            {/* SUBTAB 2: MATHEMATICAL FORMULATION & REAL PYTORCH CODE             */}
            {/* ================================================================= */}
            {atlasSubTab === 'math_and_code' && selectedAtlasDetail && (
              <div className="space-y-6">
                {/* Mimari Başlığı ve Özet */}
                <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    <div className="space-y-1">
                      <div className="flex items-center space-x-2">
                        <span className="text-xs font-mono font-bold px-2 py-0.5 rounded bg-amber-500/20 text-amber-300 border border-amber-500/30">
                          {selectedAtlasDetail.acronym}
                        </span>
                        <span className="text-xs text-slate-400 font-mono">
                          Yıl: {selectedAtlasDetail.invention_year} • {selectedAtlasDetail.pioneers}
                        </span>
                      </div>
                      <h3 className="text-xl font-bold text-white tracking-tight">
                        {selectedAtlasDetail.name}
                      </h3>
                    </div>

                    <div className="flex items-center space-x-2">
                      <button
                        onClick={() => {
                          runAtlasSim(selectedAtlasDetail.id);
                          setAtlasSubTab('interactive_sim');
                        }}
                        className="px-4 py-2 rounded-xl bg-amber-600 hover:bg-amber-500 text-white font-medium text-xs flex items-center space-x-2 shadow-lg shadow-amber-600/30 transition-all"
                      >
                        <Play className="w-4 h-4 fill-white" />
                        <span>Canlı Simülasyonu Çalıştır</span>
                      </button>
                    </div>
                  </div>

                  {/* Problem & Core Idea */}
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-2">
                    <div className="p-4 rounded-xl bg-slate-950/80 border border-slate-800/80 space-y-1.5">
                      <div className="text-xs font-mono font-bold text-rose-400 flex items-center space-x-1.5">
                        <AlertTriangle className="w-4 h-4" />
                        <span>Çözdüğü Problem:</span>
                      </div>
                      <p className="text-xs text-slate-300 leading-relaxed font-sans">
                        {selectedAtlasDetail.problem_statement}
                      </p>
                    </div>

                    <div className="p-4 rounded-xl bg-slate-950/80 border border-slate-800/80 space-y-1.5">
                      <div className="text-xs font-mono font-bold text-emerald-400 flex items-center space-x-1.5">
                        <Lightbulb className="w-4 h-4" />
                        <span>Çekirdek Fikir (Core Idea):</span>
                      </div>
                      <p className="text-xs text-slate-300 leading-relaxed font-sans">
                        {selectedAtlasDetail.core_idea}
                      </p>
                    </div>
                  </div>
                </div>

                {/* Matematiksel Formülasyon & PyTorch Kodu */}
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                  {/* Sol Kolon: Matematik & Avantajlar */}
                  <div className="lg:col-span-5 space-y-6">
                    {/* Matematiksel Denklem */}
                    <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-3">
                      <h4 className="text-xs font-bold text-amber-300 font-mono flex items-center space-x-2">
                        <Binary className="w-4 h-4 text-amber-400" />
                        <span>Matematiksel Formülasyon</span>
                      </h4>
                      <div className="p-4 rounded-xl bg-slate-950 border border-slate-800 font-mono text-sm text-white overflow-x-auto space-y-2">
                        <div className="text-amber-300 font-bold">
                          {selectedAtlasDetail.math_formulation}
                        </div>
                        <div className="text-[11px] text-slate-400 pt-1 border-t border-slate-800">
                          {selectedAtlasDetail.inductive_bias}
                        </div>
                      </div>
                    </div>

                    {/* Güçlü Yönler & Sınırlar */}
                    <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                      <div className="space-y-2">
                        <div className="text-xs font-mono font-bold text-emerald-400 flex items-center space-x-1.5">
                          <CheckCircle2 className="w-4 h-4" />
                          <span>Temel Güçlü Yönler (Key Advantages):</span>
                        </div>
                        <ul className="space-y-1 text-xs text-slate-300 list-disc list-inside">
                          {selectedAtlasDetail.key_advantages.map((adv: string, aidx: number) => (
                            <li key={aidx}>{adv}</li>
                          ))}
                        </ul>
                      </div>

                      <div className="space-y-2 pt-2 border-t border-slate-800/80">
                        <div className="text-xs font-mono font-bold text-rose-400 flex items-center space-x-1.5">
                          <AlertTriangle className="w-4 h-4" />
                          <span>Kısıtlar & Dezavantajlar (Limitations):</span>
                        </div>
                        <ul className="space-y-1 text-xs text-slate-400 list-disc list-inside">
                          {selectedAtlasDetail.limitations.map((lim: string, lidx: number) => (
                            <li key={lidx}>{lim}</li>
                          ))}
                        </ul>
                      </div>
                    </div>

                    {/* Transformer ile İlişkisi */}
                    <div className="p-4 rounded-2xl bg-amber-950/20 border border-amber-500/30 space-y-1.5">
                      <span className="text-xs font-mono font-bold text-amber-400 block">
                        🔗 Transformer Mimarisiyle Karşılaştırma & İlişki:
                      </span>
                      <p className="text-xs text-slate-300 leading-relaxed font-sans">
                        {selectedAtlasDetail.comparison_with_transformer}
                      </p>
                    </div>
                  </div>

                  {/* Sağ Kolon: Gerçek PyTorch Kodu */}
                  <div className="lg:col-span-7 space-y-4">
                    <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-3">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-bold text-white font-mono flex items-center space-x-2">
                          <Code2 className="w-4 h-4 text-emerald-400" />
                          <span>Çalıştırılabilir PyTorch Referans Kodu (Framework Implementation)</span>
                        </span>
                        <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300">
                          PyTorch 2.x
                        </span>
                      </div>

                      <pre className="p-4 rounded-xl bg-slate-950 border border-slate-800 font-mono text-xs text-emerald-300 overflow-x-auto leading-relaxed max-h-[500px]">
                        <code>{selectedAtlasDetail.pytorch_snippet}</code>
                      </pre>

                      {/* Referans Makaleler */}
                      <div className="pt-2 text-xs font-mono text-slate-400 space-y-1">
                        <span className="font-bold text-slate-300 block text-[11px]">Akademik Referanslar:</span>
                        {selectedAtlasDetail.reference_papers.map((paper: string, pidx: number) => (
                          <div key={pidx} className="text-slate-400 text-[11px] truncate">
                            📄 {paper}
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            )}

            {/* ================================================================= */}
            {/* SUBTAB 3: INTERACTIVE PARAMETRIC SIMULATOR                         */}
            {/* ================================================================= */}
            {atlasSubTab === 'interactive_sim' && (
              <div className="space-y-6">
                <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    <div>
                      <h3 className="text-sm font-bold text-white font-mono flex items-center space-x-2">
                        <Play className="w-4 h-4 text-amber-400" />
                        <span>Canlı Parametrik Simülatör: {selectedAtlasDetail?.name || selectedAtlasArchId}</span>
                      </h3>
                      <span className="text-xs text-slate-400">
                        Parametreleri değiştirip anında tensör boyutlarını, parametre sayılarını ve FLOP maliyetlerini hesaplayın.
                      </span>
                    </div>

                    <div className="flex items-center space-x-2">
                      <span className="text-xs text-slate-400 font-mono">Mimari:</span>
                      <select
                        value={selectedAtlasArchId}
                        onChange={(e) => {
                          const newId = e.target.value;
                          setSelectedAtlasArchId(newId);
                          loadAtlasDetail(newId);
                          runAtlasSim(newId);
                        }}
                        className="px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-white font-mono text-xs"
                      >
                        {atlasCatalog.map((a: any) => (
                          <option key={a.id} value={a.id}>
                            {a.acronym} - {a.name}
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>

                  {/* Parametre Girişleri */}
                  <div className="p-4 rounded-xl bg-slate-950/80 border border-slate-800 space-y-3">
                    <span className="text-xs font-mono font-bold text-amber-400 block">
                      Hiperparametre Kontrolleri ({selectedAtlasArchId.toUpperCase()}):
                    </span>
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs font-mono">
                      {selectedAtlasDetail?.default_parameters && Object.keys(selectedAtlasDetail.default_parameters).map((pKey) => {
                        const val = atlasSimParams[pKey] !== undefined ? atlasSimParams[pKey] : selectedAtlasDetail.default_parameters[pKey];
                        const isNum = typeof val === 'number';
                        return (
                          <div key={pKey} className="space-y-1">
                            <span className="text-slate-400 text-[11px] block">{pKey}:</span>
                            <input
                              type={isNum ? 'number' : 'text'}
                              value={val}
                              onChange={(e) => {
                                const newV = isNum ? Number(e.target.value) : e.target.value;
                                setAtlasSimParams((prev: any) => ({ ...prev, [pKey]: newV }));
                              }}
                              className="w-full px-2.5 py-1.5 rounded bg-slate-900 border border-slate-800 text-white text-xs font-mono"
                            />
                          </div>
                        );
                      })}
                    </div>

                    <div className="pt-2 flex justify-end">
                      <button
                        id="btn-run-atlas-sim"
                        onClick={() => runAtlasSim()}
                        disabled={atlasSimLoading}
                        className="px-6 py-2 rounded-xl bg-amber-600 hover:bg-amber-500 text-white font-medium text-xs flex items-center space-x-2 shadow-lg shadow-amber-600/30 transition-all disabled:opacity-50"
                      >
                        <Play className="w-4 h-4 fill-white" />
                        <span>Simülasyonu Çalıştır & Tensör Akışını İncele</span>
                      </button>
                    </div>
                  </div>
                </div>

                {/* Simülasyon Çıktı Paneli */}
                {atlasSimResult && (
                  <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-6">
                    <div className="flex items-center justify-between">
                      <div>
                        <h4 className="text-sm font-bold text-white font-mono flex items-center space-x-2">
                          <span>Hesaplama Grafiği & Tensör Boyutları:</span>
                          <span className="text-amber-400">{atlasSimResult.architecture}</span>
                        </h4>
                        <p className="text-xs text-slate-400 mt-0.5 font-sans">
                          {atlasSimResult.explanation}
                        </p>
                      </div>

                      {atlasSimResult.total_parameters && (
                        <div className="text-right font-mono">
                          <span className="text-[10px] text-slate-400 block">Parametre Büyüklüğü</span>
                          <span className="text-lg font-bold text-emerald-400">
                            {(atlasSimResult.total_parameters / 1e3).toFixed(1)}k
                          </span>
                        </div>
                      )}
                    </div>

                    {/* Boyut ve İstatistik Kartları */}
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs font-mono">
                      {atlasSimResult.input_shape && (
                        <div className="p-3.5 rounded-xl bg-slate-950/80 border border-slate-800">
                          <span className="text-[10px] text-slate-400 block">Girdi Boyutu (Shape):</span>
                          <span className="text-sm font-bold text-cyan-300">[{atlasSimResult.input_shape.join(', ')}]</span>
                        </div>
                      )}
                      {atlasSimResult.output_shape && (
                        <div className="p-3.5 rounded-xl bg-slate-950/80 border border-slate-800">
                          <span className="text-[10px] text-slate-400 block">Çıktı Boyutu (Shape):</span>
                          <span className="text-sm font-bold text-emerald-300">[{atlasSimResult.output_shape.join(', ')}]</span>
                        </div>
                      )}
                      {atlasSimResult.total_flops && (
                        <div className="p-3.5 rounded-xl bg-slate-950/80 border border-slate-800">
                          <span className="text-[10px] text-slate-400 block">İleri Geçiş FLOPs:</span>
                          <span className="text-sm font-bold text-amber-300">{(atlasSimResult.total_flops / 1e6).toFixed(2)} MFLOPs</span>
                        </div>
                      )}
                      {atlasSimResult.complexity_comparison && (
                        <div className="p-3.5 rounded-xl bg-slate-950/80 border border-slate-800">
                          <span className="text-[10px] text-slate-400 block">Karmaşıklık:</span>
                          <span className="text-xs font-bold text-purple-300">{atlasSimResult.complexity_comparison}</span>
                        </div>
                      )}
                    </div>

                    {/* Mimari Özel Çıktıları */}
                    {/* MoE Uzman Atamaları */}
                    {atlasSimResult.token_assignments && (
                      <div className="space-y-3 pt-2">
                        <span className="text-xs font-mono font-bold text-amber-400 block">
                          Token-Uzman (Top-K Expert) Yönlendirme Dağılımı:
                        </span>
                        <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-3">
                          {atlasSimResult.token_assignments.map((ta: any) => (
                            <div key={ta.token_index} className="p-3 rounded-xl bg-slate-950 border border-slate-800 space-y-1.5 font-mono text-xs">
                              <div className="text-white font-bold">Token #{ta.token_index}</div>
                              <div className="text-slate-400 text-[11px]">
                                Seçilen Uzmanlar: [{ta.selected_experts.join(', ')}]
                              </div>
                              <div className="text-emerald-400 text-[11px]">
                                Ağırlıklar: [{ta.expert_weights.join(', ')}]
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    {/* Difüzyon SNR Dağılımı */}
                    {atlasSimResult.signal_percentage !== undefined && (
                      <div className="p-4 rounded-xl bg-slate-950 border border-slate-800 space-y-2 font-mono text-xs">
                        <div className="flex items-center justify-between">
                          <span className="text-amber-400 font-bold">Zaman Adımı t={atlasSimResult.current_timestep_t} Gürültü Oranı</span>
                          <span className="text-slate-300">SNR = {atlasSimResult.signal_to_noise_ratio_snr}</span>
                        </div>
                        <div className="h-4 w-full bg-slate-900 rounded-lg overflow-hidden flex border border-slate-800">
                          <div className="bg-emerald-500 h-full flex items-center justify-center text-[10px] font-bold text-slate-950" style={{ width: `${atlasSimResult.signal_percentage}%` }}>
                            Sinyal %{atlasSimResult.signal_percentage}
                          </div>
                          <div className="bg-purple-600 h-full flex items-center justify-center text-[10px] font-bold text-white" style={{ width: `${atlasSimResult.noise_percentage}%` }}>
                            Gürültü %{atlasSimResult.noise_percentage}
                          </div>
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

            {/* ================================================================= */}
            {/* SUBTAB 4: TRANSFORMER COMPARISON MATRIX & RADAR SCORE              */}
            {/* ================================================================= */}
            {atlasSubTab === 'transformer_comparison' && (
              <div className="space-y-6">
                {/* Mimari Seçici Çipleri */}
                <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    <div>
                      <h3 className="text-sm font-bold text-white font-mono flex items-center space-x-2">
                        <BarChart3 className="w-4 h-4 text-amber-400" />
                        <span>Transformer Mimarisi ile Yan Yana Karşılaştırma Matrisi</span>
                      </h3>
                      <span className="text-xs text-slate-400">
                        Karşılaştırmak istediğiniz mimarileri seçerek 5 boyutlu radar puanlarını ve teknik farkları inceleyin.
                      </span>
                    </div>

                    <div className="flex flex-wrap gap-1.5">
                      {atlasCatalog.map((arch: any) => {
                        const inList = atlasCompareList.includes(arch.id);
                        return (
                          <button
                            key={arch.id}
                            onClick={() => {
                              const nextList = inList
                                ? atlasCompareList.filter((x: any) => x !== arch.id)
                                : [...atlasCompareList, arch.id];
                              setAtlasCompareList(nextList);
                              runAtlasCompare(nextList);
                            }}
                            className={`px-3 py-1 rounded-lg text-xs font-mono font-medium transition-all ${
                              inList
                                ? 'bg-amber-600 text-white'
                                : 'bg-slate-900 text-slate-400 hover:bg-slate-800 border border-slate-800'
                            }`}
                          >
                            {arch.acronym}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                </div>

                {/* Radar Puanları Karşılaştırma Kartları */}
                {atlasCompareResult?.radar_data && (
                  <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
                    {atlasCompareResult.radar_data.map((rItem: any, rIdx: number) => (
                      <div key={rIdx} className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-3 font-mono text-xs">
                        <div className="flex items-center justify-between">
                          <span className="text-sm font-bold text-amber-400">{rItem.name}</span>
                          <span className="text-[10px] text-slate-500">Profil Puanları</span>
                        </div>
                        <div className="space-y-2 pt-1 text-[11px]">
                          <div>
                            <div className="flex justify-between text-slate-400 mb-0.5">
                              <span>Dizi Ölçekleme (Scalability):</span>
                              <span className="text-white font-bold">{rItem.scores.sequence_scalability}/10</span>
                            </div>
                            <div className="h-1.5 bg-slate-900 rounded-full overflow-hidden">
                              <div className="bg-amber-500 h-full" style={{ width: `${rItem.scores.sequence_scalability * 10}%` }} />
                            </div>
                          </div>
                          <div>
                            <div className="flex justify-between text-slate-400 mb-0.5">
                              <span>Örnek Verimliliği (Sample Eff.):</span>
                              <span className="text-white font-bold">{rItem.scores.sample_efficiency}/10</span>
                            </div>
                            <div className="h-1.5 bg-slate-900 rounded-full overflow-hidden">
                              <div className="bg-cyan-500 h-full" style={{ width: `${rItem.scores.sample_efficiency * 10}%` }} />
                            </div>
                          </div>
                          <div>
                            <div className="flex justify-between text-slate-400 mb-0.5">
                              <span>Paralel Eğitim (Parallel Train):</span>
                              <span className="text-white font-bold">{rItem.scores.parallel_training}/10</span>
                            </div>
                            <div className="h-1.5 bg-slate-900 rounded-full overflow-hidden">
                              <div className="bg-emerald-500 h-full" style={{ width: `${rItem.scores.parallel_training * 10}%` }} />
                            </div>
                          </div>
                          <div>
                            <div className="flex justify-between text-slate-400 mb-0.5">
                              <span>Çıkarım Hızı & O(1) Bellek:</span>
                              <span className="text-white font-bold">{rItem.scores.inference_speed}/10</span>
                            </div>
                            <div className="h-1.5 bg-slate-900 rounded-full overflow-hidden">
                              <div className="bg-purple-500 h-full" style={{ width: `${rItem.scores.inference_speed * 10}%` }} />
                            </div>
                          </div>
                          <div>
                            <div className="flex justify-between text-slate-400 mb-0.5">
                              <span>Temsil Gücü (Capacity):</span>
                              <span className="text-white font-bold">{rItem.scores.representation_power}/10</span>
                            </div>
                            <div className="h-1.5 bg-slate-900 rounded-full overflow-hidden">
                              <div className="bg-rose-500 h-full" style={{ width: `${rItem.scores.representation_power * 10}%` }} />
                            </div>
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                )}

                {/* Karşılaştırmalı Detay Tablosu */}
                {atlasCompareResult?.matrix && (
                  <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                    <h4 className="text-xs font-bold text-white font-mono">
                      Detaylı Mimari Özellik Matrisi
                    </h4>
                    <div className="overflow-x-auto">
                      <table className="w-full text-xs font-mono text-left">
                        <thead>
                          <tr className="border-b border-slate-800 text-slate-400">
                            <th className="py-2.5 px-3">Mimari</th>
                            <th className="py-2.5 px-3">Zaman Karmaşıklığı</th>
                            <th className="py-2.5 px-3">Bellek / Durum</th>
                            <th className="py-2.5 px-3">İndüktif Önyargı</th>
                            <th className="py-2.5 px-3">Transformer ile Fark</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-800/60">
                          {atlasCompareResult.matrix.acronyms.map((acronym: string, idx: number) => (
                            <tr key={idx} className="hover:bg-slate-800/30 transition-all">
                              <td className="py-2.5 px-3 font-semibold text-white">
                                <span className="px-2 py-0.5 rounded bg-amber-500/20 text-amber-300 mr-1.5">
                                  {acronym}
                                </span>
                                {atlasCompareResult.matrix.architectures[idx]}
                              </td>
                              <td className="py-2.5 px-3 text-cyan-300">{atlasCompareResult.matrix.time_complexities[idx]}</td>
                              <td className="py-2.5 px-3 text-slate-300">{atlasCompareResult.matrix.space_complexities[idx]}</td>
                              <td className="py-2.5 px-3 text-emerald-400">{atlasCompareResult.matrix.inductive_biases[idx].split(':')[0]}</td>
                              <td className="py-2.5 px-3 text-slate-400 max-w-xs truncate font-sans text-[11px]" title={atlasCompareResult.matrix.transformer_relations[idx]}>
                                {atlasCompareResult.matrix.transformer_relations[idx]}
                              </td>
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
