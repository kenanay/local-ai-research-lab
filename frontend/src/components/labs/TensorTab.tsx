'use client';

import React from 'react';
import {
  Activity,
  AlertTriangle,
  Binary,
  Box,
  CheckCircle2,
  Code2,
  Gauge,
  Layers,
  Lightbulb,
  Network,
  Play,
  RefreshCw,
  Sliders,
  Split,
  Table,
  Zap
} from 'lucide-react';

export function TensorTab({ ctx }: { ctx: any }) {
  const {
    activationInputStr,
    activationLoading,
    activationResult,
    bcastLoading,
    bcastResult,
    bcastShapeA,
    bcastShapeB,
    benchDimK,
    benchDimM,
    benchDimN,
    benchLoading,
    benchResult,
    ffnDModel,
    ffnLoading,
    ffnResult,
    ffnSeqLen,
    gemmResult,
    gemmSelectedCell,
    linearInputStr,
    linearLoading,
    linearLr,
    linearResult,
    linearTargetStr,
    runActivationsSim,
    runBroadcastingCheck,
    runFfnSim,
    runGemmBenchmark,
    runLinearFwdBwd,
    runTensorInspect,
    setActivationInputStr,
    setBcastShapeA,
    setBcastShapeB,
    setBenchDimK,
    setBenchDimM,
    setBenchDimN,
    setFfnDModel,
    setFfnSeqLen,
    setGemmSelectedCell,
    setLinearInputStr,
    setLinearLr,
    setLinearTargetStr,
    setTensorDtype,
    setTensorShapeInput,
    setTensorSubTab,
    setTensorTranspose,
    tensorDtype,
    tensorInspectData,
    tensorInspectLoading,
    tensorShapeInput,
    tensorSubTab,
    tensorTranspose,
  } = ctx;

  return (
          <div className="space-y-6">
            {/* Faz 4 Sub-Tabs Header */}
            <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-3">
              <div className="flex items-center space-x-3">
                <button
                  id="tab-btn-anatomy"
                  onClick={() => setTensorSubTab('anatomy')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-sm font-medium transition-all ${
                    tensorSubTab === 'anatomy'
                      ? 'bg-violet-600 text-white shadow-lg shadow-violet-600/30'
                      : 'text-slate-400 hover:text-white hover:bg-slate-900'
                  }`}
                >
                  <Box className="w-4 h-4" />
                  <span>1. Tensör Anatomisi & Strides</span>
                </button>
                <button
                  id="tab-btn-broadcasting"
                  onClick={() => setTensorSubTab('broadcasting')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-sm font-medium transition-all ${
                    tensorSubTab === 'broadcasting'
                      ? 'bg-violet-600 text-white shadow-lg shadow-violet-600/30'
                      : 'text-slate-400 hover:text-white hover:bg-slate-900'
                  }`}
                >
                  <Split className="w-4 h-4" />
                  <span>2. Broadcasting Kuralları</span>
                </button>
                <button
                  id="tab-btn-gemm"
                  onClick={() => setTensorSubTab('gemm')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-sm font-medium transition-all ${
                    tensorSubTab === 'gemm'
                      ? 'bg-violet-600 text-white shadow-lg shadow-violet-600/30'
                      : 'text-slate-400 hover:text-white hover:bg-slate-900'
                  }`}
                >
                  <Zap className="w-4 h-4" />
                  <span>3. GEMM & Metal Benchmark</span>
                </button>
                <button
                  id="tab-btn-neural"
                  onClick={() => setTensorSubTab('neural')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-sm font-medium transition-all ${
                    tensorSubTab === 'neural'
                      ? 'bg-violet-600 text-white shadow-lg shadow-violet-600/30'
                      : 'text-slate-400 hover:text-white hover:bg-slate-900'
                  }`}
                >
                  <Layers className="w-4 h-4" />
                  <span>4. Neural Katman & Aktivasyonlar</span>
                </button>
              </div>

              <div className="flex items-center space-x-2 text-xs font-mono text-slate-400 bg-slate-900/60 px-3 py-1.5 rounded-lg border border-slate-800">
                <span className="w-2 h-2 rounded-full bg-violet-400 animate-pulse" />
                <span>Faz 4: PyTorch MPS + C-Strides Engine Aktif</span>
              </div>
            </div>

            {/* SUBTAB 1: TENSOR ANATOMY & STRIDES */}
            {tensorSubTab === 'anatomy' && (
              <div className="space-y-6">
                {/* Explanation First Pedagogical Panel */}
                <div className="glass-panel p-5 rounded-2xl border border-violet-500/20 bg-gradient-to-r from-violet-950/20 via-slate-900/40 to-slate-900/30">
                  <div className="flex items-start space-x-3.5">
                    <div className="p-2.5 rounded-xl bg-violet-500/10 border border-violet-500/30 text-violet-400 shrink-0">
                      <Lightbulb className="w-5 h-5" />
                    </div>
                    <div className="space-y-1">
                      <h3 className="font-semibold text-violet-200 text-sm">
                        Ne Yapıyoruz & Neden Öğreniyoruz? (Tensör Anatomisi ve Bellek Yerleşimi)
                      </h3>
                      <p className="text-xs text-slate-300 leading-relaxed">
                        Tüm derin öğrenme kütüphaneleri (PyTorch, JAX, TensorFlow) N-boyutlu dizileri bellekte <strong>tek boyutlu (1D) kesintisiz bir bayt dizisi (flat memory array)</strong> olarak tutar.
                        Tensörün şekli (shape), veri tipi (dtype) ve bir sonraki elemana geçmek için kaç bayt atlanacağını belirten <strong>adımları (strides)</strong> bu 1D bellek üzerinde mantıksal bir koordinat sistemi kurar.
                        <code className="text-violet-300 font-mono ml-1">.transpose()</code> yapıldığında bellek kopyalanmaz, yalnızca stride sırası değişir. Bu durum tensörü <strong>non-contiguous</strong> yapar ve neden <code className="text-rose-300 font-mono">.view()</code> çağırmadan önce <code className="text-emerald-300 font-mono">.contiguous()</code> gerektiğinin temel donanımsal sebebidir.
                      </p>
                    </div>
                  </div>
                </div>

                {/* Interactive Controls & Presets */}
                <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                  {/* Left Column: Input Form */}
                  <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4">
                    <h4 className="text-sm font-semibold text-slate-200 flex items-center space-x-2">
                      <Sliders className="w-4 h-4 text-violet-400" />
                      <span>Tensör Parametreleri</span>
                    </h4>

                    {/* Shape Presets */}
                    <div>
                      <label className="text-xs text-slate-400 block mb-1.5">Şablon Şekiller (Presets):</label>
                      <div className="grid grid-cols-2 gap-2 text-xs">
                        <button
                          type="button"
                          onClick={() => { setTensorShapeInput('8'); runTensorInspect('8', tensorDtype, tensorTranspose); }}
                          className="px-2.5 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-800 text-slate-300 font-mono text-left"
                        >
                          1D: [8] (Bias)
                        </button>
                        <button
                          type="button"
                          onClick={() => { setTensorShapeInput('4, 8'); runTensorInspect('4, 8', tensorDtype, tensorTranspose); }}
                          className="px-2.5 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-800 text-slate-300 font-mono text-left"
                        >
                          2D: [4, 8] (Weight)
                        </button>
                        <button
                          type="button"
                          onClick={() => { setTensorShapeInput('2, 4, 8'); runTensorInspect('2, 4, 8', tensorDtype, tensorTranspose); }}
                          className="px-2.5 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-800 text-slate-300 font-mono text-left"
                        >
                          3D: [2, 4, 8] (B,S,D)
                        </button>
                        <button
                          type="button"
                          onClick={() => { setTensorShapeInput('2, 4, 4, 8'); runTensorInspect('2, 4, 4, 8', tensorDtype, tensorTranspose); }}
                          className="px-2.5 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-800 text-slate-300 font-mono text-left"
                        >
                          4D: [2, 4, 4, 8] (Heads)
                        </button>
                      </div>
                    </div>

                    {/* Custom Shape Input */}
                    <div>
                      <label className="text-xs text-slate-400 block mb-1.5">Tensör Şekli (Virgülle Ayrılmış):</label>
                      <input
                        id="tensor-shape-input"
                        type="text"
                        value={tensorShapeInput}
                        onChange={(e) => setTensorShapeInput(e.target.value)}
                        placeholder="Örn: 2, 4, 8"
                        className="w-full bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-sm text-slate-100 font-mono focus:outline-none focus:border-violet-500"
                      />
                    </div>

                    {/* Dtype Selection */}
                    <div>
                      <label className="text-xs text-slate-400 block mb-1.5">Hassasiyet (Dtype / Veri Tipi):</label>
                      <select
                        id="tensor-dtype-select"
                        value={tensorDtype}
                        onChange={(e) => {
                          setTensorDtype(e.target.value);
                          runTensorInspect(tensorShapeInput, e.target.value, tensorTranspose);
                        }}
                        className="w-full bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-sm text-slate-100 font-mono focus:outline-none focus:border-violet-500"
                      >
                        <option value="float32">float32 (FP32 - 4 Bayt / Eleman)</option>
                        <option value="bfloat16">bfloat16 (BF16 - 2 Bayt / Eleman)</option>
                        <option value="float16">float16 (FP16 - 2 Bayt / Eleman)</option>
                        <option value="int8">int8 (INT8 - 1 Bayt / Eleman - Quantized)</option>
                        <option value="int4">int4 (INT4 - 0.5 Bayt / Eleman - 4-bit)</option>
                        <option value="int32">int32 (INT32 - 4 Bayt / Eleman)</option>
                      </select>
                    </div>

                    {/* Transpose Toggle */}
                    <div className="pt-2 border-t border-slate-800">
                      <label className="flex items-center space-x-3 cursor-pointer">
                        <input
                          id="tensor-transpose-toggle"
                          type="checkbox"
                          checked={tensorTranspose}
                          onChange={(e) => {
                            setTensorTranspose(e.target.checked);
                            runTensorInspect(tensorShapeInput, tensorDtype, e.target.checked);
                          }}
                          className="w-4 h-4 rounded text-violet-600 bg-slate-900 border-slate-700 focus:ring-violet-500"
                        />
                        <span className="text-xs text-slate-300">
                          Son 2 boyutu transpoze et (<code className="text-violet-400 font-mono">.transpose(-2, -1)</code>)
                        </span>
                      </label>
                    </div>

                    <button
                      id="btn-inspect-tensor"
                      onClick={() => runTensorInspect()}
                      disabled={tensorInspectLoading}
                      className="w-full py-2.5 rounded-xl bg-violet-600 hover:bg-violet-500 text-white font-medium text-sm transition-all shadow-lg shadow-violet-600/30 flex items-center justify-center space-x-2"
                    >
                      {tensorInspectLoading ? (
                        <RefreshCw className="w-4 h-4 animate-spin" />
                      ) : (
                        <Activity className="w-4 h-4" />
                      )}
                      <span>Tensör Anatomisini Analiz Et</span>
                    </button>
                  </div>

                  {/* Right 2 Columns: Inspection Results & Visual Stride Representation */}
                  <div className="lg:col-span-2 space-y-4">
                    {tensorInspectData ? (
                      <>
                        {/* 6 Key Stat Cards */}
                        <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
                          <div className="glass-panel p-3.5 rounded-xl border border-slate-800 bg-slate-900/60">
                            <span className="text-[11px] text-slate-400 block font-mono">RANK / BOYUT</span>
                            <span className="text-lg font-bold text-violet-300 font-mono">
                              {tensorInspectData.rank}D
                            </span>
                            <span className="text-[11px] text-slate-500 block truncate">
                              {tensorInspectData.rank_description}
                            </span>
                          </div>

                          <div className="glass-panel p-3.5 rounded-xl border border-slate-800 bg-slate-900/60">
                            <span className="text-[11px] text-slate-400 block font-mono">TOPLAM ELEMAN (NUMEL)</span>
                            <span className="text-lg font-bold text-cyan-300 font-mono">
                              {tensorInspectData.numel.toLocaleString()}
                            </span>
                            <span className="text-[11px] text-slate-500 block font-mono">
                              {tensorInspectData.shape.join(' × ')}
                            </span>
                          </div>

                          <div className="glass-panel p-3.5 rounded-xl border border-slate-800 bg-slate-900/60">
                            <span className="text-[11px] text-slate-400 block font-mono">BELLEK AYAK İZİ</span>
                            <span className="text-lg font-bold text-emerald-300 font-mono">
                              {tensorInspectData.memory_footprint_str}
                            </span>
                            <span className="text-[11px] text-slate-500 block font-mono">
                              {tensorInspectData.total_bytes} Bayt
                            </span>
                          </div>

                          <div className="glass-panel p-3.5 rounded-xl border border-slate-800 bg-slate-900/60">
                            <span className="text-[11px] text-slate-400 block font-mono">ELEMAN BAŞINA BAYT</span>
                            <span className="text-lg font-bold text-amber-300 font-mono">
                              {tensorInspectData.bytes_per_element} B
                            </span>
                            <span className="text-[11px] text-slate-500 block font-mono">
                              {tensorInspectData.dtype}
                            </span>
                          </div>

                          <div className="glass-panel p-3.5 rounded-xl border border-slate-800 bg-slate-900/60">
                            <span className="text-[11px] text-slate-400 block font-mono">STRIDE VEKTÖRÜ</span>
                            <span className="text-lg font-bold text-fuchsia-300 font-mono">
                              [{tensorInspectData.stride.join(', ')}]
                            </span>
                            <span className="text-[11px] text-slate-500 block">
                              Adım uzaklıkları
                            </span>
                          </div>

                          <div className="glass-panel p-3.5 rounded-xl border border-slate-800 bg-slate-900/60">
                            <span className="text-[11px] text-slate-400 block font-mono">CONTIGUOUS (SÜREKLİ)</span>
                            <div className="flex items-center space-x-1.5 mt-0.5">
                              <span className={`w-2.5 h-2.5 rounded-full ${tensorInspectData.is_contiguous ? 'bg-emerald-400' : 'bg-rose-400 animate-pulse'}`} />
                              <span className={`text-base font-bold font-mono ${tensorInspectData.is_contiguous ? 'text-emerald-400' : 'text-rose-400'}`}>
                                {tensorInspectData.is_contiguous ? 'EVET (Sürekli)' : 'HAYIR (Non-contiguous)'}
                              </span>
                            </div>
                            <span className="text-[11px] text-slate-500 block">
                              {tensorInspectData.is_contiguous ? 'view() doğrudan çalışır' : 'view() için contiguous() şart'}
                            </span>
                          </div>
                        </div>

                        {/* Stride & Memory Layout Visualization */}
                        <div className="glass-panel p-5 rounded-xl border border-slate-800 space-y-3">
                          <h4 className="text-xs font-semibold text-slate-300 font-mono flex items-center space-x-2">
                            <Binary className="w-4 h-4 text-violet-400" />
                            <span>1D Düz Bellek Sırası & C-Pointer Adresleme Formülü</span>
                          </h4>
                          <div className="p-3 bg-slate-950 rounded-xl border border-slate-800 text-xs font-mono text-slate-300 overflow-x-auto space-y-1.5">
                            <div className="text-violet-400 font-bold">
                              Bellek Ofseti = {tensorInspectData.shape.map((_: number, i: number) => `(i_${i} × stride[${i}])`).join(' + ')}
                            </div>
                            <div className="text-slate-400">
                              Mevcut Strides: [{tensorInspectData.stride.map((s: number, i: number) => `dim_${i}: ${s}`).join(', ')}]
                            </div>
                          </div>

                          {/* Visual Cells Simulation */}
                          <div>
                            <span className="text-[11px] text-slate-400 block mb-1.5 font-mono">
                              Bellek Blokları Önizlemesi (İlk {Math.min(tensorInspectData.numel, 16)} Eleman):
                            </span>
                            <div className="flex flex-wrap gap-1.5">
                              {Array.from({ length: Math.min(tensorInspectData.numel, 16) }).map((_, idx) => (
                                <div
                                  key={idx}
                                  className={`px-2 py-1.5 rounded-md text-[11px] font-mono border ${
                                    tensorInspectData.is_contiguous
                                      ? 'bg-slate-900 border-slate-700 text-slate-200'
                                      : 'bg-rose-950/30 border-rose-800/50 text-rose-300'
                                  }`}
                                >
                                  idx:{idx}
                                </div>
                              ))}
                              {tensorInspectData.numel > 16 && (
                                <div className="px-2 py-1.5 rounded-md text-[11px] font-mono text-slate-500">
                                  ... +{tensorInspectData.numel - 16} daha
                                </div>
                              )}
                            </div>
                          </div>

                          {/* Pedagogical Explanation Box */}
                          <div className="p-3.5 rounded-xl bg-slate-900/80 border border-slate-800 text-xs text-slate-300 space-y-1">
                            <span className="font-semibold text-violet-300 block font-mono">Pedagojik Not:</span>
                            <p className="leading-relaxed">{tensorInspectData.explanation}</p>
                          </div>
                        </div>
                      </>
                    ) : (
                      <div className="glass-panel p-8 rounded-xl border border-slate-800 text-center text-slate-500">
                        Tensör analiz verisi yükleniyor...
                      </div>
                    )}
                  </div>
                </div>
              </div>
            )}

            {/* SUBTAB 2: BROADCASTING RULES SIMULATOR */}
            {tensorSubTab === 'broadcasting' && (
              <div className="space-y-6">
                {/* Explanation First Header */}
                <div className="glass-panel p-5 rounded-2xl border border-cyan-500/20 bg-gradient-to-r from-cyan-950/20 via-slate-900/40 to-slate-900/30">
                  <div className="flex items-start space-x-3.5">
                    <div className="p-2.5 rounded-xl bg-cyan-500/10 border border-cyan-500/30 text-cyan-400 shrink-0">
                      <Split className="w-5 h-5" />
                    </div>
                    <div className="space-y-1">
                      <h3 className="font-semibold text-cyan-200 text-sm">
                        Broadcasting (Otomatik Boyut Genişletme) Nasıl Çalışır?
                      </h3>
                      <p className="text-xs text-slate-300 leading-relaxed">
                        İki farklı şekle sahip tensör eleman-bazlı (element-wise) toplanırken veya çarpılırken belleği kopyalamadan boyutları sanal olarak genişletilir.
                        <strong>PyTorch / NumPy Broadcasting Kuralı:</strong> İki şekil <strong>sağdan sola (en sondaki boyuttan başlayarak)</strong> karşılaştırılır.
                        Her boyutta iki değer ya <strong>eşit</strong> olmalı, ya da <strong>en az biri 1</strong> olmalıdır. Biri 1 olan boyut, diğerinin değerine sanal olarak (<code className="text-cyan-300 font-mono">stride=0</code> ile) çoğaltılır.
                      </p>
                    </div>
                  </div>
                </div>

                {/* Broadcasting Controls & Presets */}
                <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                  {/* Left Column: Input Form */}
                  <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4">
                    <h4 className="text-sm font-semibold text-slate-200 flex items-center space-x-2">
                      <Sliders className="w-4 h-4 text-cyan-400" />
                      <span>Broadcasting Karşılaştırma</span>
                    </h4>

                    {/* Presets */}
                    <div>
                      <label className="text-xs text-slate-400 block mb-1.5">Örnek Senaryolar:</label>
                      <div className="space-y-2 text-xs">
                        <button
                          type="button"
                          onClick={() => { setBcastShapeA('3, 1'); setBcastShapeB('1, 4'); runBroadcastingCheck('3, 1', '1, 4'); }}
                          className="w-full px-3 py-2 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-800 text-slate-300 font-mono text-left flex justify-between items-center"
                        >
                          <span>[3, 1] + [1, 4]</span>
                          <span className="text-emerald-400 text-[10px]">Çıkış: [3, 4] (Grid)</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => { setBcastShapeA('2, 3, 4'); setBcastShapeB('4'); runBroadcastingCheck('2, 3, 4', '4'); }}
                          className="w-full px-3 py-2 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-800 text-slate-300 font-mono text-left flex justify-between items-center"
                        >
                          <span>[2, 3, 4] + [4]</span>
                          <span className="text-emerald-400 text-[10px]">Çıkış: [2, 3, 4] (Bias)</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => { setBcastShapeA('4, 1, 16'); setBcastShapeB('8, 16'); runBroadcastingCheck('4, 1, 16', '8, 16'); }}
                          className="w-full px-3 py-2 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-800 text-slate-300 font-mono text-left flex justify-between items-center"
                        >
                          <span>[4, 1, 16] + [8, 16]</span>
                          <span className="text-emerald-400 text-[10px]">Çıkış: [4, 8, 16]</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => { setBcastShapeA('3, 2'); setBcastShapeB('3, 3'); runBroadcastingCheck('3, 2', '3, 3'); }}
                          className="w-full px-3 py-2 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-800 text-slate-300 font-mono text-left flex justify-between items-center"
                        >
                          <span>[3, 2] + [3, 3]</span>
                          <span className="text-rose-400 text-[10px]">Uyumsuz! (Hata)</span>
                        </button>
                      </div>
                    </div>

                    <div>
                      <label className="text-xs text-slate-400 block mb-1.5">Tensör A Şekli:</label>
                      <input
                        id="bcast-shape-a-input"
                        type="text"
                        value={bcastShapeA}
                        onChange={(e) => setBcastShapeA(e.target.value)}
                        placeholder="Örn: 3, 1"
                        className="w-full bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-sm text-slate-100 font-mono focus:outline-none focus:border-cyan-500"
                      />
                    </div>

                    <div>
                      <label className="text-xs text-slate-400 block mb-1.5">Tensör B Şekli:</label>
                      <input
                        id="bcast-shape-b-input"
                        type="text"
                        value={bcastShapeB}
                        onChange={(e) => setBcastShapeB(e.target.value)}
                        placeholder="Örn: 1, 4"
                        className="w-full bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-sm text-slate-100 font-mono focus:outline-none focus:border-cyan-500"
                      />
                    </div>

                    <button
                      id="btn-check-broadcasting"
                      onClick={() => runBroadcastingCheck()}
                      disabled={bcastLoading}
                      className="w-full py-2.5 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white font-medium text-sm transition-all shadow-lg shadow-cyan-600/30 flex items-center justify-center space-x-2"
                    >
                      {bcastLoading ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Split className="w-4 h-4" />}
                      <span>Broadcasting Uyumluluğunu İncele</span>
                    </button>
                  </div>

                  {/* Right 2 Columns: Step-by-Step Broadcasting Simulation */}
                  <div className="lg:col-span-2 space-y-4">
                    {bcastResult ? (
                      <>
                        {/* Overall Result Banner */}
                        <div className={`p-4 rounded-xl border flex items-center justify-between ${
                          bcastResult.is_compatible
                            ? 'bg-emerald-950/30 border-emerald-500/40 text-emerald-200'
                            : 'bg-rose-950/30 border-rose-500/40 text-rose-200'
                        }`}>
                          <div className="flex items-center space-x-3">
                            {bcastResult.is_compatible ? (
                              <CheckCircle2 className="w-6 h-6 text-emerald-400 shrink-0" />
                            ) : (
                              <AlertTriangle className="w-6 h-6 text-rose-400 shrink-0" />
                            )}
                            <div>
                              <div className="font-bold text-sm">
                                {bcastResult.is_compatible ? 'BROADCASTING UYUMLU ✅' : 'BOYUT UYUŞMAZLIĞI (MISMATCH) ❌'}
                              </div>
                              <div className="text-xs text-slate-400 font-mono mt-0.5">
                                Tensör A: [{bcastResult.shape_a.join(', ')}] &nbsp;|&nbsp; Tensör B: [{bcastResult.shape_b.join(', ')}]
                              </div>
                            </div>
                          </div>

                          {bcastResult.is_compatible && (
                            <div className="text-right">
                              <span className="text-[10px] text-slate-400 block font-mono">HESAPLANAN ÇIKIŞ ŞEKLİ</span>
                              <span className="text-lg font-bold font-mono text-emerald-300">
                                [{bcastResult.result_shape.join(', ')}]
                              </span>
                            </div>
                          )}
                        </div>

                        {/* Step-by-Step Right-Aligned Table */}
                        <div className="glass-panel p-5 rounded-xl border border-slate-800 space-y-3">
                          <h4 className="text-xs font-semibold text-slate-300 font-mono flex items-center space-x-2">
                            <Table className="w-4 h-4 text-cyan-400" />
                            <span>Sağdan Sola Hizalanmış Boyut Analiz Tablosu</span>
                          </h4>

                          <div className="overflow-x-auto">
                            <table className="w-full text-left text-xs font-mono">
                              <thead>
                                <tr className="border-b border-slate-800 text-slate-400">
                                  <th className="py-2 px-3">Adım (Sağdan Sola)</th>
                                  <th className="py-2 px-3">Tensör A</th>
                                  <th className="py-2 px-3">Tensör B</th>
                                  <th className="py-2 px-3">Durum / Kural</th>
                                  <th className="py-2 px-3 text-right">Çıkış Boyutu</th>
                                </tr>
                              </thead>
                              <tbody className="divide-y divide-slate-800/60">
                                {bcastResult.steps.map((step: any, sIdx: number) => (
                                  <tr key={sIdx} className={step.compatible ? 'hover:bg-slate-900/40' : 'bg-rose-950/20'}>
                                    <td className="py-2.5 px-3 text-slate-300 font-bold">
                                      {step.axis_from_right ? `Eksen ${step.axis_from_right} (Sağ #${Math.abs(step.axis_from_right)})` : `Adım #${sIdx + 1}`}
                                    </td>
                                    <td className="py-2.5 px-3 text-slate-200">
                                      {step.dim_a}
                                    </td>
                                    <td className="py-2.5 px-3 text-slate-200">
                                      {step.dim_b}
                                    </td>
                                    <td className="py-2.5 px-3">
                                      <span className={`px-2 py-0.5 rounded text-[11px] ${
                                        step.compatible
                                          ? 'bg-slate-900 text-slate-300 border border-slate-700'
                                          : 'bg-rose-500/20 text-rose-300 border border-rose-500/40 font-bold'
                                      }`}>
                                        {step.explanation}
                                      </span>
                                    </td>
                                    <td className="py-2.5 px-3 text-right font-bold text-cyan-300">
                                      {step.output_dim !== null && step.output_dim !== undefined ? step.output_dim : 'HATA'}
                                    </td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>

                          <div className="p-3.5 rounded-xl bg-slate-900/80 border border-slate-800 text-xs text-slate-300 space-y-1">
                            <span className="font-semibold text-cyan-300 block font-mono">Sıfır Bellek Maliyeti (Zero-Copy Stride):</span>
                            <p className="leading-relaxed">
                              {bcastResult.pedagogy_note}
                            </p>
                          </div>
                        </div>
                      </>
                    ) : (
                      <div className="glass-panel p-8 rounded-xl border border-slate-800 text-center text-slate-500">
                        Broadcasting verisi yükleniyor...
                      </div>
                    )}
                  </div>
                </div>
              </div>
            )}

            {/* SUBTAB 3: GEMM & METAL (MPS) BENCHMARK */}
            {tensorSubTab === 'gemm' && (
              <div className="space-y-6">
                {/* Explanation First Header */}
                <div className="glass-panel p-5 rounded-2xl border border-amber-500/20 bg-gradient-to-r from-amber-950/20 via-slate-900/40 to-slate-900/30">
                  <div className="flex items-start space-x-3.5">
                    <div className="p-2.5 rounded-xl bg-amber-500/10 border border-amber-500/30 text-amber-400 shrink-0">
                      <Zap className="w-5 h-5" />
                    </div>
                    <div className="space-y-1">
                      <h3 className="font-semibold text-amber-200 text-sm">
                        GEMM (General Matrix Multiply) & Donanım Hızlandırma
                      </h3>
                      <p className="text-xs text-slate-300 leading-relaxed">
                        Yapay zeka modellerinin (özellikle Transformer Self-Attention ve FFN katmanlarının) hesaplama süresinin %90'ından fazlası <strong>GEMM: $C = A \times B + b$</strong> matris çarpımında geçer.
                        Her bir $C[i, j]$ hücresi, $A$ matrisinin $i$. satırı ile $B$ matrisinin $j$. sütununun noktasal çarpımıdır (Dot Product).
                        Aşağıdaki hücrelere tıklayarak her bir hesaplama adımını inceleyebilir ve Apple Silicon Metal (MPS) donanım hızlandırma testini canlı çalıştırabilirsiniz.
                      </p>
                    </div>
                  </div>
                </div>

                {/* Section A: Interactive GEMM Visualizer */}
                <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-6">
                  <div className="flex items-center justify-between">
                    <h4 className="text-sm font-semibold text-slate-200 font-mono flex items-center space-x-2">
                      <Code2 className="w-4 h-4 text-amber-400" />
                      <span>Hücre-Bazlı İnteraktif Matris Çarpımı: C = A × B + b</span>
                    </h4>
                    {gemmResult && (
                      <span className="text-xs font-mono text-amber-300 bg-amber-500/10 px-2.5 py-1 rounded-lg border border-amber-500/20">
                        Toplam FLOPs: {gemmResult.total_flops} (2 × M × N × K)
                      </span>
                    )}
                  </div>

                  {gemmResult && gemmResult.matrix_a && gemmResult.matrix_b && gemmResult.matrix_c ? (
                    <div className="grid grid-cols-1 md:grid-cols-4 gap-6 items-center">
                      {/* Matrix A */}
                      <div className="space-y-2">
                        <span className="text-xs text-slate-400 block font-mono">
                          Matris A [{gemmResult.shape_a?.join(' × ')}]
                        </span>
                        <div className="p-3 bg-slate-950 rounded-xl border border-slate-800 space-y-1.5">
                          {gemmResult.matrix_a?.map((row: number[], rIdx: number) => (
                            <div
                              key={rIdx}
                              className={`flex space-x-1.5 p-1 rounded-lg transition-colors ${
                                gemmSelectedCell?.row === rIdx ? 'bg-violet-900/40 border border-violet-500/40' : ''
                              }`}
                            >
                              {row.map((val: number, cIdx: number) => (
                                <div key={cIdx} className="w-10 py-1.5 text-center text-xs font-mono bg-slate-900 rounded border border-slate-800 text-slate-200">
                                  {val}
                                </div>
                              ))}
                            </div>
                          ))}
                        </div>
                      </div>

                      {/* Multiply Symbol */}
                      <div className="flex justify-center text-slate-500 text-lg font-bold font-mono">
                        ×
                      </div>

                      {/* Matrix B */}
                      <div className="space-y-2">
                        <span className="text-xs text-slate-400 block font-mono">
                          Matris B [{gemmResult.shape_b?.join(' × ')}]
                        </span>
                        <div className="p-3 bg-slate-950 rounded-xl border border-slate-800 space-y-1.5">
                          {gemmResult.matrix_b?.map((row: number[], rIdx: number) => (
                            <div key={rIdx} className="flex space-x-1.5 p-1">
                              {row.map((val: number, cIdx: number) => (
                                <div
                                  key={cIdx}
                                  className={`w-10 py-1.5 text-center text-xs font-mono rounded border transition-colors ${
                                    gemmSelectedCell?.col === cIdx
                                      ? 'bg-cyan-900/40 border-cyan-500/40 text-cyan-200'
                                      : 'bg-slate-900 border-slate-800 text-slate-200'
                                  }`}
                                >
                                  {val}
                                </div>
                              ))}
                            </div>
                          ))}
                        </div>
                      </div>

                      {/* Result Matrix C */}
                      <div className="space-y-2">
                        <span className="text-xs text-slate-400 block font-mono">
                          Sonuç C [{gemmResult.shape_c?.join(' × ')}] (Hücreye Tıkla):
                        </span>
                        <div className="p-3 bg-slate-950 rounded-xl border border-slate-800 space-y-1.5">
                          {gemmResult.matrix_c?.map((row: number[], rIdx: number) => (
                            <div key={rIdx} className="flex space-x-1.5 p-1">
                              {row.map((val: number, cIdx: number) => {
                                const isSelected = gemmSelectedCell?.row === rIdx && gemmSelectedCell?.col === cIdx;
                                return (
                                  <button
                                    key={cIdx}
                                    type="button"
                                    onClick={() => setGemmSelectedCell({ row: rIdx, col: cIdx })}
                                    className={`w-14 py-2 text-center text-xs font-mono font-bold rounded-lg border transition-all ${
                                      isSelected
                                        ? 'bg-amber-500 text-slate-950 border-amber-400 shadow-md shadow-amber-500/30 scale-105'
                                        : 'bg-slate-900 border-slate-700 text-amber-300 hover:border-amber-400'
                                    }`}
                                  >
                                    {val}
                                  </button>
                                );
                              })}
                            </div>
                          ))}
                        </div>
                      </div>
                    </div>
                  ) : null}

                  {/* Selected Cell Calculation Formula */}
                  {gemmResult && gemmSelectedCell && gemmResult.matrix_c && (
                    <div className="p-4 rounded-xl bg-slate-900/90 border border-slate-800 space-y-2">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-mono text-amber-300 font-bold">
                          Hücre C[{gemmSelectedCell.row}, {gemmSelectedCell.col}] Adım Adım Hesaplama Formülü:
                        </span>
                        <span className="text-[11px] font-mono text-slate-400">
                          Değer: {gemmResult.matrix_c?.[gemmSelectedCell.row]?.[gemmSelectedCell.col] ?? 'N/A'}
                        </span>
                      </div>
                      <div className="p-3 bg-slate-950 rounded-lg border border-slate-800 font-mono text-xs text-slate-200">
                        {(() => {
                          const step = gemmResult.cell_steps?.find(
                            (s: any) => s.row === gemmSelectedCell.row && s.col === gemmSelectedCell.col
                          );
                          return step ? step.formula : 'Hesaplama detayı bulunamadı.';
                        })()}
                      </div>
                    </div>
                  )}
                </div>

                {/* Section B: Metal (MPS) vs CPU Live Benchmark */}
                <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-5">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div>
                      <h4 className="text-sm font-semibold text-slate-200 font-mono flex items-center space-x-2">
                        <Gauge className="w-4 h-4 text-emerald-400" />
                        <span>Apple Silicon Metal (MPS) vs CPU Donanım Benchmark'ı</span>
                      </h4>
                      <p className="text-xs text-slate-400 mt-0.5">
                        Büyük ölçekli tensörlerde Metal GPU çekirdeklerinin matris çarpım hızlandırma katsayısını ölçün.
                      </p>
                    </div>

                    <div className="flex items-center space-x-2">
                      <button
                        type="button"
                        onClick={() => { setBenchDimM(256); setBenchDimK(256); setBenchDimN(256); }}
                        className={`px-3 py-1 rounded-lg text-xs font-mono border ${
                          benchDimM === 256 ? 'bg-emerald-600 text-white border-emerald-500' : 'bg-slate-900 text-slate-400 border-slate-800'
                        }`}
                      >
                        256³ (Küçük)
                      </button>
                      <button
                        type="button"
                        onClick={() => { setBenchDimM(512); setBenchDimK(512); setBenchDimN(512); }}
                        className={`px-3 py-1 rounded-lg text-xs font-mono border ${
                          benchDimM === 512 ? 'bg-emerald-600 text-white border-emerald-500' : 'bg-slate-900 text-slate-400 border-slate-800'
                        }`}
                      >
                        512³ (Orta)
                      </button>
                      <button
                        type="button"
                        onClick={() => { setBenchDimM(1024); setBenchDimK(1024); setBenchDimN(1024); }}
                        className={`px-3 py-1 rounded-lg text-xs font-mono border ${
                          benchDimM === 1024 ? 'bg-emerald-600 text-white border-emerald-500' : 'bg-slate-900 text-slate-400 border-slate-800'
                        }`}
                      >
                        1024³ (Büyük)
                      </button>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                    <div>
                      <label className="text-xs text-slate-400 block mb-1 font-mono">M (Satır A):</label>
                      <input
                        type="number"
                        value={benchDimM}
                        onChange={(e) => setBenchDimM(parseInt(e.target.value) || 256)}
                        className="w-full bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-xs font-mono text-slate-100"
                      />
                    </div>
                    <div>
                      <label className="text-xs text-slate-400 block mb-1 font-mono">K (İç Boyut):</label>
                      <input
                        type="number"
                        value={benchDimK}
                        onChange={(e) => setBenchDimK(parseInt(e.target.value) || 256)}
                        className="w-full bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-xs font-mono text-slate-100"
                      />
                    </div>
                    <div>
                      <label className="text-xs text-slate-400 block mb-1 font-mono">N (Sütun B):</label>
                      <input
                        type="number"
                        value={benchDimN}
                        onChange={(e) => setBenchDimN(parseInt(e.target.value) || 256)}
                        className="w-full bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-xs font-mono text-slate-100"
                      />
                    </div>
                  </div>

                  <button
                    id="btn-run-benchmark"
                    onClick={() => runGemmBenchmark()}
                    disabled={benchLoading}
                    className="w-full py-3 rounded-xl bg-gradient-to-r from-emerald-600 to-teal-500 hover:from-emerald-500 hover:to-teal-400 text-white font-medium text-sm transition-all shadow-lg shadow-emerald-600/20 flex items-center justify-center space-x-2"
                  >
                    {benchLoading ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
                    <span>Donanım GEMM Benchmark'ını Başlat (CPU vs MPS)</span>
                  </button>

                  {/* Benchmark Output Cards */}
                  {benchResult && (
                    <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-2">
                      {/* CPU Card */}
                      <div className="glass-panel p-4 rounded-xl border border-slate-800 bg-slate-900/60 space-y-2">
                        <span className="text-xs text-slate-400 font-mono block">CPU PERFORMANSI</span>
                        <div className="flex items-baseline space-x-2">
                          <span className="text-2xl font-bold font-mono text-slate-200">
                            {benchResult.cpu?.duration_ms ?? benchResult.cpu_duration_ms}
                          </span>
                          <span className="text-xs text-slate-500 font-mono">ms</span>
                        </div>
                        <div className="text-xs text-slate-400 font-mono">
                          Hız: <strong className="text-slate-200">{benchResult.cpu?.gflops ?? benchResult.cpu_gflops} GFLOPs</strong>
                        </div>
                      </div>

                      {/* MPS Card */}
                      <div className="glass-panel p-4 rounded-xl border border-emerald-500/40 bg-emerald-950/20 space-y-2">
                        <div className="flex items-center justify-between">
                          <span className="text-xs text-emerald-400 font-mono block">APPLE SILICON METAL (MPS)</span>
                          <span className="text-[10px] px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 font-mono">
                            GPU Unified
                          </span>
                        </div>
                        <div className="flex items-baseline space-x-2">
                          <span className="text-2xl font-bold font-mono text-emerald-300">
                            {benchResult.mps_metal?.duration_ms ?? benchResult.mps_duration_ms ?? 'Mevcut Değil'}
                          </span>
                          <span className="text-xs text-emerald-500 font-mono">ms</span>
                        </div>
                        <div className="text-xs text-emerald-300/80 font-mono">
                          Hız: <strong>{benchResult.mps_metal?.gflops ?? benchResult.mps_gflops ?? 'N/A'} GFLOPs</strong>
                        </div>
                      </div>

                      {/* Speedup Card */}
                      <div className="glass-panel p-4 rounded-xl border border-amber-500/40 bg-amber-950/20 space-y-2">
                        <span className="text-xs text-amber-400 font-mono block">HIZLANMA KATSAYISI (SPEEDUP)</span>
                        <div className="flex items-baseline space-x-2">
                          <span className="text-2xl font-bold font-mono text-amber-300">
                            {benchResult.mps_metal?.speedup_vs_cpu ?? (benchResult.speedup_factor ? `${benchResult.speedup_factor}x` : '1.0x')}
                          </span>
                        </div>
                        <div className="text-xs text-slate-400">
                          {benchResult.hardware_note || 'Metal Shader çekirdekleri matris çarpımını birleşik bellek havuzu üzerinde yüksek verimle paralelleştirdi.'}
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* SUBTAB 4: NEURAL NETWORK & ACTIVATIONS */}
            {tensorSubTab === 'neural' && (
              <div className="space-y-6">
                {/* Explanation First Header */}
                <div className="glass-panel p-5 rounded-2xl border border-fuchsia-500/20 bg-gradient-to-r from-fuchsia-950/20 via-slate-900/40 to-slate-900/30">
                  <div className="flex items-start space-x-3.5">
                    <div className="p-2.5 rounded-xl bg-fuchsia-500/10 border border-fuchsia-500/30 text-fuchsia-400 shrink-0">
                      <Layers className="w-5 h-5" />
                    </div>
                    <div className="space-y-1">
                      <h3 className="font-semibold text-fuchsia-200 text-sm">
                        Neural Network Katmanları, Aktivasyonlar & Transformer FFN Bloğu
                      </h3>
                      <p className="text-xs text-slate-300 leading-relaxed">
                        Yapay sinir ağları, doğrusal projeksiyonlar (Linear Layers) ile doğrusal olmayan aktivasyon fonksiyonlarının (ReLU, GELU, Softmax) zincirlenmesiyle çalışır.
                        Aşağıdaki 3 bölümde; aktivasyon eğrilerini ve yerel türevlerini inceleyebilir, tek bir Linear katmanda analitik Forward / Backward / SGD adımlarını gözlemleyebilir ve Transformer mimarisinin d_model → 4×d_model → d_model genişletme bloğunu simüle edebilirsiniz.
                      </p>
                    </div>
                  </div>
                </div>

                {/* Section 1: Activation Functions & Local Derivatives */}
                <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <h4 className="text-sm font-semibold text-slate-200 font-mono flex items-center space-x-2">
                      <Activity className="w-4 h-4 text-fuchsia-400" />
                      <span>1. Non-linear Aktivasyonlar: ReLU vs GELU vs Softmax</span>
                    </h4>

                    <div className="flex items-center space-x-2">
                      <input
                        id="activation-input-str"
                        type="text"
                        value={activationInputStr}
                        onChange={(e) => setActivationInputStr(e.target.value)}
                        placeholder="-2, -1, 0, 1, 2"
                        className="w-64 bg-slate-900 border border-slate-700 rounded-xl px-3 py-1.5 text-xs text-slate-100 font-mono focus:outline-none focus:border-fuchsia-500"
                      />
                      <button
                        id="btn-run-activations"
                        onClick={() => runActivationsSim()}
                        disabled={activationLoading}
                        className="px-3 py-1.5 rounded-xl bg-fuchsia-600 hover:bg-fuchsia-500 text-white font-medium text-xs font-mono transition-all"
                      >
                        Hesapla
                      </button>
                    </div>
                  </div>

                  {activationResult && (
                    <>
                      <div className="overflow-x-auto">
                        <table className="w-full text-left text-xs font-mono">
                          <thead>
                            <tr className="border-b border-slate-800 text-slate-400">
                              <th className="py-2 px-3">Giriş (x)</th>
                              <th className="py-2 px-3 text-cyan-300">ReLU(x)</th>
                              <th className="py-2 px-3 text-cyan-400">ReLU Türevi</th>
                              <th className="py-2 px-3 text-fuchsia-300">GELU(x)</th>
                              <th className="py-2 px-3 text-fuchsia-400">GELU Türevi</th>
                              <th className="py-2 px-3 text-amber-300 text-right">Softmax(x) (∑=1.0)</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-800/60">
                            {activationResult.data_points.map((pt: any, pIdx: number) => (
                              <tr key={pIdx} className="hover:bg-slate-900/40">
                                <td className="py-2.5 px-3 font-bold text-slate-200">
                                  {pt.x}
                                </td>
                                <td className="py-2.5 px-3 text-cyan-300">
                                  {pt.relu}
                                </td>
                                <td className="py-2.5 px-3 text-slate-400">
                                  <span className={`px-1.5 py-0.5 rounded text-[10px] ${pt.relu_derivative === 1.0 ? 'bg-emerald-950 text-emerald-300' : 'bg-rose-950 text-rose-300'}`}>
                                    {pt.relu_derivative}
                                  </span>
                                </td>
                                <td className="py-2.5 px-3 text-fuchsia-300 font-bold">
                                  {pt.gelu}
                                </td>
                                <td className="py-2.5 px-3 text-slate-400">
                                  <span className="px-1.5 py-0.5 rounded text-[10px] bg-fuchsia-950/60 text-fuchsia-300">
                                    {pt.gelu_derivative}
                                  </span>
                                </td>
                                <td className="py-2.5 px-3 text-right text-amber-300 font-bold">
                                  {(pt.softmax * 100).toFixed(1)}% ({pt.softmax})
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>

                      <div className="p-3.5 rounded-xl bg-slate-900/80 border border-slate-800 text-xs text-slate-300">
                        <strong className="text-fuchsia-300">Transformer Modelleri Neden GELU Kullanır? </strong>
                        ReLU fonksiyonu $x &lt; 0$ için gradyanı tamamen sıfırlar (&quot;Dying ReLU&quot; problemi). GELU (Gaussian Error Linear Unit) ise $x &lt; 0$ bölgesinde küçük negatif değerler üreterek ve sürekli türeve sahip olarak gradyan akışını canlı tutar.
                      </div>
                    </>
                  )}
                </div>

                {/* Section 2: Linear Layer Forward / Backward & SGD Update */}
                <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                  <h4 className="text-sm font-semibold text-slate-200 font-mono flex items-center space-x-2">
                    <Sliders className="w-4 h-4 text-violet-400" />
                    <span>2. Linear Katman Analitik Forward / Backward Pass & SGD Güncellemesi</span>
                  </h4>

                  <div className="grid grid-cols-1 sm:grid-cols-4 gap-3">
                    <div>
                      <label className="text-xs text-slate-400 block mb-1 font-mono">Giriş Vektörü x:</label>
                      <input
                        type="text"
                        value={linearInputStr}
                        onChange={(e) => setLinearInputStr(e.target.value)}
                        placeholder="1.0, 2.0"
                        className="w-full bg-slate-900 border border-slate-700 rounded-xl px-3 py-1.5 text-xs font-mono text-slate-100"
                      />
                    </div>
                    <div>
                      <label className="text-xs text-slate-400 block mb-1 font-mono">Hedef Vektörü y_true:</label>
                      <input
                        type="text"
                        value={linearTargetStr}
                        onChange={(e) => setLinearTargetStr(e.target.value)}
                        placeholder="3.0"
                        className="w-full bg-slate-900 border border-slate-700 rounded-xl px-3 py-1.5 text-xs font-mono text-slate-100"
                      />
                    </div>
                    <div>
                      <label className="text-xs text-slate-400 block mb-1 font-mono">Öğrenme Oranı (η):</label>
                      <input
                        type="number"
                        step="0.01"
                        value={linearLr}
                        onChange={(e) => setLinearLr(parseFloat(e.target.value) || 0.05)}
                        className="w-full bg-slate-900 border border-slate-700 rounded-xl px-3 py-1.5 text-xs font-mono text-slate-100"
                      />
                    </div>
                    <div className="flex items-end">
                      <button
                        id="btn-run-linear-fwd-bwd"
                        onClick={() => runLinearFwdBwd()}
                        disabled={linearLoading}
                        className="w-full py-2 rounded-xl bg-violet-600 hover:bg-violet-500 text-white font-medium text-xs font-mono transition-all shadow-md shadow-violet-600/30"
                      >
                        {linearLoading ? 'Hesaplanıyor...' : 'Forward & Backward Çalıştır'}
                      </button>
                    </div>
                  </div>

                  {linearResult && (
                    <div className="grid grid-cols-1 md:grid-cols-4 gap-4 pt-2">
                      <div className="glass-panel p-3.5 rounded-xl border border-slate-800 bg-slate-900/60 space-y-1">
                        <span className="text-[11px] text-slate-400 block font-mono">1. FORWARD TAHMİN (Y)</span>
                        <span className="text-lg font-bold font-mono text-violet-300">
                          {linearResult.predictions?.map((p: number) => p.toFixed(4)).join(', ')}
                        </span>
                        <span className="text-[10px] text-slate-500 block font-mono">
                          y = x · W^T + b
                        </span>
                      </div>

                      <div className="glass-panel p-3.5 rounded-xl border border-slate-800 bg-slate-900/60 space-y-1">
                        <span className="text-[11px] text-slate-400 block font-mono">2. MSE LOSS (KAYIP)</span>
                        <span className="text-lg font-bold font-mono text-rose-400">
                          {typeof linearResult.loss === 'number' ? linearResult.loss.toFixed(6) : linearResult.loss}
                        </span>
                        <span className="text-[10px] text-slate-500 block font-mono">
                          L = (y - y_true)^2
                        </span>
                      </div>

                      <div className="glass-panel p-3.5 rounded-xl border border-slate-800 bg-slate-900/60 space-y-1">
                        <span className="text-[11px] text-slate-400 block font-mono">3. AĞIRLIK GRADYANI (∂L/∂W)</span>
                        <span className="text-sm font-bold font-mono text-amber-300">
                          [{linearResult.weight_gradients?.[0]?.map((g: number) => g.toFixed(4)).join(', ')}]
                        </span>
                        <span className="text-[10px] text-slate-500 block font-mono">
                          Analitik Backward
                        </span>
                      </div>

                      <div className="glass-panel p-3.5 rounded-xl border border-slate-800 bg-slate-900/60 space-y-1">
                        <span className="text-[11px] text-slate-400 block font-mono">4. GÜNCELLENMİŞ W (SGD)</span>
                        <span className="text-sm font-bold font-mono text-emerald-300">
                          [{linearResult.updated_weights?.[0]?.map((w: number) => w.toFixed(4)).join(', ')}]
                        </span>
                        <span className="text-[10px] text-slate-500 block font-mono">
                          W_yeni = W - η·∇W
                        </span>
                      </div>
                    </div>
                  )}
                </div>

                {/* Section 3: Transformer Position-wise FFN Block */}
                <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div>
                      <h4 className="text-sm font-semibold text-slate-200 font-mono flex items-center space-x-2">
                        <Layers className="w-4 h-4 text-cyan-400" />
                        <span>3. Transformer Position-wise FFN Bloğu: d_model → 4×d_model → d_model</span>
                      </h4>
                      <p className="text-xs text-slate-400 mt-0.5">
                        Transformer mimarisinde Self-Attention katmanından çıkan her token vektörü bağımsız olarak 2-katmanlı FFN bloğuna beslenir.
                      </p>
                    </div>

                    <div className="flex items-center space-x-3">
                      <div className="flex items-center space-x-1.5 text-xs font-mono">
                        <span className="text-slate-400">d_model:</span>
                        <input
                          type="number"
                          value={ffnDModel}
                          onChange={(e) => setFfnDModel(parseInt(e.target.value) || 4)}
                          className="w-14 bg-slate-900 border border-slate-700 rounded-lg px-2 py-1 text-slate-100"
                        />
                      </div>
                      <div className="flex items-center space-x-1.5 text-xs font-mono">
                        <span className="text-slate-400">Tokens:</span>
                        <input
                          type="number"
                          value={ffnSeqLen}
                          onChange={(e) => setFfnSeqLen(parseInt(e.target.value) || 3)}
                          className="w-14 bg-slate-900 border border-slate-700 rounded-lg px-2 py-1 text-slate-100"
                        />
                      </div>
                      <button
                        id="btn-run-ffn"
                        onClick={() => runFfnSim()}
                        disabled={ffnLoading}
                        className="px-3 py-1.5 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white font-medium text-xs font-mono transition-all"
                      >
                        FFN Simüle Et
                      </button>
                    </div>
                  </div>

                  {ffnResult && (
                    <div className="space-y-4 pt-2">
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                        <div className="glass-panel p-3 rounded-xl border border-slate-800 bg-slate-900/60">
                          <span className="text-[10px] text-slate-400 block font-mono">GİRİŞ / ÇIKIŞ BOYUTU</span>
                          <span className="text-base font-bold font-mono text-cyan-300">
                            d_model = {ffnResult.d_model}
                          </span>
                        </div>
                        <div className="glass-panel p-3 rounded-xl border border-slate-800 bg-slate-900/60">
                          <span className="text-[10px] text-slate-400 block font-mono">ARA GENİŞLETME KATMANI</span>
                          <span className="text-base font-bold font-mono text-fuchsia-300">
                            4 × d_model = {ffnResult.d_ff}
                          </span>
                        </div>
                        <div className="glass-panel p-3 rounded-xl border border-slate-800 bg-slate-900/60">
                          <span className="text-[10px] text-slate-400 block font-mono">TOPLAM PARAMETRE SAYISI</span>
                          <span className="text-base font-bold font-mono text-amber-300">
                            {ffnResult.parameters?.total_params ?? ffnResult.total_parameters} Parametre
                          </span>
                        </div>
                        <div className="glass-panel p-3 rounded-xl border border-slate-800 bg-slate-900/60">
                          <span className="text-[10px] text-slate-400 block font-mono">İŞLENEN TOKEN SAYISI</span>
                          <span className="text-base font-bold font-mono text-emerald-300">
                            {ffnResult.sequence_length} Token
                          </span>
                        </div>
                      </div>

                      <div className="p-3.5 rounded-xl bg-slate-900/80 border border-slate-800 text-xs text-slate-300 space-y-1">
                        <span className="font-semibold text-cyan-300 block font-mono">Mimarinin Formülü:</span>
                        <code className="text-xs font-mono text-slate-200 block">
                          FFN(x) = max(0, x·W1 + b1)·W2 + b2 &nbsp;&nbsp;(Standart Transformer) / GELU(x·W1)·W2
                        </code>
                        <p className="mt-1 text-slate-400 leading-relaxed">
                          FFN bloğu, Attention katmanından gelen ilişkisel token bilgilerini zenginleştirmek için bilgi uzayını 4 katına genişletir (<code className="text-fuchsia-300 font-mono">d_ff = 4 × d_model</code>), GELU aktivasyonu uygular ve ardından tekrar orijinal model boyutuna (<code className="text-cyan-300 font-mono">d_model</code>) indirger.
                        </p>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
  );
}
