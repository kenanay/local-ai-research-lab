'use client';

import React from 'react';
import {
  Activity,
  Binary,
  Code2,
  Layers,
  Lightbulb,
  Play,
  RefreshCw,
  Table,
  Zap
} from 'lucide-react';

export function AttentionTab({ ctx }: { ctx: any }) {
  const {
    attnActiveStage,
    attnCausal,
    attnDK,
    attnDModel,
    attnPipelineData,
    attnPipelineLoading,
    attnSubTab,
    attnTemp,
    attnTokensInput,
    flashDModel,
    flashLoading,
    flashResult,
    flashSeqLen,
    mhaDModel,
    mhaLoading,
    mhaNumHeads,
    mhaResult,
    mhaSelectedHead,
    mhaTokensInput,
    runAttnPipeline,
    runFlashComparison,
    runMhaSim,
    selectedAttnCell,
    setAttnActiveStage,
    setAttnCausal,
    setAttnDK,
    setAttnDModel,
    setAttnSubTab,
    setAttnTokensInput,
    setFlashSeqLen,
    setMhaDModel,
    setMhaNumHeads,
    setMhaSelectedHead,
    setMhaTokensInput,
    setSelectedAttnCell,
    stages,
  } = ctx;

  return (
          <div className="space-y-6">
            {/* Faz 5 Sub-Tabs Header */}
            <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-3">
              <div className="flex items-center space-x-3">
                <button
                  id="tab-btn-attn-pipeline"
                  onClick={() => setAttnSubTab('pipeline')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-sm font-medium transition-all ${
                    attnSubTab === 'pipeline'
                      ? 'bg-amber-600 text-white shadow-lg shadow-amber-600/30'
                      : 'text-slate-400 hover:text-white hover:bg-slate-900'
                  }`}
                >
                  <Activity className="w-4 h-4" />
                  <span>1. 13-Aşamalı Attention Pipeline</span>
                </button>
                <button
                  id="tab-btn-attn-heatmap"
                  onClick={() => setAttnSubTab('heatmap')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-sm font-medium transition-all ${
                    attnSubTab === 'heatmap'
                      ? 'bg-amber-600 text-white shadow-lg shadow-amber-600/30'
                      : 'text-slate-400 hover:text-white hover:bg-slate-900'
                  }`}
                >
                  <Table className="w-4 h-4" />
                  <span>2. Attention Heatmap & Hücre Detayı</span>
                </button>
                <button
                  id="tab-btn-attn-mha"
                  onClick={() => setAttnSubTab('multihead')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-sm font-medium transition-all ${
                    attnSubTab === 'multihead'
                      ? 'bg-amber-600 text-white shadow-lg shadow-amber-600/30'
                      : 'text-slate-400 hover:text-white hover:bg-slate-900'
                  }`}
                >
                  <Layers className="w-4 h-4" />
                  <span>3. Multi-Head Attention (MHA)</span>
                </button>
                <button
                  id="tab-btn-attn-flash"
                  onClick={() => setAttnSubTab('flash')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-sm font-medium transition-all ${
                    attnSubTab === 'flash'
                      ? 'bg-amber-600 text-white shadow-lg shadow-amber-600/30'
                      : 'text-slate-400 hover:text-white hover:bg-slate-900'
                  }`}
                >
                  <Zap className="w-4 h-4" />
                  <span>4. FlashAttention vs VRAM</span>
                </button>
              </div>

              <div className="flex items-center space-x-2 text-xs font-mono text-slate-400 bg-slate-900/60 px-3 py-1.5 rounded-lg border border-slate-800">
                <span className="w-2 h-2 rounded-full bg-amber-400 animate-pulse" />
                <span>Faz 5: Attention Is All You Need Engine Aktif</span>
              </div>
            </div>

            {/* SUBTAB 1: 13-STAGE ATTENTION PIPELINE */}
            {attnSubTab === 'pipeline' && (
              <div className="space-y-6">
                {/* Explanation First Pedagogical Panel */}
                <div className="glass-panel p-5 rounded-2xl border border-amber-500/20 bg-gradient-to-r from-amber-950/20 via-slate-900/40 to-slate-900/30">
                  <div className="flex items-start space-x-3.5">
                    <div className="p-2.5 rounded-xl bg-amber-500/10 border border-amber-500/30 text-amber-400 shrink-0">
                      <Lightbulb className="w-5 h-5" />
                    </div>
                    <div className="space-y-1">
                      <h3 className="font-semibold text-amber-200 text-sm">
                        Scaled Dot-Product Attention Nasıl Çalışır? (Formülden Matrise 13 Aşama)
                      </h3>
                      <p className="text-xs text-slate-300 leading-relaxed">
                        Transformer mimarisi (Vaswani et al., 2017) dizilerdeki ilişkileri sıralı döngüler (RNN) olmadan, matris çarpımlarıyla tek seferde çözer.
                        Girdi matrisi X, öğrenilebilir W_q, W_k, W_v ağırlıklarıyla <strong>Query (Arama), Key (Anahtar) ve Value (Değer)</strong> uzaylarına izdüşürülür.
                        Q K^T dot product skorları, boyut büyüdükçe gradyanların yok olmasını engellemek için 1 / √d_k ile ölçeklenir, ardından oto-regresif modellerde geleceği gizlemek için Causal Mask (-∞) uygulanır ve Softmax ile olasılık dağılımına dönüştürülür.
                      </p>
                    </div>
                  </div>
                </div>

                {/* Pipeline Controls */}
                <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-4">
                    <div className="flex-1 min-w-[280px]">
                      <label className="text-xs text-slate-400 block mb-1.5 font-mono">Token Dizisi (Virgülle Ayrılmış):</label>
                      <input
                        id="attn-tokens-input"
                        type="text"
                        value={attnTokensInput}
                        onChange={(e) => setAttnTokensInput(e.target.value)}
                        placeholder="Örn: Kütahya, eğitim, okul, öğrenci"
                        className="w-full bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-sm text-slate-100 font-mono focus:outline-none focus:border-amber-500"
                      />
                    </div>

                    <div className="flex items-center space-x-3 text-xs font-mono">
                      <div>
                        <label className="text-slate-400 block mb-1">d_model:</label>
                        <select
                          value={attnDModel}
                          onChange={(e) => setAttnDModel(parseInt(e.target.value))}
                          className="bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-100"
                        >
                          <option value={4}>4</option>
                          <option value={8}>8</option>
                          <option value={16}>16</option>
                        </select>
                      </div>

                      <div>
                        <label className="text-slate-400 block mb-1">d_k (Head Dim):</label>
                        <select
                          value={attnDK}
                          onChange={(e) => setAttnDK(parseInt(e.target.value))}
                          className="bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-100"
                        >
                          <option value={4}>4</option>
                          <option value={8}>8</option>
                        </select>
                      </div>

                      <div>
                        <label className="text-slate-400 block mb-1">Causal Mask:</label>
                        <button
                          type="button"
                          onClick={() => setAttnCausal(!attnCausal)}
                          className={`px-3 py-1.5 rounded-lg border transition-all ${
                            attnCausal
                              ? 'bg-amber-600/30 text-amber-300 border-amber-500/50'
                              : 'bg-slate-800 text-slate-400 border-slate-700'
                          }`}
                        >
                          {attnCausal ? 'Açık (Oto-regresif)' : 'Kapalı (Çift Yönlü)'}
                        </button>
                      </div>

                      <div className="pt-4">
                        <button
                          id="btn-run-attn-pipeline"
                          onClick={() => runAttnPipeline()}
                          disabled={attnPipelineLoading}
                          className="px-4 py-2 rounded-xl bg-amber-600 hover:bg-amber-500 text-white font-medium text-xs font-mono transition-all shadow-lg shadow-amber-600/30 flex items-center space-x-1.5"
                        >
                          {attnPipelineLoading ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
                          <span>Pipeline'ı Çalıştır</span>
                        </button>
                      </div>
                    </div>
                  </div>

                  {/* Preset Buttons */}
                  <div className="flex flex-wrap items-center gap-2 pt-2 border-t border-slate-800/80 text-xs">
                    <span className="text-slate-500 text-[11px] font-mono">Örnek Cümleler:</span>
                    <button
                      type="button"
                      onClick={() => {
                        setAttnTokensInput('Kütahya, eğitim, okul, öğrenci');
                        runAttnPipeline('Kütahya, eğitim, okul, öğrenci', attnDModel, attnDK, attnCausal, attnTemp);
                      }}
                      className="px-2.5 py-1 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-800 text-slate-300 font-mono text-[11px]"
                    >
                      Kütahya eğitim okul öğrenci
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setAttnTokensInput('The, animal, cross, it, tired');
                        runAttnPipeline('The, animal, cross, it, tired', attnDModel, attnDK, attnCausal, attnTemp);
                      }}
                      className="px-2.5 py-1 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-800 text-slate-300 font-mono text-[11px]"
                    >
                      Winograd: animal cross it tired
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setAttnTokensInput('Yapay, zeka, modelleri, öğrenir');
                        runAttnPipeline('Yapay, zeka, modelleri, öğrenir', attnDModel, attnDK, attnCausal, attnTemp);
                      }}
                      className="px-2.5 py-1 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-800 text-slate-300 font-mono text-[11px]"
                    >
                      Yapay zeka modelleri öğrenir
                    </button>
                  </div>
                </div>

                {/* 8-Stage Interactive Carousel / Navigator */}
                {attnPipelineData && (
                  <div className="space-y-4">
                    {/* Stage Selector Pills */}
                    <div className="flex items-center space-x-2 overflow-x-auto pb-2">
                      {[
                        { key: '1_input_matrix_X', label: '1. Girdi X', shape: attnPipelineData.stages['1_input_matrix_X']?.shape },
                        { key: '2_weights', label: '2. Ağırlıklar W_q,k,v', shape: [attnPipelineData.d_model, attnPipelineData.d_k] },
                        { key: '3_projections', label: '3. Q, K, V', shape: [attnPipelineData.sequence_length, attnPipelineData.d_k] },
                        { key: '4_raw_scores', label: '4. Ham QKᵀ', shape: [attnPipelineData.sequence_length, attnPipelineData.sequence_length] },
                        { key: '5_scaled_scores', label: '5. Ölçekli Skorlar', shape: [attnPipelineData.sequence_length, attnPipelineData.sequence_length] },
                        { key: '6_mask', label: '6. Causal Mask', shape: [attnPipelineData.sequence_length, attnPipelineData.sequence_length] },
                        { key: '7_attention_weights', label: '7. Softmax A', shape: [attnPipelineData.sequence_length, attnPipelineData.sequence_length] },
                        { key: '8_output', label: '8. Çıkış O = AV', shape: [attnPipelineData.sequence_length, attnPipelineData.d_k] }
                      ].map((stg) => (
                        <button
                          key={stg.key}
                          type="button"
                          onClick={() => setAttnActiveStage(stg.key)}
                          className={`px-3 py-2 rounded-xl text-xs font-mono font-medium transition-all shrink-0 border ${
                            attnActiveStage === stg.key
                              ? 'bg-amber-500 text-slate-950 border-amber-400 shadow-md shadow-amber-500/20 font-bold'
                              : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200'
                          }`}
                        >
                          <div>{stg.label}</div>
                          <div className="text-[10px] opacity-80">[{stg.shape?.join('×')}]</div>
                        </button>
                      ))}
                    </div>

                    {/* Active Stage Data Display */}
                    <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4">
                      <div className="flex items-center justify-between">
                        <h4 className="text-xs font-semibold text-slate-200 font-mono flex items-center space-x-2">
                          <Binary className="w-4 h-4 text-amber-400" />
                          <span>Seçili Aşama Detayı: {attnActiveStage.replace(/_/g, ' ').toUpperCase()}</span>
                        </h4>
                        <span className="text-[11px] font-mono text-amber-400 bg-amber-500/10 px-2 py-0.5 rounded border border-amber-500/20">
                          Ölçekleme Katsayısı: 1 / √{attnPipelineData.d_k} = {1 / attnPipelineData.scale_factor}
                        </span>
                      </div>

                      {/* Display Matris Data */}
                      <div className="p-4 bg-slate-950 rounded-xl border border-slate-800 overflow-x-auto">
                        {attnActiveStage === '7_attention_weights' && (
                          <div className="space-y-3">
                            <span className="text-xs text-slate-400 font-mono block">
                              Softmax Dikkat Ağırlıkları Matrisi A [T × T] (Satır Toplamı = 1.0):
                            </span>
                            <table className="text-xs font-mono">
                              <thead>
                                <tr>
                                  <th className="p-2 text-slate-500">Q \ K</th>
                                  {attnPipelineData.tokens.map((tok: string, idx: number) => (
                                    <th key={idx} className="p-2 text-amber-300 text-center font-bold">
                                      {tok}
                                    </th>
                                  ))}
                                </tr>
                              </thead>
                              <tbody>
                                {attnPipelineData.stages['7_attention_weights']?.data?.map((row: number[], rIdx: number) => (
                                  <tr key={rIdx} className="border-t border-slate-800/60">
                                    <td className="p-2 font-bold text-slate-300">
                                      {attnPipelineData.tokens[rIdx]}
                                    </td>
                                    {row.map((val: number, cIdx: number) => (
                                      <td key={cIdx} className="p-2 text-center">
                                        <div
                                          className={`px-2.5 py-1.5 rounded-lg border font-mono font-bold ${
                                            val === 0.0
                                              ? 'bg-slate-900/60 border-slate-800 text-slate-600'
                                              : val > 0.4
                                              ? 'bg-amber-500/30 border-amber-400/50 text-amber-200'
                                              : 'bg-slate-900 border-slate-700 text-slate-300'
                                          }`}
                                        >
                                          {(val * 100).toFixed(1)}%
                                        </div>
                                      </td>
                                    ))}
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        )}

                        {attnActiveStage === '3_projections' && (
                          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                            {['Q', 'K', 'V'].map((projKey) => (
                              <div key={projKey} className="space-y-1.5">
                                <span className="text-xs font-bold text-amber-300 font-mono block">
                                  {projKey} Matrisi [{attnPipelineData.sequence_length} × {attnPipelineData.d_k}]:
                                </span>
                                <div className="space-y-1 text-xs font-mono text-slate-300">
                                  {attnPipelineData.stages['3_projections']?.[projKey]?.data?.map((row: number[], idx: number) => (
                                    <div key={idx} className="flex space-x-1.5">
                                      <span className="text-slate-500 w-16 truncate">{attnPipelineData.tokens[idx]}:</span>
                                      <span className="text-slate-300">[{row.map(v => v.toFixed(2)).join(', ')}]</span>
                                    </div>
                                  ))}
                                </div>
                              </div>
                            ))}
                          </div>
                        )}

                        {attnActiveStage !== '7_attention_weights' && attnActiveStage !== '3_projections' && (
                          <div className="space-y-2">
                            <span className="text-xs text-slate-400 font-mono block">
                              Tensör Verisi:
                            </span>
                            <pre className="text-xs font-mono text-slate-300 max-h-48 overflow-y-auto">
                              {JSON.stringify(attnPipelineData.stages[attnActiveStage]?.data || attnPipelineData.stages[attnActiveStage], null, 2)}
                            </pre>
                          </div>
                        )}
                      </div>

                      {/* Pedagogy Note */}
                      <div className="p-3.5 rounded-xl bg-slate-900/80 border border-slate-800 text-xs text-slate-300 space-y-1.5">
                        <strong className="text-amber-300 block font-mono">Pedagojik Not:</strong>
                        <p>{attnPipelineData.pedagogy?.why_scaling}</p>
                        <p className="text-slate-400">{attnPipelineData.pedagogy?.why_causal_mask}</p>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* SUBTAB 2: ATTENTION HEATMAP & CELL BREAKDOWN */}
            {attnSubTab === 'heatmap' && (
              <div className="space-y-6">
                <div className="glass-panel p-5 rounded-2xl border border-amber-500/20 bg-gradient-to-r from-amber-950/20 via-slate-900/40 to-slate-900/30">
                  <div className="flex items-start space-x-3.5">
                    <div className="p-2.5 rounded-xl bg-amber-500/10 border border-amber-500/30 text-amber-400 shrink-0">
                      <Table className="w-5 h-5" />
                    </div>
                    <div className="space-y-1">
                      <h3 className="font-semibold text-amber-200 text-sm">
                        İnteraktif 2D Attention Heatmap & Hücre Bazlı Formül İnceleme
                      </h3>
                      <p className="text-xs text-slate-300 leading-relaxed">
                        Aşağıdaki ızgarada her satır bir Query ($q_i$), her sütun ise bir Key ($k_j$) token'ını temsil eder.
                        Hücrelerdeki renk yoğunluğu Softmax dikkat ağırlığını gösterir.
                        İstediğiniz hücreye tıklayarak o token çifti arasındaki noktasal çarpımı, varyans ölçeklemesini ve hesaplama formülünü inceleyebilirsiniz.
                      </p>
                    </div>
                  </div>
                </div>

                {attnPipelineData && (
                  <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                    {/* Left 2 Cols: The Heatmap Matrix */}
                    <div className="lg:col-span-2 glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                      <div className="flex items-center justify-between">
                        <h4 className="text-sm font-semibold text-slate-200 font-mono">
                          Attention Heatmap (Hücreye Tıkla):
                        </h4>
                        <div className="flex items-center space-x-2 text-[10px] font-mono text-slate-400">
                          <span className="w-3 h-3 rounded bg-slate-900 border border-slate-800" />
                          <span>0%</span>
                          <span className="w-3 h-3 rounded bg-amber-500/40 border border-amber-500" />
                          <span>50%</span>
                          <span className="w-3 h-3 rounded bg-amber-500 text-slate-950" />
                          <span>100%</span>
                        </div>
                      </div>

                      <div className="overflow-x-auto p-3 bg-slate-950 rounded-xl border border-slate-800">
                        <table className="text-xs font-mono">
                          <thead>
                            <tr>
                              <th className="p-2 text-slate-500 text-left">Query (Arayan) \ Key</th>
                              {attnPipelineData.tokens.map((tok: string, idx: number) => (
                                <th key={idx} className="p-2 text-center text-amber-300 font-bold min-w-[70px]">
                                  {tok}
                                </th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            {attnPipelineData.stages['7_attention_weights']?.data?.map((row: number[], rIdx: number) => (
                              <tr key={rIdx} className="border-t border-slate-800/60">
                                <td className="p-2.5 font-bold text-slate-200">
                                  {attnPipelineData.tokens[rIdx]}
                                </td>
                                {row.map((val: number, cIdx: number) => {
                                  const isSelected = selectedAttnCell?.row === rIdx && selectedAttnCell?.col === cIdx;
                                  const isMasked = attnPipelineData.causal && cIdx > rIdx;

                                  // Background intensity
                                  const bgClass = isMasked
                                    ? 'bg-slate-950/80 border-slate-800 text-slate-600'
                                    : val > 0.6
                                    ? 'bg-amber-500 text-slate-950 border-amber-400 font-bold'
                                    : val > 0.3
                                    ? 'bg-amber-500/40 text-amber-200 border-amber-500/50 font-bold'
                                    : 'bg-slate-900 text-slate-300 border-slate-800';

                                  return (
                                    <td key={cIdx} className="p-1.5 text-center">
                                      <button
                                        type="button"
                                        onClick={() => setSelectedAttnCell({ row: rIdx, col: cIdx })}
                                        className={`w-full py-2 px-1 rounded-lg border transition-all text-xs font-mono ${bgClass} ${
                                          isSelected ? 'ring-2 ring-amber-400 scale-105 shadow-lg shadow-amber-500/30' : ''
                                        }`}
                                      >
                                        {isMasked ? '🔒 0.0%' : `${(val * 100).toFixed(1)}%`}
                                      </button>
                                    </td>
                                  );
                                })}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>

                    {/* Right Col: Selected Cell Calculation Formula */}
                    <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4">
                      <h4 className="text-sm font-semibold text-slate-200 font-mono flex items-center space-x-2">
                        <Code2 className="w-4 h-4 text-amber-400" />
                        <span>Hücre Formül Dökümü</span>
                      </h4>

                      {selectedAttnCell && (
                        <div className="space-y-3">
                          <div className="p-3 rounded-xl bg-slate-900 border border-slate-800 font-mono text-xs text-slate-300 space-y-1">
                            <span className="text-amber-300 font-bold block">
                              A[{selectedAttnCell.row}][{selectedAttnCell.col}] : Token[{selectedAttnCell.row}] ('{attnPipelineData.tokens[selectedAttnCell.row]}') → Token[{selectedAttnCell.col}] ('{attnPipelineData.tokens[selectedAttnCell.col]}')
                            </span>
                            <span className="text-slate-400 block text-[11px]">
                              Dikkat Ağırlığı: {(attnPipelineData.stages['7_attention_weights']?.data?.[selectedAttnCell.row]?.[selectedAttnCell.col] * 100 || 0).toFixed(2)}%
                            </span>
                          </div>

                          <div className="p-3 bg-slate-950 rounded-xl border border-slate-800 font-mono text-xs text-slate-200 whitespace-pre-line leading-relaxed">
                            {(() => {
                              const cell = attnPipelineData.cell_details?.find(
                                (c: any) => c.row === selectedAttnCell.row && c.col === selectedAttnCell.col
                              );
                              return cell ? cell.formula : 'Hesaplama detayı bulunamadı.';
                            })()}
                          </div>

                          <div className="p-3 rounded-xl bg-slate-900/60 border border-slate-800 text-xs text-slate-400 space-y-1">
                            <span className="font-semibold text-slate-300 block font-mono">Semantik Anlamı:</span>
                            <p>
                              Bu satırdaki token diğer tüm token'larla anahtar-değer eşleşmesi yapar.
                              Yüksek dikkat ağırlığı, modelin bu iki token arasındaki bağlamı sonraki katmanlara güçlü biçimde aktaracağını gösterir.
                            </p>
                          </div>
                        </div>
                      )}
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* SUBTAB 3: MULTI-HEAD ATTENTION (MHA) */}
            {attnSubTab === 'multihead' && (
              <div className="space-y-6">
                <div className="glass-panel p-5 rounded-2xl border border-indigo-500/20 bg-gradient-to-r from-indigo-950/20 via-slate-900/40 to-slate-900/30">
                  <div className="flex items-start space-x-3.5">
                    <div className="p-2.5 rounded-xl bg-indigo-500/10 border border-indigo-500/30 text-indigo-400 shrink-0">
                      <Layers className="w-5 h-5" />
                    </div>
                    <div className="space-y-1">
                      <h3 className="font-semibold text-indigo-200 text-sm">
                        Multi-Head Attention (MHA): Çoklu Kafa Bölümlendirmesi ve Concat Projeksiyonu
                      </h3>
                      <p className="text-xs text-slate-300 leading-relaxed">
                        Tek bir dikkat kafası (Single-Head) tüm token ilişkilerini tek bir ortalama dağılıma sıkıştırmak zorundadır.
                        MHA mimarisinde d_model boyutu h adet kafaya bölünür (d_k = d_model / h).
                        Her kafa bağımsız bir dikkat haritası öğrenir: Biri sözdizimsel ardışıklığa, diğeri özne-yüklem bağıntısına odaklanır.
                        Sonunda tüm kafa çıktıları yatayda birleştirilir (Concat) ve W_O projeksiyon matrisiyle orijinal model boyutuna dönüştürülür.
                      </p>
                    </div>
                  </div>
                </div>

                {/* MHA Controls */}
                <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-4">
                    <div className="flex-1 min-w-[280px]">
                      <label className="text-xs text-slate-400 block mb-1.5 font-mono">Token Dizisi:</label>
                      <input
                        type="text"
                        value={mhaTokensInput}
                        onChange={(e) => setMhaTokensInput(e.target.value)}
                        placeholder="Örn: Kütahya, eğitim, okul, öğrenci"
                        className="w-full bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-sm text-slate-100 font-mono focus:outline-none focus:border-indigo-500"
                      />
                    </div>

                    <div className="flex items-center space-x-3 text-xs font-mono">
                      <div>
                        <label className="text-slate-400 block mb-1">d_model:</label>
                        <select
                          value={mhaDModel}
                          onChange={(e) => setMhaDModel(parseInt(e.target.value))}
                          className="bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-100"
                        >
                          <option value={8}>8</option>
                          <option value={16}>16</option>
                        </select>
                      </div>

                      <div>
                        <label className="text-slate-400 block mb-1">Baş Sayısı (Heads):</label>
                        <select
                          value={mhaNumHeads}
                          onChange={(e) => setMhaNumHeads(parseInt(e.target.value))}
                          className="bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-100"
                        >
                          <option value={1}>1 Head (Single)</option>
                          <option value={2}>2 Heads</option>
                          <option value={4}>4 Heads</option>
                        </select>
                      </div>

                      <div className="pt-4">
                        <button
                          id="btn-run-mha-sim"
                          onClick={() => runMhaSim()}
                          disabled={mhaLoading}
                          className="px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white font-medium text-xs font-mono transition-all shadow-lg shadow-indigo-600/30 flex items-center space-x-1.5"
                        >
                          {mhaLoading ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <Layers className="w-3.5 h-3.5" />}
                          <span>MHA Simüle Et</span>
                        </button>
                      </div>
                    </div>
                  </div>
                </div>

                {/* MHA Outputs */}
                {mhaResult && (
                  <div className="space-y-6">
                    {/* Head Selector Tabs */}
                    <div className="flex items-center space-x-3">
                      {mhaResult.heads?.map((hData: any, idx: number) => (
                        <button
                          key={idx}
                          type="button"
                          onClick={() => setMhaSelectedHead(idx)}
                          className={`px-4 py-2 rounded-xl text-xs font-mono transition-all border ${
                            mhaSelectedHead === idx
                              ? 'bg-indigo-600 text-white border-indigo-500 font-bold shadow-md shadow-indigo-600/30'
                              : 'bg-slate-900 text-slate-400 border-slate-800 hover:text-slate-200'
                          }`}
                        >
                          {hData.name} ({hData.role_hypothesis})
                        </button>
                      ))}
                    </div>

                    {/* Selected Head Matrix & Stats */}
                    {mhaResult.heads?.[mhaSelectedHead] && (
                      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                        {/* Left: Heatmap for this Head */}
                        <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-3">
                          <div className="flex items-center justify-between">
                            <span className="text-xs font-bold text-indigo-300 font-mono">
                              {mhaResult.heads[mhaSelectedHead].name} Attention Matrisi [T × T]:
                            </span>
                            <span className="text-[11px] font-mono text-slate-400">
                              d_k = {mhaResult.heads[mhaSelectedHead].d_k}
                            </span>
                          </div>

                          <div className="overflow-x-auto p-3 bg-slate-950 rounded-xl border border-slate-800">
                            <table className="text-xs font-mono w-full text-center">
                              <thead>
                                <tr>
                                  <th className="p-1.5 text-left text-slate-500">Q \ K</th>
                                  {mhaResult.tokens?.map((tok: string, idx: number) => (
                                    <th key={idx} className="p-1.5 text-indigo-300 font-bold">
                                      {tok}
                                    </th>
                                  ))}
                                </tr>
                              </thead>
                              <tbody>
                                {mhaResult.heads[mhaSelectedHead].attention_matrix?.map((row: number[], rIdx: number) => (
                                  <tr key={rIdx} className="border-t border-slate-800/60">
                                    <td className="p-2 text-left font-bold text-slate-300">
                                      {mhaResult.tokens[rIdx]}
                                    </td>
                                    {row.map((val: number, cIdx: number) => (
                                      <td key={cIdx} className="p-2">
                                        <div
                                          className={`py-1 rounded font-bold ${
                                            val === 0.0
                                              ? 'bg-slate-900/60 text-slate-600'
                                              : val > 0.4
                                              ? 'bg-indigo-500/40 text-indigo-200 border border-indigo-400/50'
                                              : 'bg-slate-900 text-slate-300'
                                          }`}
                                        >
                                          {(val * 100).toFixed(1)}%
                                        </div>
                                      </td>
                                    ))}
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        </div>

                        {/* Right: Concat & Projection Flow */}
                        <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4">
                          <span className="text-xs font-bold text-slate-200 font-mono block">
                            MHA Birleştirme (Concat) ve W_O Çıkış Projeksiyonu:
                          </span>

                          <div className="grid grid-cols-2 gap-3 text-xs font-mono">
                            <div className="p-3 bg-slate-950 rounded-xl border border-slate-800">
                              <span className="text-slate-400 block text-[10px]">CONCAT ŞEKLİ</span>
                              <span className="text-base font-bold text-indigo-300">
                                [{mhaResult.concat_shape?.join(' × ')}]
                              </span>
                            </div>
                            <div className="p-3 bg-slate-950 rounded-xl border border-slate-800">
                              <span className="text-slate-400 block text-[10px]">W_O PROJEKSİYONU</span>
                              <span className="text-base font-bold text-cyan-300">
                                [{mhaResult.W_o_shape?.join(' × ')}]
                              </span>
                            </div>
                            <div className="p-3 bg-slate-950 rounded-xl border border-slate-800">
                              <span className="text-slate-400 block text-[10px]">TOPLAM PARAMETRE</span>
                              <span className="text-base font-bold text-amber-300">
                                {mhaResult.total_parameters} Parametre
                              </span>
                            </div>
                            <div className="p-3 bg-slate-950 rounded-xl border border-slate-800">
                              <span className="text-slate-400 block text-[10px]">KAFA SAYISI</span>
                              <span className="text-base font-bold text-emerald-300">
                                {mhaResult.num_heads} Heads (d_k={mhaResult.d_k})
                              </span>
                            </div>
                          </div>

                          <div className="p-3.5 rounded-xl bg-slate-900/80 border border-slate-800 text-xs text-slate-300 space-y-1">
                            <strong className="text-indigo-300 block font-mono">Concat Mantığı:</strong>
                            <p>{mhaResult.pedagogy?.concat_logic}</p>
                            <p className="text-slate-400 text-[11px] mt-1">{mhaResult.pedagogy?.why_multi_head}</p>
                          </div>
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

            {/* SUBTAB 4: FLASHATTENTION VS VRAM */}
            {attnSubTab === 'flash' && (
              <div className="space-y-6">
                <div className="glass-panel p-5 rounded-2xl border border-teal-500/20 bg-gradient-to-r from-teal-950/20 via-slate-900/40 to-slate-900/30">
                  <div className="flex items-start space-x-3.5">
                    <div className="p-2.5 rounded-xl bg-teal-500/10 border border-teal-500/30 text-teal-400 shrink-0">
                      <Zap className="w-5 h-5" />
                    </div>
                    <div className="space-y-1">
                      <h3 className="font-semibold text-teal-200 text-sm">
                        FlashAttention vs Standart Attention Donanım ve Bellek Analizi
                      </h3>
                      <p className="text-xs text-slate-300 leading-relaxed">
                        Transformer modellerinde bağlam uzunluğu (context length T) büyüdükçe dikkat matrisi T × T boyutunda büyür (O(T²)).
                        Standart attention bu devasa matrisi GPU&apos;nun ana belleğine (HBM / VRAM) yazıp okumak zorunda kalır ve <strong>bellek bant genişliği darboğazına (Memory-bound)</strong> takılır.
                        FlashAttention (Tri Dao et al.), <strong>Tiling (Bloklu Hesaplama)</strong> ve <strong>Online Softmax</strong> tekniklerini kullanarak T × T matrisini HBM&apos;e hiç yazmaz, hesaplamayı GPU&apos;nun ultra hızlı on-chip SRAM çekirdeklerinde tamamlar.
                      </p>
                    </div>
                  </div>
                </div>

                {/* Context Length Controls */}
                <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-4">
                    <div>
                      <label className="text-xs text-slate-400 block mb-1.5 font-mono">Dizi Uzunluğu (Context Length):</label>
                      <div className="flex flex-wrap gap-2 text-xs font-mono">
                        {[512, 1024, 2048, 4096, 8192, 16384, 32768].map((len) => (
                          <button
                            key={len}
                            type="button"
                            onClick={() => { setFlashSeqLen(len); runFlashComparison(len, flashDModel); }}
                            className={`px-3 py-1.5 rounded-lg border transition-all ${
                              flashSeqLen === len
                                ? 'bg-teal-600 text-white border-teal-500 font-bold shadow-md shadow-teal-600/30'
                                : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200'
                            }`}
                          >
                            {len >= 1024 ? `${len / 1024}k` : len}
                          </button>
                        ))}
                      </div>
                    </div>

                    <button
                      id="btn-run-flash-compare"
                      onClick={() => runFlashComparison()}
                      disabled={flashLoading}
                      className="px-4 py-2 rounded-xl bg-teal-600 hover:bg-teal-500 text-white font-medium text-xs font-mono transition-all shadow-lg shadow-teal-600/30 flex items-center space-x-1.5"
                    >
                      {flashLoading ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <Zap className="w-3.5 h-3.5" />}
                      <span>Bellek Karşılaştırmasını Güncelle</span>
                    </button>
                  </div>
                </div>

                {/* Comparison Output Cards */}
                {flashResult && (
                  <div className="space-y-6">
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                      {/* Standard Attention Card */}
                      <div className="glass-panel p-5 rounded-2xl border border-rose-500/30 bg-rose-950/20 space-y-3">
                        <div className="flex items-center justify-between">
                          <span className="text-sm font-bold text-rose-300 font-mono">STANDART ATTENTION</span>
                          <span className="text-[10px] px-2 py-0.5 rounded bg-rose-500/20 text-rose-300 font-mono">
                            O(T²) VRAM
                          </span>
                        </div>
                        <div className="space-y-1">
                          <span className="text-3xl font-bold font-mono text-rose-200">
                            {flashResult.standard_attention?.hbm_memory_mb} MB
                          </span>
                          <span className="text-xs text-rose-400/80 block font-mono">
                            Tek Katman İçin HBM / VRAM Bellek Tüketimi
                          </span>
                        </div>
                        <div className="text-xs text-slate-300 space-y-1 pt-2 border-t border-rose-900/40">
                          <div><strong>Darboğaz:</strong> {flashResult.standard_attention?.bottleneck}</div>
                          <div><strong>HBM I/O Karmaşıklığı:</strong> {flashResult.standard_attention?.hbm_io_complexity}</div>
                          <p className="text-slate-400 text-[11px] mt-1">
                            Her katmanda {flashResult.sequence_length}×{flashResult.sequence_length} boyutunda devasa dikkat matrisini VRAM'e yazar ve geri okur.
                          </p>
                        </div>
                      </div>

                      {/* FlashAttention Card */}
                      <div className="glass-panel p-5 rounded-2xl border border-teal-500/40 bg-teal-950/20 space-y-3">
                        <div className="flex items-center justify-between">
                          <span className="text-sm font-bold text-teal-300 font-mono">FLASHATTENTION (DAO ET AL.)</span>
                          <span className="text-[10px] px-2 py-0.5 rounded bg-teal-500/20 text-teal-300 font-mono">
                            O(T) SRAM Tiling
                          </span>
                        </div>
                        <div className="space-y-1">
                          <span className="text-3xl font-bold font-mono text-teal-300">
                            0.0 MB
                          </span>
                          <span className="text-xs text-teal-400/80 block font-mono">
                            VRAM Yazma / Okuma Tüketimi (Sıfır HBM Ayak İzi)
                          </span>
                        </div>
                        <div className="text-xs text-slate-300 space-y-1 pt-2 border-t border-teal-900/40">
                          <div><strong>Hızlanma:</strong> <strong className="text-teal-300">{flashResult.flash_attention?.speedup_typical}</strong></div>
                          <div><strong>Teknik:</strong> {flashResult.flash_attention?.technique}</div>
                          <div><strong>SRAM Blok Boyutu:</strong> ~{flashResult.flash_attention?.on_chip_sram_kb} KB on-chip cache</div>
                          <p className="text-slate-400 text-[11px] mt-1">
                            Dikkat matrisini VRAM'e yazmaz; blok blok hesaplayıp akümüle ederek bellek gecikmesini sıfırlar.
                          </p>
                        </div>
                      </div>
                    </div>

                    <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800 text-xs text-slate-300">
                      <strong className="text-teal-300 block font-mono mb-1">Özet ve Mühendislik İçgörüsü:</strong>
                      <p className="leading-relaxed">{flashResult.summary}</p>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
  );
}
