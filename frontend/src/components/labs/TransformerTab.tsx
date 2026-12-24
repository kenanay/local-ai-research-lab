'use client';

import React from 'react';
import {
  Compass,
  Cpu,
  Database,
  Gauge,
  Lightbulb,
  Network,
  Play,
  RefreshCw,
  Sliders,
  Zap
} from 'lucide-react';

export function TransformerTab({ ctx }: { ctx: any }) {
  const {
    applySizerPreset,
    ropeData,
    runModelSizing,
    runNormComparison,
    runTransformerSim,
    setSizerDModel,
    setSizerLayers,
    setSizerSeqLen,
    setSizerVocab,
    setTfActivation,
    setTfActiveStep,
    setTfDFF,
    setTfDModel,
    setTfNormLayers,
    setTfNormType,
    setTfNumHeads,
    setTfSubTab,
    setTfTokensInput,
    sizerDModel,
    sizerData,
    sizerLayers,
    sizerLoading,
    sizerPreset,
    sizerSeqLen,
    sizerVocab,
    tfActivation,
    tfActiveStep,
    tfBlockData,
    tfBlockLoading,
    tfDFF,
    tfDModel,
    tfNormCompareData,
    tfNormDModel,
    tfNormLayers,
    tfNormLoading,
    tfNormType,
    tfNumHeads,
    tfSubTab,
    tfTokensInput,
  } = ctx;

  return (
          <div className="space-y-6">
            {/* Top Sub-navigation */}
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-800 pb-3">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  id="tab-btn-tf-pipeline"
                  onClick={() => setTfSubTab('pipeline')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-sm font-medium transition-all ${
                    tfSubTab === 'pipeline'
                      ? 'bg-emerald-600 text-white shadow-lg shadow-emerald-600/30'
                      : 'text-slate-400 hover:text-white hover:bg-slate-900'
                  }`}
                >
                  <Cpu className="w-4 h-4" />
                  <span>1. Transformer Blok Akışı</span>
                </button>
                <button
                  id="tab-btn-tf-prenorm"
                  onClick={() => setTfSubTab('pre_vs_post')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-sm font-medium transition-all ${
                    tfSubTab === 'pre_vs_post'
                      ? 'bg-emerald-600 text-white shadow-lg shadow-emerald-600/30'
                      : 'text-slate-400 hover:text-white hover:bg-slate-900'
                  }`}
                >
                  <Sliders className="w-4 h-4" />
                  <span>2. Pre-LN vs Post-LN vs RMSNorm</span>
                </button>
                <button
                  id="tab-btn-tf-ffn"
                  onClick={() => setTfSubTab('ffn_deep')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-sm font-medium transition-all ${
                    tfSubTab === 'ffn_deep'
                      ? 'bg-emerald-600 text-white shadow-lg shadow-emerald-600/30'
                      : 'text-slate-400 hover:text-white hover:bg-slate-900'
                  }`}
                >
                  <Zap className="w-4 h-4" />
                  <span>3. FFN & RoPE Derinliği</span>
                </button>
                <button
                  id="tab-btn-tf-sizer"
                  onClick={() => setTfSubTab('architecture_sizer')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-sm font-medium transition-all ${
                    tfSubTab === 'architecture_sizer'
                      ? 'bg-emerald-600 text-white shadow-lg shadow-emerald-600/30'
                      : 'text-slate-400 hover:text-white hover:bg-slate-900'
                  }`}
                >
                  <Gauge className="w-4 h-4" />
                  <span>4. Model Sizer & VRAM</span>
                </button>
              </div>

              <div className="flex items-center space-x-2 text-xs font-mono text-slate-400 bg-slate-900/60 px-3 py-1.5 rounded-lg border border-slate-800">
                <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
                <span>Faz 6: Deep Transformer Block Engine Aktif</span>
              </div>
            </div>

            {/* SUBTAB 1: TRANSFORMER BLOCK PIPELINE */}
            {tfSubTab === 'pipeline' && (
              <div className="space-y-6">
                {/* Pedagogical Header Panel */}
                <div className="glass-panel p-5 rounded-2xl border border-emerald-500/20 bg-gradient-to-r from-emerald-950/20 via-slate-900/40 to-slate-900/30">
                  <div className="flex items-start space-x-3.5">
                    <div className="p-2.5 rounded-xl bg-emerald-500/10 border border-emerald-500/30 text-emerald-400 shrink-0">
                      <Lightbulb className="w-5 h-5" />
                    </div>
                    <div className="space-y-1">
                      <h3 className="font-semibold text-emerald-200 text-sm">
                        Transformer Bloğu Nasıl Çalışır? (Katman Akışı ve Artık Bağlantılar)
                      </h3>
                      <p className="text-xs text-slate-300 leading-relaxed">
                        Bir Transformer bloğu (Vaswani et al., 2017 &amp; GPT-2), iki temel alt katmandan oluşur: <strong>Multi-Head Attention (MHA)</strong> ve <strong>Feed-Forward Network (FFN)</strong>.
                        MHA token&apos;lar arası iletişimi sağlarken, FFN her token&apos;ın kendi iç bilgisini zenginleştirir.
                        Her alt katmanın etrafındaki <strong>Residual Connection (Artık Bağlantı)</strong>, gradyanların yüzlerce katman boyunca sönümlenmeden doğrudan ilk katmanlara akabilmesi için bir &quot;gradyan otoyolu&quot; oluşturur.
                      </p>
                    </div>
                  </div>
                </div>

                {/* Block Controls */}
                <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-4">
                    <div className="flex-1 min-w-[280px]">
                      <label className="text-xs text-slate-400 block mb-1.5 font-mono">Token Dizisi:</label>
                      <input
                        id="tf-tokens-input"
                        type="text"
                        value={tfTokensInput}
                        onChange={(e) => setTfTokensInput(e.target.value)}
                        placeholder="Örn: Yapay, zeka, modelleri, öğrenir"
                        className="w-full bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-sm text-slate-100 font-mono focus:outline-none focus:border-emerald-500"
                      />
                    </div>

                    <div className="flex flex-wrap items-center gap-3 text-xs font-mono">
                      <div>
                        <label className="text-slate-400 block mb-1">d_model:</label>
                        <select
                          value={tfDModel}
                          onChange={(e) => setTfDModel(parseInt(e.target.value))}
                          className="bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-100"
                        >
                          <option value={4}>4</option>
                          <option value={8}>8</option>
                          <option value={16}>16</option>
                        </select>
                      </div>

                      <div>
                        <label className="text-slate-400 block mb-1">Kafa Sayısı (h):</label>
                        <select
                          value={tfNumHeads}
                          onChange={(e) => setTfNumHeads(parseInt(e.target.value))}
                          className="bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-100"
                        >
                          <option value={1}>1 Head</option>
                          <option value={2}>2 Heads</option>
                          <option value={4}>4 Heads</option>
                        </select>
                      </div>

                      <div>
                        <label className="text-slate-400 block mb-1">d_ff (FFN Dim):</label>
                        <select
                          value={tfDFF}
                          onChange={(e) => setTfDFF(parseInt(e.target.value))}
                          className="bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-100"
                        >
                          <option value={16}>16 (2x)</option>
                          <option value={32}>32 (4x)</option>
                          <option value={64}>64 (8x)</option>
                        </select>
                      </div>

                      <div>
                        <label className="text-slate-400 block mb-1">Normalizasyon:</label>
                        <select
                          value={tfNormType}
                          onChange={(e) => setTfNormType(e.target.value)}
                          className="bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-100"
                        >
                          <option value="pre_ln">Pre-LN (Modern GPT)</option>
                          <option value="post_ln">Post-LN (Vaswani 2017)</option>
                          <option value="rmsnorm">RMSNorm (LLaMA-3)</option>
                        </select>
                      </div>

                      <div>
                        <label className="text-slate-400 block mb-1">Aktivasyon:</label>
                        <select
                          value={tfActivation}
                          onChange={(e) => setTfActivation(e.target.value)}
                          className="bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-100"
                        >
                          <option value="gelu">GELU</option>
                          <option value="relu">ReLU</option>
                        </select>
                      </div>

                      <button
                        id="btn-run-tf-sim"
                        onClick={() => runTransformerSim()}
                        disabled={tfBlockLoading}
                        className="self-end px-4 py-2 rounded-xl bg-gradient-to-r from-emerald-600 to-teal-600 hover:from-emerald-500 hover:to-teal-500 text-white font-medium shadow-lg shadow-emerald-600/30 flex items-center space-x-1.5 transition-all"
                      >
                        {tfBlockLoading ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5 fill-current" />}
                        <span>Bloğu Simüle Et</span>
                      </button>
                    </div>
                  </div>
                </div>

                {/* Transformer Step Progression Horizontal Stepper */}
                {tfBlockData?.steps && (
                  <div className="space-y-6">
                    <div className="glass-panel p-4 rounded-2xl border border-slate-800">
                      <div className="text-xs text-slate-400 font-mono mb-3 flex items-center justify-between">
                        <span>Aşama İlerlemesi (Katman Akışı):</span>
                        <span className="text-emerald-400">
                          {tfBlockData.norm_type === 'post_ln' ? 'Post-LN Mimarisi' : tfBlockData.norm_type === 'rmsnorm' ? 'RMSNorm Mimarisi' : 'Pre-LN Mimarisi'}
                        </span>
                      </div>
                      <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-7 gap-2">
                        {tfBlockData.steps.map((step: any, idx: number) => {
                          const isActive = tfActiveStep === idx;
                          return (
                            <button
                              key={step.step_id}
                              id={`btn-step-${idx}`}
                              onClick={() => setTfActiveStep(idx)}
                              className={`p-3 rounded-xl border text-left transition-all ${
                                isActive
                                  ? 'bg-emerald-600/20 border-emerald-500 text-emerald-200 shadow-md shadow-emerald-600/20'
                                  : 'bg-slate-900/60 border-slate-800 text-slate-400 hover:border-slate-700 hover:text-slate-200'
                              }`}
                            >
                              <div className="text-[10px] font-mono text-emerald-400 mb-1">Adım #{step.step_index}</div>
                              <div className="text-xs font-semibold truncate">{step.name.split('. ')[1] || step.name}</div>
                              <div className="text-[10px] font-mono text-slate-500 mt-1">
                                [{step.output_shape.join(' × ')}]
                              </div>
                            </button>
                          );
                        })}
                      </div>
                    </div>

                    {/* Active Step Detailed Card */}
                    {tfBlockData.steps[tfActiveStep] && (
                      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                        {/* Step Details & Matrix View */}
                        <div className="lg:col-span-2 glass-panel p-5 rounded-2xl border border-emerald-500/30 bg-emerald-950/10 space-y-4">
                          <div className="flex items-center justify-between border-b border-slate-800/80 pb-3">
                            <div>
                              <span className="text-[10px] font-mono text-emerald-400 uppercase tracking-wider block">
                                AKTİF ADIM İNCELEMESİ
                              </span>
                              <h4 className="text-base font-bold text-white font-mono">
                                {tfBlockData.steps[tfActiveStep].name}
                              </h4>
                            </div>
                            <span className="text-xs font-mono px-2.5 py-1 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">
                              Şekil: [{tfBlockData.steps[tfActiveStep].output_shape.join(' × ')}]
                            </span>
                          </div>

                          {/* Mathematical Formula Badge */}
                          <div className="p-3 rounded-xl bg-black/40 border border-slate-800 flex items-center justify-between font-mono text-xs">
                            <span className="text-slate-400">Formül:</span>
                            <span className="text-emerald-300 font-bold">{tfBlockData.steps[tfActiveStep].formula}</span>
                          </div>

                          {/* Statistics Row */}
                          <div className="grid grid-cols-3 gap-3 text-xs font-mono">
                            <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
                              <span className="text-slate-500 block text-[10px]">Ortalama (Mean)</span>
                              <span className="text-slate-200 font-bold">{tfBlockData.steps[tfActiveStep].stats.mean}</span>
                            </div>
                            <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
                              <span className="text-slate-500 block text-[10px]">Standart Sapma (Std)</span>
                              <span className="text-slate-200 font-bold">{tfBlockData.steps[tfActiveStep].stats.std}</span>
                            </div>
                            <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
                              <span className="text-slate-500 block text-[10px]">Frobenius Normu</span>
                              <span className="text-slate-200 font-bold">{tfBlockData.steps[tfActiveStep].stats.norm || '-'}</span>
                            </div>
                          </div>

                          {/* 2D Matrix Preview */}
                          <div className="space-y-2">
                            <span className="text-xs text-slate-400 font-mono block">
                              Tensör Değerleri Matrisi (Token × Boyut):
                            </span>
                            <div className="overflow-x-auto p-3 rounded-xl bg-black/50 border border-slate-800 font-mono text-xs">
                              <table className="w-full text-left">
                                <thead>
                                  <tr className="border-b border-slate-800 text-slate-500 text-[10px]">
                                    <th className="py-1 px-2">Token</th>
                                    {Array.from({ length: tfBlockData.steps[tfActiveStep].output_shape[1] || 4 }).map((_, cIdx) => (
                                      <th key={cIdx} className="py-1 px-2 text-center">d_{cIdx}</th>
                                    ))}
                                  </tr>
                                </thead>
                                <tbody>
                                  {tfBlockData.steps[tfActiveStep].tensor_preview.map((row: number[], rIdx: number) => (
                                    <tr key={rIdx} className="border-b border-slate-900/60 hover:bg-slate-900/40">
                                      <td className="py-1.5 px-2 font-bold text-emerald-400">
                                        {tfBlockData.tokens[rIdx] || `Tok_${rIdx}`}
                                      </td>
                                      {row.map((val: number, cIdx: number) => (
                                        <td key={cIdx} className="py-1.5 px-2 text-center text-slate-300">
                                          {val.toFixed(3)}
                                        </td>
                                      ))}
                                    </tr>
                                  ))}
                                </tbody>
                              </table>
                            </div>
                          </div>

                          <div className="p-3 rounded-xl bg-slate-900/60 border border-slate-800 text-xs text-slate-300 leading-relaxed">
                            <strong className="text-emerald-300 block font-mono mb-1">Mühendislik Açıklaması:</strong>
                            {tfBlockData.steps[tfActiveStep].description}
                          </div>
                        </div>

                        {/* Parameter & Topology Breakdown Card */}
                        <div className="space-y-6">
                          <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4">
                            <h4 className="text-sm font-bold text-slate-200 font-mono flex items-center space-x-2">
                              <Sliders className="w-4 h-4 text-emerald-400" />
                              <span>Blok Parametre Dağılımı</span>
                            </h4>

                            <div className="space-y-3 font-mono text-xs">
                              <div className="flex items-center justify-between p-2.5 rounded-lg bg-slate-900/70 border border-slate-800">
                                <span className="text-slate-400">Multi-Head Attention:</span>
                                <span className="text-amber-400 font-bold">{tfBlockData.param_breakdown.mha_params} Param</span>
                              </div>
                              <div className="flex items-center justify-between p-2.5 rounded-lg bg-slate-900/70 border border-slate-800">
                                <span className="text-slate-400">Feed-Forward Network:</span>
                                <span className="text-cyan-400 font-bold">{tfBlockData.param_breakdown.ffn_params} Param</span>
                              </div>
                              <div className="flex items-center justify-between p-2.5 rounded-lg bg-slate-900/70 border border-slate-800">
                                <span className="text-slate-400">Normalizasyon Katmanları:</span>
                                <span className="text-violet-400 font-bold">{tfBlockData.param_breakdown.norm_params} Param</span>
                              </div>
                              <div className="flex items-center justify-between p-3 rounded-xl bg-emerald-950/30 border border-emerald-500/30 text-emerald-200 font-bold">
                                <span>Toplam Blok Parametresi:</span>
                                <span>{tfBlockData.param_breakdown.total_block_params} Param</span>
                              </div>
                            </div>
                          </div>

                          <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-3 text-xs text-slate-300">
                            <h4 className="font-bold text-slate-200 font-mono text-xs">Neden Residual Connection?</h4>
                            <p className="leading-relaxed text-slate-400">
                              {tfBlockData.pedagogical_insights.why_residual}
                            </p>
                            <h4 className="font-bold text-slate-200 font-mono text-xs mt-3">Neden Pre-LN?</h4>
                            <p className="leading-relaxed text-slate-400">
                              {tfBlockData.pedagogical_insights.why_pre_ln}
                            </p>
                          </div>
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

            {/* SUBTAB 2: PRE-LN VS POST-LN VS RMSNORM */}
            {tfSubTab === 'pre_vs_post' && (
              <div className="space-y-6">
                <div className="glass-panel p-5 rounded-2xl border border-violet-500/20 bg-gradient-to-r from-violet-950/20 via-slate-900/40 to-slate-900/30">
                  <div className="flex items-start space-x-3.5">
                    <div className="p-2.5 rounded-xl bg-violet-500/10 border border-violet-500/30 text-violet-400 shrink-0">
                      <Sliders className="w-5 h-5" />
                    </div>
                    <div className="space-y-1">
                      <h3 className="font-semibold text-violet-200 text-sm">
                        Pre-LN vs Post-LN vs RMSNorm: Derinlik ve Gradyan Kararlılığı
                      </h3>
                      <p className="text-xs text-slate-300 leading-relaxed">
                        2017 &quot;Attention Is All You Need&quot; makalesinde önerilen <strong>Post-LN</strong> mimarisinde normalizasyon toplama işleminden sonra yapılıyordu.
                        Ancak katman sayısı arttıkça (12+ katman), ilk katmanlara geri akan gradyanlar 1 / √L hızında sönümleniyordu.
                        Modern LLM&apos;lerin tamamı (GPT-2, GPT-3, LLaMA), artık akışını temiz tutan <strong>Pre-LN</strong> veya ortalama çıkarma adımını atlayarak GPU bellek bant genişliğini rahatlatan <strong>RMSNorm</strong> kullanır.
                      </p>
                    </div>
                  </div>
                </div>

                {/* Depth Slider & Controls */}
                <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-4">
                    <div>
                      <label className="text-xs text-slate-400 block mb-1.5 font-mono">Katman Derinliği (Model Depth L):</label>
                      <div className="flex gap-2 font-mono text-xs">
                        {[8, 16, 24, 32, 48, 64].map((l) => (
                          <button
                            key={l}
                            type="button"
                            onClick={() => { setTfNormLayers(l); runNormComparison(l, tfNormDModel); }}
                            className={`px-3 py-1.5 rounded-lg border transition-all ${
                              tfNormLayers === l
                                ? 'bg-violet-600 text-white border-violet-500 font-bold shadow-md shadow-violet-600/30'
                                : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200'
                            }`}
                          >
                            {l} Katman
                          </button>
                        ))}
                      </div>
                    </div>

                    <button
                      id="btn-run-norm-compare"
                      onClick={() => runNormComparison()}
                      disabled={tfNormLoading}
                      className="px-4 py-2 rounded-xl bg-violet-600 hover:bg-violet-500 text-white font-medium text-xs font-mono transition-all shadow-lg shadow-violet-600/30 flex items-center space-x-1.5"
                    >
                      {tfNormLoading ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <Sliders className="w-3.5 h-3.5" />}
                      <span>Gradyan Analizini Güncelle</span>
                    </button>
                  </div>
                </div>

                {/* Comparison Visual Cards */}
                {tfNormCompareData && (
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-6 font-mono">
                    {/* Pre-LN Card */}
                    <div className="glass-panel p-5 rounded-2xl border border-emerald-500/30 bg-emerald-950/20 space-y-4">
                      <div className="flex items-center justify-between">
                        <span className="text-sm font-bold text-emerald-300">PRE-LN MİMARİSİ</span>
                        <span className="text-[10px] px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300">
                          Modern LLM Standardı
                        </span>
                      </div>
                      <div className="space-y-1">
                        <span className="text-2xl font-bold text-white">
                          Gradyan Normu: ~{tfNormCompareData.pre_ln.gradient_norm[0]}
                        </span>
                        <span className="text-xs text-emerald-400/80 block">
                          Katman derinliği artsa da gradyan sönümlenmez (O(1))
                        </span>
                      </div>
                      <div className="p-3 rounded-xl bg-black/40 border border-slate-800 text-xs text-slate-300 space-y-1.5">
                        <div><strong>Kararlılık:</strong> {tfNormCompareData.pre_ln.stability}</div>
                        <div><strong>Kullanan Modeller:</strong> {tfNormCompareData.pre_ln.used_in}</div>
                        <div><strong>Warm-up Gereksinimi:</strong> Minimum / İsteğe bağlı</div>
                      </div>
                    </div>

                    {/* Post-LN Card */}
                    <div className="glass-panel p-5 rounded-2xl border border-rose-500/30 bg-rose-950/20 space-y-4">
                      <div className="flex items-center justify-between">
                        <span className="text-sm font-bold text-rose-300">POST-LN MİMARİSİ</span>
                        <span className="text-[10px] px-2 py-0.5 rounded bg-rose-500/20 text-rose-300">
                          Vaswani et al. (2017)
                        </span>
                      </div>
                      <div className="space-y-1">
                        <span className="text-2xl font-bold text-white">
                          Gradyan Normu: ~{tfNormCompareData.post_ln.gradient_norm[tfNormCompareData.num_layers - 1]}
                        </span>
                        <span className="text-xs text-rose-400/80 block">
                          Erken katmanlarda 1 / √L oranında küçülür
                        </span>
                      </div>
                      <div className="p-3 rounded-xl bg-black/40 border border-slate-800 text-xs text-slate-300 space-y-1.5">
                        <div><strong>Kararlılık:</strong> {tfNormCompareData.post_ln.stability}</div>
                        <div><strong>Kullanan Modeller:</strong> {tfNormCompareData.post_ln.used_in}</div>
                        <div><strong>Warm-up Gereksinimi:</strong> Zorunlu ve agresif</div>
                      </div>
                    </div>

                    {/* RMSNorm Card */}
                    <div className="glass-panel p-5 rounded-2xl border border-cyan-500/30 bg-cyan-950/20 space-y-4">
                      <div className="flex items-center justify-between">
                        <span className="text-sm font-bold text-cyan-300">RMSNORM (LLaMA-3)</span>
                        <span className="text-[10px] px-2 py-0.5 rounded bg-cyan-500/20 text-cyan-300">
                          En Hızlı Donanım Dostu
                        </span>
                      </div>
                      <div className="space-y-1">
                        <span className="text-2xl font-bold text-white">
                          Hız Kazancı: {tfNormCompareData.rmsnorm.speed_gain}
                        </span>
                        <span className="text-xs text-cyan-400/80 block">
                          Mean hesaplanmadığı için HBM okuma/yazma azalır
                        </span>
                      </div>
                      <div className="p-3 rounded-xl bg-black/40 border border-slate-800 text-xs text-slate-300 space-y-1.5">
                        <div><strong>Tasarruf:</strong> {tfNormCompareData.rmsnorm.memory_bandwidth_saving}</div>
                        <div><strong>Kullanan Modeller:</strong> {tfNormCompareData.rmsnorm.used_in}</div>
                        <div><strong>Parametre Sayısı:</strong> Katman başına d_model (bias yok)</div>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* SUBTAB 3: FFN & ACTIVATION DEPTH & ROPE */}
            {tfSubTab === 'ffn_deep' && (
              <div className="space-y-6">
                <div className="glass-panel p-5 rounded-2xl border border-amber-500/20 bg-gradient-to-r from-amber-950/20 via-slate-900/40 to-slate-900/30">
                  <div className="flex items-start space-x-3.5">
                    <div className="p-2.5 rounded-xl bg-amber-500/10 border border-amber-500/30 text-amber-400 shrink-0">
                      <Zap className="w-5 h-5" />
                    </div>
                    <div className="space-y-1">
                      <h3 className="font-semibold text-amber-200 text-sm">
                        Feed-Forward Network (FFN) ve RoPE Pozisyonel Dönme Derinliği
                      </h3>
                      <p className="text-xs text-slate-300 leading-relaxed">
                        Transformer mimarisinde toplam parametrelerin yaklaşık %66&apos;sı FFN katmanlarında bulunur.
                        Attention katmanı token&apos;ların birbiriyle konuşmasını sağlarken, FFN katmanı modelin öğrendiği olgusal hafızayı (knowledge memory) saklar.
                        Modern mimariler (LLaMA, Mistral, Gemma) standart ReLU yerine <strong>SwiGLU</strong> kapılama mekanizması ve sinüzoidal kodlama yerine <strong>RoPE (Rotary Position Embedding)</strong> kullanır.
                      </p>
                    </div>
                  </div>
                </div>

                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                  {/* FFN Knowledge Memory Card */}
                  <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4">
                    <h4 className="text-sm font-bold text-slate-200 font-mono flex items-center space-x-2">
                      <Database className="w-4 h-4 text-amber-400" />
                      <span>FFN: Anahtar-Değer Hafızası (Key-Value Memory)</span>
                    </h4>

                    <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800 space-y-3 font-mono text-xs">
                      <div className="flex items-center justify-between pb-2 border-b border-slate-800">
                        <span className="text-slate-400">Genişleme Oranı:</span>
                        <span className="text-amber-300 font-bold">d_model → 4 × d_model → d_model</span>
                      </div>
                      <div className="flex items-center justify-between pb-2 border-b border-slate-800">
                        <span className="text-slate-400">1. Matris (W1 / W_gate):</span>
                        <span className="text-slate-200 font-bold">Kavram Arama (Key Memory Matching)</span>
                      </div>
                      <div className="flex items-center justify-between pb-2 border-b border-slate-800">
                        <span className="text-slate-400">2. Matris (W2 / W_down):</span>
                        <span className="text-slate-200 font-bold">Bilgi Geri Çağırma (Value Retrieval)</span>
                      </div>
                    </div>

                    <div className="p-4 rounded-xl bg-amber-950/20 border border-amber-500/20 text-xs text-slate-300 space-y-2">
                      <strong className="text-amber-300 block font-mono">SwiGLU vs Standart GELU:</strong>
                      <p className="leading-relaxed">
                        SwiGLU (Noam Shazeer, 2020), doğrusal olmayan aktivasyon yerine eleman bazlı kapılama (Gating) kullanır:
                        <code className="block mt-1 p-2 rounded bg-black/40 text-amber-200 font-mono text-[11px]">
                          SwiGLU(x) = (SiLU(x · W_gate) ⊙ (x · W_up)) · W_down
                        </code>
                        Bu sayede model hangi bilginin akıp hangisinin baskılanacağını dinamik olarak seçer.
                      </p>
                    </div>
                  </div>

                  {/* RoPE Visualizer Card */}
                  <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4">
                    <div className="flex items-center justify-between">
                      <h4 className="text-sm font-bold text-slate-200 font-mono flex items-center space-x-2">
                        <Compass className="w-4 h-4 text-cyan-400" />
                        <span>RoPE (Rotary Position Embedding) Açı Matrisi</span>
                      </h4>
                      <span className="text-[10px] px-2 py-0.5 rounded bg-cyan-500/20 text-cyan-300 font-mono">
                        LLaMA / Mistral Standardı
                      </span>
                    </div>

                    {ropeData && (
                      <div className="space-y-3 font-mono text-xs">
                        <p className="text-slate-400 text-xs leading-relaxed">
                          {ropeData.explanation}
                        </p>

                        <div className="space-y-1.5">
                          <span className="text-slate-400 text-[10px] block">
                            Dönme Açıları θ_pos,dim (Pozisyon × Boyut Çifti):
                          </span>
                          <div className="overflow-x-auto p-3 rounded-xl bg-black/50 border border-slate-800 text-[11px]">
                            <table className="w-full text-left">
                              <thead>
                                <tr className="border-b border-slate-800 text-slate-500 text-[10px]">
                                  <th className="py-1 px-2">Pos</th>
                                  {Array.from({ length: ropeData.dim_pairs }).map((_, i) => (
                                    <th key={i} className="py-1 px-2 text-center">θ_{i}</th>
                                  ))}
                                </tr>
                              </thead>
                              <tbody>
                                {ropeData.angles.slice(0, 5).map((row: number[], rIdx: number) => (
                                  <tr key={rIdx} className="border-b border-slate-900/60 hover:bg-slate-900/40">
                                    <td className="py-1 px-2 text-cyan-400 font-bold">pos_{rIdx}</td>
                                    {row.map((ang: number, cIdx: number) => (
                                      <td key={cIdx} className="py-1 px-2 text-center text-slate-300">
                                        {ang.toFixed(2)} rad
                                      </td>
                                    ))}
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

            {/* SUBTAB 4: ARCHITECTURE SIZER & VRAM CALCULATOR */}
            {tfSubTab === 'architecture_sizer' && (
              <div className="space-y-6">
                <div className="glass-panel p-5 rounded-2xl border border-teal-500/20 bg-gradient-to-r from-teal-950/20 via-slate-900/40 to-slate-900/30">
                  <div className="flex items-start space-x-3.5">
                    <div className="p-2.5 rounded-xl bg-teal-500/10 border border-teal-500/30 text-teal-400 shrink-0">
                      <Gauge className="w-5 h-5" />
                    </div>
                    <div className="space-y-1">
                      <h3 className="font-semibold text-teal-200 text-sm">
                        Model Parametre ve VRAM Bellek Boyutlandırma Laboratuvarı
                      </h3>
                      <p className="text-xs text-slate-300 leading-relaxed">
                        Bir Transformer modelinin katman sayısı, model boyutu, dikkat kafa sayısı ve sözlük boyutuna göre toplam parametre sayısını ve eğitim/çıkarım sırasındaki GPU bellek ayak izini hesaplayın.
                      </p>
                    </div>
                  </div>
                </div>

                {/* Sizer Controls */}
                <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4">
                  {/* Preset Buttons */}
                  <div>
                    <label className="text-xs text-slate-400 block mb-2 font-mono">Hızlı Hazır Şablonlar (Model Presets):</label>
                    <div className="flex flex-wrap gap-2 text-xs font-mono">
                      <button
                        id="btn-preset-mini-gpt"
                        onClick={() => applySizerPreset('mini_gpt')}
                        className={`px-3 py-1.5 rounded-lg border transition-all ${
                          sizerPreset === 'mini_gpt'
                            ? 'bg-teal-600 text-white border-teal-500 font-bold'
                            : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        Mini-GPT (12.4M)
                      </button>
                      <button
                        id="btn-preset-gpt2-small"
                        onClick={() => applySizerPreset('gpt2_small')}
                        className={`px-3 py-1.5 rounded-lg border transition-all ${
                          sizerPreset === 'gpt2_small'
                            ? 'bg-teal-600 text-white border-teal-500 font-bold'
                            : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        GPT-2 Small (124M)
                      </button>
                      <button
                        id="btn-preset-gpt2-med"
                        onClick={() => applySizerPreset('gpt2_medium')}
                        className={`px-3 py-1.5 rounded-lg border transition-all ${
                          sizerPreset === 'gpt2_medium'
                            ? 'bg-teal-600 text-white border-teal-500 font-bold'
                            : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        GPT-2 Medium (355M)
                      </button>
                      <button
                        id="btn-preset-llama3-8b"
                        onClick={() => applySizerPreset('llama3_8b')}
                        className={`px-3 py-1.5 rounded-lg border transition-all ${
                          sizerPreset === 'llama3_8b'
                            ? 'bg-teal-600 text-white border-teal-500 font-bold'
                            : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        LLaMA-3 (8B)
                      </button>
                    </div>
                  </div>

                  {/* Manual Inputs Grid */}
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 text-xs font-mono pt-3 border-t border-slate-800">
                    <div>
                      <label className="text-slate-400 block mb-1">Sözlük Boyutu (Vocab):</label>
                      <input
                        type="number"
                        value={sizerVocab}
                        onChange={(e) => setSizerVocab(parseInt(e.target.value) || 32000)}
                        className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-100"
                      />
                    </div>
                    <div>
                      <label className="text-slate-400 block mb-1">Context Length (T):</label>
                      <input
                        type="number"
                        value={sizerSeqLen}
                        onChange={(e) => setSizerSeqLen(parseInt(e.target.value) || 2048)}
                        className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-100"
                      />
                    </div>
                    <div>
                      <label className="text-slate-400 block mb-1">d_model Boyutu:</label>
                      <input
                        type="number"
                        value={sizerDModel}
                        onChange={(e) => setSizerDModel(parseInt(e.target.value) || 768)}
                        className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-100"
                      />
                    </div>
                    <div>
                      <label className="text-slate-400 block mb-1">Katman Sayısı (L):</label>
                      <input
                        type="number"
                        value={sizerLayers}
                        onChange={(e) => setSizerLayers(parseInt(e.target.value) || 12)}
                        className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-100"
                      />
                    </div>
                  </div>

                  <div className="flex justify-end pt-2">
                    <button
                      id="btn-run-model-sizing"
                      onClick={() => runModelSizing()}
                      disabled={sizerLoading}
                      className="px-4 py-2 rounded-xl bg-teal-600 hover:bg-teal-500 text-white font-medium text-xs font-mono transition-all shadow-lg shadow-teal-600/30 flex items-center space-x-1.5"
                    >
                      {sizerLoading ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <Gauge className="w-3.5 h-3.5" />}
                      <span>Parametre &amp; VRAM Hesapla</span>
                    </button>
                  </div>
                </div>

                {/* Sizer Results Grid */}
                {sizerData && (
                  <div className="space-y-6">
                    {/* Big Summary Header */}
                    <div className="glass-panel p-6 rounded-2xl border border-teal-500/30 bg-gradient-to-r from-teal-950/30 via-slate-900/60 to-slate-900/40 flex flex-col md:flex-row md:items-center justify-between gap-6 font-mono">
                      <div>
                        <span className="text-xs text-teal-400 uppercase tracking-wider block mb-1">
                          TOPLAM PARAMETRE SAYISI
                        </span>
                        <div className="text-4xl font-extrabold text-white">
                          {sizerData.total_parameters_formatted}
                        </div>
                        <span className="text-xs text-slate-400 mt-1 block">
                          Yaklaşık <strong>{sizerData.millions} Milyon</strong> ({sizerData.millions >= 1000 ? `${(sizerData.millions / 1000).toFixed(2)} Milyar` : `${sizerData.millions}M`}) Parametre
                        </span>
                      </div>

                      <div className="flex items-center gap-3">
                        <div className="p-3 rounded-xl bg-black/40 border border-slate-800 text-right">
                          <span className="text-[10px] text-slate-400 block">FP16 Model Boyutu:</span>
                          <span className="text-base font-bold text-teal-300">
                            {sizerData.memory_footprint.fp16_mb >= 1024
                              ? `${(sizerData.memory_footprint.fp16_mb / 1024).toFixed(2)} GB`
                              : `${sizerData.memory_footprint.fp16_mb} MB`}
                          </span>
                        </div>
                        <div className="p-3 rounded-xl bg-black/40 border border-slate-800 text-right">
                          <span className="text-[10px] text-slate-400 block">AdamW Eğitim VRAM:</span>
                          <span className="text-base font-bold text-amber-300">
                            ~{sizerData.memory_footprint.training_vram_adamw_gb} GB
                          </span>
                        </div>
                      </div>
                    </div>

                    {/* Breakdown & Hardware Memory Cards */}
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-6 font-mono">
                      {/* Sub-components Breakdown */}
                      <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-3 text-xs">
                        <h4 className="font-bold text-slate-200">Modül Bazlı Parametre Ayrışımı:</h4>
                        <div className="space-y-2">
                          <div className="flex justify-between p-2 rounded bg-slate-900/60 border border-slate-800">
                            <span className="text-slate-400">Token Embeddings:</span>
                            <span className="text-slate-200">{sizerData.breakdown.token_embeddings.toLocaleString()}</span>
                          </div>
                          <div className="flex justify-between p-2 rounded bg-slate-900/60 border border-slate-800">
                            <span className="text-slate-400">Attention (Tüm {sizerData.config.num_layers} Katman):</span>
                            <span className="text-amber-300 font-bold">{sizerData.breakdown.attention_all_layers.toLocaleString()}</span>
                          </div>
                          <div className="flex justify-between p-2 rounded bg-slate-900/60 border border-slate-800">
                            <span className="text-slate-400">FFN (Tüm {sizerData.config.num_layers} Katman):</span>
                            <span className="text-cyan-300 font-bold">{sizerData.breakdown.ffn_all_layers.toLocaleString()}</span>
                          </div>
                          <div className="flex justify-between p-2 rounded bg-slate-900/60 border border-slate-800">
                            <span className="text-slate-400">Normalizasyon Parametreleri:</span>
                            <span className="text-slate-200">{sizerData.breakdown.norms_all_layers.toLocaleString()}</span>
                          </div>
                          <div className="flex justify-between p-2 rounded bg-slate-900/60 border border-slate-800">
                            <span className="text-slate-400">LM Head (Çıkış İzdüşümü):</span>
                            <span className="text-slate-200">
                              {sizerData.breakdown.lm_head === 0 ? 'Weight-Tied (0 Param)' : sizerData.breakdown.lm_head.toLocaleString()}
                            </span>
                          </div>
                        </div>
                      </div>

                      {/* Memory Footprint Across Quantization Types */}
                      <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-3 text-xs">
                        <h4 className="font-bold text-slate-200">Hassasiyet (Precision) &amp; Donanım VRAM Ayak İzi:</h4>
                        <div className="space-y-2">
                          <div className="flex justify-between p-2 rounded bg-slate-900/60 border border-slate-800">
                            <span className="text-slate-400">FP32 (32-bit Float, 4 Byte):</span>
                            <span className="text-slate-200 font-bold">
                              {sizerData.memory_footprint.fp32_mb >= 1024
                                ? `${(sizerData.memory_footprint.fp32_mb / 1024).toFixed(2)} GB`
                                : `${sizerData.memory_footprint.fp32_mb} MB`}
                            </span>
                          </div>
                          <div className="flex justify-between p-2 rounded bg-slate-900/60 border border-slate-800">
                            <span className="text-teal-400 font-bold">FP16 / BF16 (16-bit, 2 Byte - Standart):</span>
                            <span className="text-teal-300 font-bold">
                              {sizerData.memory_footprint.fp16_mb >= 1024
                                ? `${(sizerData.memory_footprint.fp16_mb / 1024).toFixed(2)} GB`
                                : `${sizerData.memory_footprint.fp16_mb} MB`}
                            </span>
                          </div>
                          <div className="flex justify-between p-2 rounded bg-slate-900/60 border border-slate-800">
                            <span className="text-slate-400">INT8 Kuantizasyon (8-bit, 1 Byte):</span>
                            <span className="text-slate-200 font-bold">
                              {sizerData.memory_footprint.int8_mb >= 1024
                                ? `${(sizerData.memory_footprint.int8_mb / 1024).toFixed(2)} GB`
                                : `${sizerData.memory_footprint.int8_mb} MB`}
                            </span>
                          </div>
                          <div className="flex justify-between p-2 rounded bg-slate-900/60 border border-slate-800">
                            <span className="text-slate-400">INT4 Kuantizasyon (4-bit, 0.5 Byte):</span>
                            <span className="text-slate-200 font-bold">
                              {sizerData.memory_footprint.int4_mb >= 1024
                                ? `${(sizerData.memory_footprint.int4_mb / 1024).toFixed(2)} GB`
                                : `${sizerData.memory_footprint.int4_mb} MB`}
                            </span>
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
  );
}
