'use client';

import React from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Code2,
  Eye,
  FileText,
  Hash,
  Layers,
  Lightbulb,
  Play,
  RefreshCw,
  Scissors,
  Zap
} from 'lucide-react';

export function MultimodalTab({ ctx }: { ctx: any }) {
  const {
    customVqaQuestion,
    encoderDepth,
    encoderHeads,
    encoderLoading,
    encoderMode,
    encoderResult,
    encoderTextDim,
    encoderVisionDim,
    mmSubTab,
    patchCategory,
    patchImgSize,
    patchSize,
    patchifyLoading,
    patchifyResult,
    runEncodeAndProject,
    runPatchify,
    runVqaGenerate,
    selectedPatchIndex,
    selectedVlmSampleId,
    setCustomVqaQuestion,
    setEncoderDepth,
    setEncoderHeads,
    setEncoderMode,
    setEncoderVisionDim,
    setMmSubTab,
    setPatchCategory,
    setPatchImgSize,
    setPatchSize,
    setSelectedPatchIndex,
    setSelectedVlmSampleId,
    vlmSamples,
    vqaLoading,
    vqaResult,
  } = ctx;

  return (
          <div className="space-y-6">
            {/* Phase 12 Header */}
            <div className="glass-panel p-6 rounded-2xl border border-fuchsia-500/20 bg-gradient-to-r from-fuchsia-950/20 via-slate-900/40 to-slate-900/60 shadow-xl shadow-fuchsia-950/10">
              <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
                <div className="space-y-1">
                  <div className="flex items-center space-x-3">
                    <div className="p-2.5 rounded-xl bg-fuchsia-500/20 border border-fuchsia-500/30 text-fuchsia-400 shadow-inner">
                      <Eye className="w-6 h-6" />
                    </div>
                    <div>
                      <div className="flex items-center space-x-2">
                        <span className="text-xs font-mono font-semibold px-2 py-0.5 rounded bg-fuchsia-500/20 text-fuchsia-300 border border-fuchsia-500/30">
                          FAZ 12
                        </span>
                        <span className="text-xs text-slate-400 font-mono">Bölüm 39 & 40 & 41</span>
                        <span className="text-xs px-2 py-0.5 rounded bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 flex items-center space-x-1">
                          <CheckCircle2 className="w-3 h-3 inline mr-1" />
                          <span>Görsel Doğruluk (Grounding): %94</span>
                        </span>
                      </div>
                      <h2 className="text-2xl font-bold tracking-tight text-white mt-1">
                        Multimodal Lab & Vision-Language Models (VLM)
                      </h2>
                    </div>
                  </div>
                  <p className="text-sm text-slate-400 max-w-3xl">
                    Görüntü Yamalama (Patchify 16×16), Vision Transformer (ViT) Kodlayıcı, Multimodal Projeksiyon Katmanı (D_vision → D_text) ve Görsel Kanıt Temelli (Visual Grounding) Soru-Cevap Motoru.
                  </p>
                </div>

                <div className="flex flex-wrap md:flex-col items-end gap-2 text-xs font-mono">
                  <div className="px-3 py-1.5 rounded-lg bg-slate-900/80 border border-fuchsia-500/30 text-fuchsia-300">
                    <span className="text-slate-400">Yama Sayısı:</span> 14x14 = 196 Patches
                  </div>
                  <div className="px-3 py-1.5 rounded-lg bg-slate-900/80 border border-amber-500/30 text-amber-300">
                    <span className="text-slate-400">Projector:</span> 2-Layer MLP (LLaVA Standard)
                  </div>
                </div>
              </div>

              {/* Subtab Navigation */}
              <div className="flex flex-wrap items-center gap-2 mt-6 pt-4 border-t border-slate-800/80">
                <button
                  id="tab-mm-patch"
                  onClick={() => setMmSubTab('patch_studio')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-sm font-medium transition-all ${
                    mmSubTab === 'patch_studio'
                      ? 'bg-fuchsia-600 text-white shadow-lg shadow-fuchsia-600/30'
                      : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
                  }`}
                >
                  <Scissors className="w-4 h-4 text-fuchsia-400" />
                  <span>Patch Studio & Görsel Yamalama</span>
                </button>
                <button
                  id="tab-mm-encoder"
                  onClick={() => setMmSubTab('vision_encoder')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-sm font-medium transition-all ${
                    mmSubTab === 'vision_encoder'
                      ? 'bg-fuchsia-600 text-white shadow-lg shadow-fuchsia-600/30'
                      : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
                  }`}
                >
                  <Layers className="w-4 h-4 text-purple-400" />
                  <span>Vision Transformer (ViT) Encoder</span>
                </button>
                <button
                  id="tab-mm-projector"
                  onClick={() => setMmSubTab('projection_aligner')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-sm font-medium transition-all ${
                    mmSubTab === 'projection_aligner'
                      ? 'bg-fuchsia-600 text-white shadow-lg shadow-fuchsia-600/30'
                      : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
                  }`}
                >
                  <Zap className="w-4 h-4 text-amber-400" />
                  <span>Multimodal MLP Projector</span>
                </button>
                <button
                  id="tab-mm-chat"
                  onClick={() => setMmSubTab('vlm_chat_studio')}
                  className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-sm font-medium transition-all ${
                    mmSubTab === 'vlm_chat_studio'
                      ? 'bg-fuchsia-600 text-white shadow-lg shadow-fuchsia-600/30'
                      : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
                  }`}
                >
                  <Eye className="w-4 h-4 text-emerald-400" />
                  <span>VLM Chat & Visual QA Studio</span>
                </button>
              </div>
            </div>

            {/* ================================================================ */}
            {/* SUBTAB 1: Patch Studio & Image Patchify                         */}
            {/* ================================================================ */}
            {mmSubTab === 'patch_studio' && (
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                {/* Sol Kolon: Yamalama Parametreleri ve Formül */}
                <div className="lg:col-span-5 space-y-6">
                  <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4">
                    <h3 className="text-base font-semibold text-white flex items-center justify-between">
                      <span className="flex items-center space-x-2">
                        <Scissors className="w-4 h-4 text-fuchsia-400" />
                        <span>Patchify Parametreleri</span>
                      </span>
                      <span className="text-xs text-fuchsia-400 font-mono">Bölüm 39</span>
                    </h3>

                    {/* Kategori Seçimi */}
                    <div className="space-y-2">
                      <span className="text-xs text-slate-300 font-medium">Görsel Kategorisi:</span>
                      <div className="grid grid-cols-1 gap-2">
                        {[
                          { id: 'transformer_architecture', name: 'Transformer Mimarisi', desc: 'Blok diyagramı, attention ve FFN' },
                          { id: 'loss_curve', name: 'Eğitim Kayıp Grafiği', desc: 'SFT / LoRA yakınsama eğrisi' },
                          { id: 'generic_pattern', name: 'Izgara / Test Deseni', desc: 'Piksel dağılımı ve norm kontrolü' }
                        ].map((cat) => (
                          <button
                            key={cat.id}
                            onClick={() => {
                              setPatchCategory(cat.id);
                              runPatchify(cat.id, patchImgSize, patchImgSize, patchSize);
                            }}
                            className={`p-2.5 rounded-xl border text-left transition-all ${
                              patchCategory === cat.id
                                ? 'bg-fuchsia-950/30 border-fuchsia-500/40 text-fuchsia-200'
                                : 'bg-slate-900/50 border-slate-800 text-slate-400 hover:bg-slate-800/40'
                            }`}
                          >
                            <div className="text-xs font-semibold">{cat.name}</div>
                            <div className="text-[10px] text-slate-500 font-mono">{cat.desc}</div>
                          </button>
                        ))}
                      </div>
                    </div>

                    {/* Çözünürlük ve Yama Boyutu */}
                    <div className="grid grid-cols-2 gap-3 text-xs">
                      <div className="space-y-1">
                        <span className="text-slate-400">Çözünürlük (H x W):</span>
                        <select
                          value={patchImgSize}
                          onChange={(e) => {
                            const sz = parseInt(e.target.value);
                            setPatchImgSize(sz);
                            runPatchify(patchCategory, sz, sz, patchSize);
                          }}
                          className="w-full px-2.5 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-white font-mono"
                        >
                          <option value="224">224 × 224 (ViT Standard)</option>
                          <option value="336">336 × 336 (LLaVA-1.5)</option>
                          <option value="448">448 × 448 (Yüksek Çözünürlük)</option>
                        </select>
                      </div>

                      <div className="space-y-1">
                        <span className="text-slate-400">Yama Boyutu (P):</span>
                        <select
                          value={patchSize}
                          onChange={(e) => {
                            const p = parseInt(e.target.value);
                            setPatchSize(p);
                            runPatchify(patchCategory, patchImgSize, patchImgSize, p);
                          }}
                          className="w-full px-2.5 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-white font-mono"
                        >
                          <option value="16">16 × 16 (Standart)</option>
                          <option value="14">14 × 14 (CLIP)</option>
                          <option value="8">8 × 8 (Yoğun / Dense)</option>
                        </select>
                      </div>
                    </div>

                    <button
                      id="btn-run-patchify"
                      onClick={() => runPatchify(patchCategory, patchImgSize, patchImgSize, patchSize)}
                      disabled={patchifyLoading}
                      className="w-full py-2.5 rounded-xl bg-fuchsia-600 hover:bg-fuchsia-500 text-white font-medium text-xs flex items-center justify-center space-x-2 shadow-lg shadow-fuchsia-600/30 transition-all disabled:opacity-50"
                    >
                      {patchifyLoading ? (
                        <>
                          <RefreshCw className="w-4 h-4 animate-spin" />
                          <span>Yamalanıyor...</span>
                        </>
                      ) : (
                        <>
                          <Play className="w-4 h-4" />
                          <span>Yamalamayı (Patchify) Başlat & Analiz Et</span>
                        </>
                      )}
                    </button>
                  </div>

                  {/* Matematiksel Formülasyon */}
                  <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-3">
                    <h4 className="text-xs font-semibold text-fuchsia-300 font-mono flex items-center space-x-2">
                      <Code2 className="w-4 h-4 text-fuchsia-400" />
                      <span>Matematiksel Patchify Formülü</span>
                    </h4>
                    <div className="p-3 rounded-xl bg-slate-950/80 border border-slate-800 font-mono text-xs text-fuchsia-200 space-y-1.5">
                      <div className="text-white font-bold">N = (H / P) × (W / P) = (224 / 16) × (224 / 16) = 196</div>
                      <div className="text-purple-300">Düzleştirilmiş Vektör: P² × C = 16² × 3 = 768 boyut</div>
                      <p className="text-slate-400 text-[11px] leading-relaxed pt-1">
                        Görüntü matrisi çakışmasız pencerelerle taranarak 2D ızgara yapısından 1D görsel belirteç dizisine dönüştürülür.
                      </p>
                    </div>
                  </div>
                </div>

                {/* Sağ Kolon: 2D Patch Grid Görselleştirmesi ve Metadata */}
                <div className="lg:col-span-7 space-y-6">
                  {patchifyResult && (
                    <div className="space-y-6">
                      {/* Patch İstatistikleri Kartı */}
                      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                        <div className="glass-panel p-4 rounded-xl border border-slate-800 bg-slate-900/40">
                          <span className="text-xs text-slate-400">Toplam Belirteç (N)</span>
                          <div className="text-xl font-bold font-mono text-fuchsia-300 mt-1">
                            {patchifyResult.stats.num_patches} yama
                          </div>
                          <span className="text-[10px] text-slate-500 font-mono">{patchifyResult.stats.grid_h} × {patchifyResult.stats.grid_w} ızgara</span>
                        </div>
                        <div className="glass-panel p-4 rounded-xl border border-purple-500/30 bg-purple-950/20">
                          <span className="text-xs text-purple-300">Yama Vektör Boyutu</span>
                          <div className="text-xl font-bold font-mono text-purple-200 mt-1">
                            {patchifyResult.stats.patch_dim} dims
                          </div>
                          <span className="text-[10px] text-purple-400 font-mono">P² × C (16² × 3)</span>
                        </div>
                        <div className="glass-panel p-4 rounded-xl border border-emerald-500/30 bg-emerald-950/20">
                          <span className="text-xs text-emerald-300">Çözünürlük</span>
                          <div className="text-xl font-bold font-mono text-emerald-400 mt-1">
                            {patchifyResult.stats.original_height}×{patchifyResult.stats.original_width}
                          </div>
                          <span className="text-[10px] text-emerald-400 font-mono">RGB (3 Kanal)</span>
                        </div>
                      </div>

                      {/* 2D İnteraktif Yama Izgarası */}
                      <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4">
                        <div className="flex items-center justify-between">
                          <h4 className="text-xs font-semibold text-slate-200 font-mono uppercase tracking-wider flex items-center space-x-2">
                            <Layers className="w-4 h-4 text-fuchsia-400" />
                            <span>İnteraktif 2D Yama Izgarası ({patchifyResult.stats.grid_h} × {patchifyResult.stats.grid_w})</span>
                          </h4>
                          <span className="text-[11px] text-fuchsia-300 font-mono">
                            Seçili Yama: #{selectedPatchIndex + 1}
                          </span>
                        </div>

                        {/* Izgara Matrisi */}
                        <div className="p-4 rounded-xl bg-slate-950/80 border border-slate-800 flex flex-col items-center justify-center">
                          <div
                            className="grid gap-1 max-w-sm w-full aspect-square"
                            style={{
                              gridTemplateColumns: `repeat(${patchifyResult.stats.grid_w}, minmax(0, 1fr))`
                            }}
                          >
                            {Array.from({ length: patchifyResult.stats.num_patches }).map((_, idx) => (
                              <button
                                key={idx}
                                onClick={() => setSelectedPatchIndex(idx)}
                                title={`Yama #${idx + 1}`}
                                className={`w-full aspect-square rounded-[3px] transition-all text-[8px] flex items-center justify-center font-mono ${
                                  selectedPatchIndex === idx
                                    ? 'bg-fuchsia-500 text-white font-bold ring-2 ring-white scale-110 z-10'
                                    : (idx % 2 === 0 ? 'bg-slate-800/80 hover:bg-fuchsia-800/40 text-slate-400' : 'bg-slate-900 hover:bg-fuchsia-800/40 text-slate-400')
                                }`}
                              >
                                {idx < 9 ? `0${idx + 1}` : ''}
                              </button>
                            ))}
                          </div>
                          <p className="text-[10px] text-slate-500 font-mono mt-3">
                            💡 Her hücre görüntünün 16x16 piksellik bir bölgesini temsil eder. Üzerine tıklayarak vektörü inceleyin.
                          </p>
                        </div>
                      </div>

                      {/* Bölüm 41: Görsel Metadata Kartı */}
                      <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-3">
                        <div className="flex items-center justify-between text-xs font-semibold text-slate-300 font-mono">
                          <span className="flex items-center space-x-2">
                            <FileText className="w-4 h-4 text-cyan-400" />
                            <span>Bölüm 41: Görsel Metadata Standardı</span>
                          </span>
                          <span className="px-2 py-0.5 rounded bg-cyan-950/50 text-cyan-300 border border-cyan-500/30">
                            {patchifyResult.metadata.id}
                          </span>
                        </div>
                        <div className="grid grid-cols-2 gap-3 text-xs font-mono">
                          <div>
                            <span className="text-slate-500">Açıklama (Caption):</span>
                            <div className="text-slate-200 mt-0.5">{patchifyResult.metadata.caption}</div>
                          </div>
                          <div>
                            <span className="text-slate-500">OCR Metni:</span>
                            <div className="text-cyan-300 mt-0.5">{patchifyResult.metadata.ocr_text}</div>
                          </div>
                          <div>
                            <span className="text-slate-500">SHA256 Hash:</span>
                            <div className="text-slate-400 text-[10px] truncate">{patchifyResult.metadata.sha256}</div>
                          </div>
                          <div>
                            <span className="text-slate-500">Lisans & Belge ID:</span>
                            <div className="text-slate-400">{patchifyResult.metadata.license} • {patchifyResult.metadata.document_id}</div>
                          </div>
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* ================================================================ */}
            {/* SUBTAB 2: Vision Transformer (ViT) Encoder                       */}
            {/* ================================================================ */}
            {mmSubTab === 'vision_encoder' && (
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                <div className="lg:col-span-5 space-y-6">
                  <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4">
                    <h3 className="text-base font-semibold text-white flex items-center justify-between">
                      <span className="flex items-center space-x-2">
                        <Layers className="w-4 h-4 text-purple-400" />
                        <span>ViT Encoder Hiperparametreleri</span>
                      </span>
                      <span className="text-xs text-purple-400 font-mono">Bölüm 40</span>
                    </h3>

                    {/* Embedding Boyutu */}
                    <div className="space-y-1 text-xs">
                      <span className="text-slate-400">Görsel Embedding Boyutu (D_vision):</span>
                      <select
                        value={encoderVisionDim}
                        onChange={(e) => {
                          const dim = parseInt(e.target.value);
                          setEncoderVisionDim(dim);
                          runEncodeAndProject(dim, encoderTextDim, encoderMode, encoderDepth, encoderHeads);
                        }}
                        className="w-full px-2.5 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-white font-mono"
                      >
                        <option value="128">128 (Ultra Lightweight)</option>
                        <option value="384">384 (ViT-Small / Standard)</option>
                        <option value="768">768 (ViT-Base)</option>
                      </select>
                    </div>

                    {/* Katman Sayısı (Depth) */}
                    <div className="space-y-1 text-xs">
                      <span className="text-slate-400">Transformer Katman Sayısı (Depth): {encoderDepth} Katman</span>
                      <input
                        type="range"
                        min="2"
                        max="8"
                        step="1"
                        value={encoderDepth}
                        onChange={(e) => {
                          const d = parseInt(e.target.value);
                          setEncoderDepth(d);
                          runEncodeAndProject(encoderVisionDim, encoderTextDim, encoderMode, d, encoderHeads);
                        }}
                        className="w-full accent-purple-500 bg-slate-800 rounded-lg cursor-pointer"
                      />
                    </div>

                    {/* Dikkat Başlığı (Heads) */}
                    <div className="space-y-1 text-xs">
                      <span className="text-slate-400">Çok Başlı Dikkat (Multi-Head): {encoderHeads} Başlık</span>
                      <div className="flex gap-2">
                        {[4, 6, 8].map((h) => (
                          <button
                            key={h}
                            onClick={() => {
                              setEncoderHeads(h);
                              runEncodeAndProject(encoderVisionDim, encoderTextDim, encoderMode, encoderDepth, h);
                            }}
                            className={`px-3 py-1.5 rounded-lg text-xs font-mono transition-all ${
                              encoderHeads === h
                                ? 'bg-purple-600 text-white font-bold'
                                : 'bg-slate-800 text-slate-400 hover:bg-slate-700'
                            }`}
                          >
                            {h} Heads
                          </button>
                        ))}
                      </div>
                    </div>

                    <button
                      id="btn-run-encoder"
                      onClick={() => runEncodeAndProject(encoderVisionDim, encoderTextDim, encoderMode, encoderDepth, encoderHeads)}
                      disabled={encoderLoading}
                      className="w-full py-2.5 rounded-xl bg-purple-600 hover:bg-purple-500 text-white font-medium text-xs flex items-center justify-center space-x-2 shadow-lg shadow-purple-600/30 transition-all disabled:opacity-50"
                    >
                      {encoderLoading ? (
                        <>
                          <RefreshCw className="w-4 h-4 animate-spin" />
                          <span>ViT İleri Geçişi Yapılıyor...</span>
                        </>
                      ) : (
                        <>
                          <Play className="w-4 h-4" />
                          <span>ViT İleri Geçişini Çalıştır</span>
                        </>
                      )}
                    </button>
                  </div>

                  {/* ViT Matematiksel Akış */}
                  <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-3">
                    <h4 className="text-xs font-semibold text-purple-300 font-mono flex items-center space-x-2">
                      <Code2 className="w-4 h-4 text-purple-400" />
                      <span>ViT Pozisyonel Kodlama & Attention</span>
                    </h4>
                    <div className="p-3 rounded-xl bg-slate-950/80 border border-slate-800 font-mono text-xs text-purple-200 space-y-1.5">
                      <div className="text-white font-bold">z_0 = [x_cls; x_p¹E; ...; x_p^N E] + E_pos</div>
                      <div className="text-slate-400 text-[11px] leading-relaxed">
                        • <span className="text-purple-300">E_pos ∈ ℝ^( (N+1) × D )</span>: 2D konum bilgisini korumak için her yamaya eklenen öğrenilebilir pozisyonel vektör.<br />
                        • <span className="text-emerald-400">x_cls</span>: Tüm görseli özetleyen özel sınıflandırma belirteci.
                      </div>
                    </div>
                  </div>
                </div>

                {/* Sağ Kolon: ViT Mimarisi ve Çıktı Analizi */}
                <div className="lg:col-span-7 space-y-6">
                  {encoderResult && (
                    <div className="space-y-6">
                      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                        <div className="glass-panel p-4 rounded-xl border border-slate-800 bg-slate-900/40">
                          <span className="text-xs text-slate-400">Toplam Parametre</span>
                          <div className="text-xl font-bold font-mono text-purple-300 mt-1">
                            {(encoderResult.encoder_stats.total_parameters / 1e6).toFixed(2)}M
                          </div>
                          <span className="text-[10px] text-slate-500 font-mono">ViT Encoder Ağırlıkları</span>
                        </div>
                        <div className="glass-panel p-4 rounded-xl border border-purple-500/30 bg-purple-950/20">
                          <span className="text-xs text-purple-300">Görsel Belirteç Çıktısı</span>
                          <div className="text-xl font-bold font-mono text-purple-200 mt-1">
                            {encoderResult.tokens_summary.num_visual_tokens} Tokens
                          </div>
                          <span className="text-[10px] text-purple-400 font-mono">196 Patch + 1 [CLS]</span>
                        </div>
                        <div className="glass-panel p-4 rounded-xl border border-emerald-500/30 bg-emerald-950/20">
                          <span className="text-xs text-emerald-300">Derinlik & Başlık</span>
                          <div className="text-xl font-bold font-mono text-emerald-400 mt-1">
                            {encoderResult.encoder_stats.depth}L • {encoderResult.encoder_stats.num_heads}H
                          </div>
                          <span className="text-[10px] text-emerald-400 font-mono">Pre-LN Transformer Blokları</span>
                        </div>
                      </div>

                      {/* Mimari Akış Şeması */}
                      <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-3">
                        <h4 className="text-xs font-semibold text-slate-200 font-mono uppercase tracking-wider flex items-center space-x-2">
                          <Layers className="w-4 h-4 text-purple-400" />
                          <span>Vision Transformer İleri Geçiş Pipeline</span>
                        </h4>

                        <div className="p-4 rounded-xl bg-slate-950/80 border border-slate-800 space-y-3 text-xs font-mono">
                          <div className="flex items-center space-x-2 text-slate-300">
                            <span className="px-2 py-0.5 rounded bg-fuchsia-950 text-fuchsia-300 border border-fuchsia-500/30">1. Patch Embed</span>
                            <span>Görüntü (3, 224, 224) ➔ Yamalar (196, {encoderResult.tokens_summary.vision_dim})</span>
                          </div>
                          <div className="flex items-center space-x-2 text-slate-300">
                            <span className="px-2 py-0.5 rounded bg-purple-950 text-purple-300 border border-purple-500/30">2. Positional Add</span>
                            <span>Tokens + Pos_Embed (197, {encoderResult.tokens_summary.vision_dim})</span>
                          </div>
                          <div className="flex items-center space-x-2 text-slate-300">
                            <span className="px-2 py-0.5 rounded bg-indigo-950 text-indigo-300 border border-indigo-500/30">3. {encoderResult.encoder_stats.depth}x ViT Blocks</span>
                            <span>Multi-Head Self-Attention + GELU FFN Katmanları</span>
                          </div>
                          <div className="flex items-center space-x-2 text-emerald-400">
                            <span className="px-2 py-0.5 rounded bg-emerald-950 text-emerald-300 border border-emerald-500/30">4. Visual Tokens</span>
                            <span>LLM Projeksiyon Katmanına Hazır Vektör Dizisi ✓</span>
                          </div>
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* ================================================================ */}
            {/* SUBTAB 3: Multimodal MLP Projector                               */}
            {/* ================================================================ */}
            {mmSubTab === 'projection_aligner' && (
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                <div className="lg:col-span-5 space-y-6">
                  <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4">
                    <h3 className="text-base font-semibold text-white flex items-center justify-between">
                      <span className="flex items-center space-x-2">
                        <Zap className="w-4 h-4 text-amber-400" />
                        <span>Projeksiyon Modu & Hizalama</span>
                      </span>
                      <span className="text-xs text-amber-400 font-mono">Bölüm 40</span>
                    </h3>

                    {/* Mode Selector */}
                    <div className="space-y-2">
                      <span className="text-xs text-slate-300 font-medium">Projector Mimarisi:</span>
                      <div className="grid grid-cols-2 gap-2">
                        {[
                          { id: 'mlp', label: '2-Katmanlı MLP', desc: 'Linear + GELU + Linear (LLaVA-1.5 standardı)' },
                          { id: 'linear', label: 'Lineer Projeksiyon', desc: 'W_proj tek afin katman' }
                        ].map((m) => (
                          <button
                            key={m.id}
                            onClick={() => {
                              setEncoderMode(m.id as any);
                              runEncodeAndProject(encoderVisionDim, encoderTextDim, m.id, encoderDepth, encoderHeads);
                            }}
                            className={`p-3 rounded-xl border text-left transition-all ${
                              encoderMode === m.id
                                ? 'bg-amber-950/30 border-amber-500/40 text-amber-200'
                                : 'bg-slate-900/50 border-slate-800 text-slate-400 hover:bg-slate-800/40'
                            }`}
                          >
                            <div className="text-xs font-mono font-semibold">{m.label}</div>
                            <div className="text-[10px] text-slate-500 mt-1">{m.desc}</div>
                          </button>
                        ))}
                      </div>
                    </div>

                    {/* Boyut Eşlemesi */}
                    <div className="grid grid-cols-2 gap-3 text-xs font-mono">
                      <div className="p-3 rounded-xl bg-slate-950/60 border border-slate-800">
                        <span className="text-slate-500">Kaynak (ViT Uzayı):</span>
                        <div className="text-sm font-bold text-purple-300 mt-1">D_vis = {encoderVisionDim}</div>
                      </div>
                      <div className="p-3 rounded-xl bg-slate-950/60 border border-slate-800">
                        <span className="text-slate-500">Hedef (LLM Uzayı):</span>
                        <div className="text-sm font-bold text-amber-300 mt-1">D_text = {encoderTextDim}</div>
                      </div>
                    </div>

                    <button
                      id="btn-run-projector"
                      onClick={() => runEncodeAndProject(encoderVisionDim, encoderTextDim, encoderMode, encoderDepth, encoderHeads)}
                      disabled={encoderLoading}
                      className="w-full py-2.5 rounded-xl bg-amber-600 hover:bg-amber-500 text-white font-medium text-xs flex items-center justify-center space-x-2 shadow-lg shadow-amber-600/30 transition-all disabled:opacity-50"
                    >
                      {encoderLoading ? (
                        <>
                          <RefreshCw className="w-4 h-4 animate-spin" />
                          <span>Hizalanıyor...</span>
                        </>
                      ) : (
                        <>
                          <Play className="w-4 h-4" />
                          <span>Hizalamayı Çalıştır & Vektör Uzayını Doğrula</span>
                        </>
                      )}
                    </button>
                  </div>

                  <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-3">
                    <h4 className="text-xs font-semibold text-amber-300 font-mono flex items-center space-x-2">
                      <Lightbulb className="w-4 h-4 text-amber-400" />
                      <span>Neden MLP Projector?</span>
                    </h4>
                    <p className="text-xs text-slate-300 leading-relaxed">
                      ViT görsel özellikleri pikseller arası uzamsal bağıntılarla öğrenmiştir. LLM ise dilbilgisel ve kavramsal token ilişkilerini modeller. MLP Projector, görsel özellikleri dil modelinin anlayabileceği anlamsal uzaya doğrusal olmayan (non-linear) aktivasyonlarla eşler.
                    </p>
                  </div>
                </div>

                <div className="lg:col-span-7 space-y-6">
                  {encoderResult && (
                    <div className="space-y-6">
                      {/* Vektör Dönüşüm Analizi */}
                      <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4">
                        <h4 className="text-xs font-semibold text-slate-200 font-mono uppercase tracking-wider flex items-center space-x-2">
                          <Layers className="w-4 h-4 text-amber-400" />
                          <span>Vektör Uzayı Hizalama Raporu</span>
                        </h4>

                        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-center font-mono">
                          <div className="p-3 rounded-xl bg-slate-950/60 border border-slate-800">
                            <span className="text-[10px] text-slate-500">Girdi Normu</span>
                            <div className="text-sm font-bold text-slate-200 mt-0.5">
                              {encoderResult.projector_alignment.input_mean_norm}
                            </div>
                          </div>
                          <div className="p-3 rounded-xl bg-slate-950/60 border border-slate-800">
                            <span className="text-[10px] text-slate-500">Çıktı Normu</span>
                            <div className="text-sm font-bold text-amber-300 mt-0.5">
                              {encoderResult.projector_alignment.projected_mean_norm}
                            </div>
                          </div>
                          <div className="p-3 rounded-xl bg-slate-950/60 border border-slate-800">
                            <span className="text-[10px] text-slate-500">Genişleme Oranı</span>
                            <div className="text-sm font-bold text-purple-300 mt-0.5">
                              {encoderResult.projector_alignment.norm_expansion_ratio}x
                            </div>
                          </div>
                          <div className="p-3 rounded-xl bg-slate-950/60 border border-slate-800">
                            <span className="text-[10px] text-slate-500">Çıktı Tensörü</span>
                            <div className="text-sm font-bold text-emerald-400 mt-0.5">
                              [1, 196, {encoderResult.tokens_summary.text_dim}]
                            </div>
                          </div>
                        </div>

                        {/* Örnek Projeksiyon Vektör Kesiti */}
                        <div className="p-3.5 rounded-xl bg-slate-950/80 border border-slate-800 text-xs font-mono space-y-2">
                          <span className="text-slate-400">Projekte Edilmiş İlk Belirteç Vektör Kesiti (İlk 6 Boyut):</span>
                          <div className="text-amber-300 bg-slate-900 p-2.5 rounded-lg border border-slate-800">
                            [{encoderResult.tokens_summary.projected_sample_slice.join(', ')}]
                          </div>
                          <span className="text-[11px] text-slate-500 block">
                            Formül: {encoderResult.projector_alignment.formula}
                          </span>
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* ================================================================ */}
            {/* SUBTAB 4: VLM Chat & Visual QA Studio                            */}
            {/* ================================================================ */}
            {mmSubTab === 'vlm_chat_studio' && (
              <div className="space-y-6">
                {/* VLM Dataset Örnekleri Carousel */}
                <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-3">
                  <div className="flex items-center justify-between">
                    <h3 className="text-base font-semibold text-white flex items-center space-x-2">
                      <Eye className="w-4 h-4 text-emerald-400" />
                      <span>VLM Veri Seti Örnekleri (Bölüm 40 Standart Formatı)</span>
                    </h3>
                    <span className="text-xs text-slate-400 font-mono">5 Pedagojik Örnek</span>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-5 gap-3 pt-1">
                    {vlmSamples.map((s: any) => (
                      <button
                        key={s.id}
                        onClick={() => {
                          setSelectedVlmSampleId(s.id);
                          // Default soruyu güncelle
                          let q = '';
                          for (const m of s.messages) {
                            if (m.role === 'user') {
                              for (const c of m.content) {
                                if (c.type === 'text') q = c.text;
                              }
                            }
                          }
                          setCustomVqaQuestion(q);
                          runVqaGenerate(s.id, q);
                        }}
                        className={`p-3 rounded-xl border text-left transition-all ${
                          selectedVlmSampleId === s.id
                            ? 'bg-emerald-950/40 border-emerald-500/50 text-white shadow-md shadow-emerald-950/20'
                            : 'bg-slate-900/60 border-slate-800 text-slate-400 hover:bg-slate-800/40 hover:text-slate-200'
                        }`}
                      >
                        <div className="font-mono text-xs font-bold text-emerald-400">{s.id}</div>
                        <div className="text-[11px] font-medium mt-1 truncate">{s.metadata?.caption || 'VLM Örneği'}</div>
                        <div className="text-[9px] text-slate-500 font-mono mt-1">{s.images?.[0]}</div>
                      </button>
                    ))}
                  </div>
                </div>

                {/* Soru Girişi ve Görsel QA Çıkarımı */}
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                  {/* Sol Kolon: Görsel ve Soru Formu */}
                  <div className="lg:col-span-5 space-y-4">
                    <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-4">
                      <div className="space-y-1">
                        <span className="text-xs text-slate-400 font-mono">Görsel Soru (Visual Prompt):</span>
                        <textarea
                          rows={3}
                          value={customVqaQuestion}
                          onChange={(e) => setCustomVqaQuestion(e.target.value)}
                          className="w-full p-3 rounded-xl bg-slate-900 border border-slate-800 text-xs text-white placeholder-slate-500 font-sans focus:outline-none focus:border-emerald-500/50"
                          placeholder="Görselle ilgili soru sorun..."
                        />
                      </div>

                      <button
                        id="btn-run-vqa"
                        onClick={() => runVqaGenerate(selectedVlmSampleId, customVqaQuestion)}
                        disabled={vqaLoading || !customVqaQuestion.trim()}
                        className="w-full py-2.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white font-medium text-xs flex items-center justify-center space-x-2 shadow-lg shadow-emerald-600/30 transition-all disabled:opacity-50"
                      >
                        {vqaLoading ? (
                          <>
                            <RefreshCw className="w-4 h-4 animate-spin" />
                            <span>Çok Modlu Çıkarım Yapılıyor...</span>
                          </>
                        ) : (
                          <>
                            <Play className="w-4 h-4" />
                            <span>Çok Modlu Yanıt Üret (VLM Inference)</span>
                          </>
                        )}
                      </button>
                    </div>

                    {/* Aktif Görsel Metadata Bilgisi */}
                    {vqaResult?.metadata && (
                      <div className="glass-panel p-4 rounded-xl border border-slate-800 space-y-2 text-xs font-mono">
                        <div className="text-slate-400 font-bold">Görsel Bağlamı:</div>
                        <div className="text-slate-300 text-[11px]">{vqaResult.metadata.caption}</div>
                        <div className="text-cyan-400 text-[10px]">OCR İzleri: {vqaResult.metadata.ocr_text}</div>
                      </div>
                    )}
                  </div>

                  {/* Sağ Kolon: Grounded vs Blind Yanıt Karşılaştırması */}
                  <div className="lg:col-span-7 space-y-4">
                    {vqaResult?.result && (
                      <div className="space-y-4">
                        {/* Metrikler Rozeti */}
                        <div className="grid grid-cols-2 gap-3 text-center font-mono">
                          <div className="p-3 rounded-xl bg-emerald-950/20 border border-emerald-500/30">
                            <span className="text-[10px] text-emerald-400">Görsel Doğruluk (Grounding)</span>
                            <div className="text-lg font-bold text-emerald-300 mt-0.5">
                              %{(vqaResult.result.stats.visual_grounding_score * 100).toFixed(1)}
                            </div>
                          </div>
                          <div className="p-3 rounded-xl bg-purple-950/20 border border-purple-500/30">
                            <span className="text-[10px] text-purple-400">Halüsinasyon Azaltımı</span>
                            <div className="text-lg font-bold text-purple-300 mt-0.5">
                              %{vqaResult.result.stats.hallucination_reduction_pct}
                            </div>
                          </div>
                        </div>

                        {/* Multimodal Grounded Yanıt */}
                        <div className="p-4 rounded-2xl bg-slate-900/80 border border-emerald-500/40 space-y-2">
                          <div className="flex items-center justify-between">
                            <span className="text-xs font-mono font-bold text-emerald-400 flex items-center space-x-1.5">
                              <CheckCircle2 className="w-4 h-4" />
                              <span>Multimodal VLM Yanıtı (Görsel Belirteçler Dahil)</span>
                            </span>
                            <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300">
                              {vqaResult.result.stats.total_tokens} Tokens
                            </span>
                          </div>
                          <p className="text-xs text-slate-200 leading-relaxed font-sans">
                            {vqaResult.result.multimodal_grounded_answer}
                          </p>
                          <div className="text-[11px] font-mono text-emerald-300 bg-emerald-950/40 p-2 rounded-lg border border-emerald-500/20">
                            🔍 <span className="font-bold">Görsel Kanıt:</span> {vqaResult.result.visual_evidence}
                          </div>
                        </div>

                        {/* Kör Yanıt (Text-Only / Hallucination Baseline) */}
                        <div className="p-4 rounded-2xl bg-slate-950/60 border border-rose-500/30 space-y-2">
                          <span className="text-xs font-mono font-bold text-rose-400 flex items-center space-x-1.5">
                            <AlertTriangle className="w-4 h-4" />
                            <span>Kör Model Yanıtı (Text-Only Baseline - Halüsinasyon Riski)</span>
                          </span>
                          <p className="text-xs text-slate-400 leading-relaxed font-sans">
                            {vqaResult.result.text_only_blind_answer}
                          </p>
                          <span className="text-[10px] text-rose-400 font-mono block">
                            ⚠ Görsel modalite desteği olmadan model diyagramın gerçek içeriğini göremez ve yüzeysel genelleme yapar.
                          </span>
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              </div>
            )}
          </div>
  );
}
