'use client';

import React from 'react';
import {
  CheckCircle2,
  Database,
  FileCheck,
  FileText,
  Hash,
  Layers,
  Play,
  RefreshCw,
  Scissors,
  ShieldCheck,
  Split,
  Table,
  Upload
} from 'lucide-react';

export function DataLabTab({ ctx }: { ctx: any }) {
  const {
    canonicalLoading,
    canonicalPedagogy,
    canonicalRecords,
    cleanerInput,
    cleanerResult,
    dataLabTab,
    handleBuildCanonical,
    handleCleanPreview,
    handleCompileSplits,
    handleFileUpload,
    handleIngestText,
    ingestFilename,
    ingestLoading,
    ingestText,
    ingestedFiles,
    lastPedagogy,
    lastRecord,
    loadFiles,
    selectedFile,
    setCleanerInput,
    setDataLabTab,
    setIngestFilename,
    setIngestText,
    setSelectedFile,
    setTrainRatio,
    splitLoading,
    splitResult,
    trainRatio,
  } = ctx;

  return (
          <div className="space-y-6">
            {/* Data Lab Header Banner */}
            <div className="relative overflow-hidden rounded-2xl glass-panel p-6 sm:p-8 border border-slate-800">
              <div className="relative z-10 max-w-3xl space-y-2">
                <div className="inline-flex items-center space-x-2 text-xs font-semibold px-2.5 py-1 rounded-full bg-cyan-500/10 text-cyan-400 border border-cyan-500/20">
                  <Database className="w-3.5 h-3.5" />
                  <span>Faz 1 & Faz 2: Data Lab & Canonical Dataset Engine</span>
                </div>
                <h2 className="text-2xl sm:text-3xl font-extrabold text-white">
                  Ham Veriden <span className="bg-gradient-to-r from-cyan-400 via-indigo-300 to-emerald-400 bg-clip-text text-transparent">Canonical Dataset & Bölümlemeye</span>
                </h2>
                <p className="text-sm text-slate-300 leading-relaxed">
                  Modelden bağımsız evrensel veri altyapısı: Ham veri korunur, PII temizlenir, MinHash ile tekrarlar elenir, Parquet formatında Canonical Dataset üretilir ve Train/Val/Test bölümleri sızdırmaz şekilde ayrılır.
                </p>
              </div>
            </div>

            {/* Data Lab Sub Navigation */}
            <div className="flex items-center space-x-3 border-b border-slate-800 pb-3">
              <button
                onClick={() => setDataLabTab('ingest')}
                className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-sm font-medium transition-all ${
                  dataLabTab === 'ingest'
                    ? 'bg-cyan-600 text-white shadow-lg shadow-cyan-600/30'
                    : 'text-slate-400 hover:text-white hover:bg-slate-900'
                }`}
              >
                <Upload className="w-4 h-4" />
                <span>1. Ham Veri Alımı (Ingest)</span>
              </button>
              <button
                onClick={() => setDataLabTab('canonical')}
                className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-sm font-medium transition-all ${
                  dataLabTab === 'canonical'
                    ? 'bg-indigo-600 text-white shadow-lg shadow-indigo-600/30'
                    : 'text-slate-400 hover:text-white hover:bg-slate-900'
                }`}
              >
                <Layers className="w-4 h-4" />
                <span>2. Canonical Dataset & Split Engine</span>
              </button>
              <button
                onClick={() => setDataLabTab('cleaner')}
                className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-sm font-medium transition-all ${
                  dataLabTab === 'cleaner'
                    ? 'bg-emerald-600 text-white shadow-lg shadow-emerald-600/30'
                    : 'text-slate-400 hover:text-white hover:bg-slate-900'
                }`}
              >
                <Scissors className="w-4 h-4" />
                <span>3. Canlı Temizleme & PII Laboratuvarı</span>
              </button>
            </div>

            {/* 1. INGEST SUB-TAB */}
            {dataLabTab === 'ingest' && (
              <div className="space-y-6">
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                  {/* Ingestion Input Form */}
                  <div className="lg:col-span-6 space-y-6">
                    <div className="glass-panel rounded-2xl p-6 border border-slate-800 space-y-4">
                      <h3 className="font-bold text-white text-base flex items-center space-x-2">
                        <FileText className="w-4 h-4 text-cyan-400" />
                        <span>Metin Girişi ile Alım</span>
                      </h3>
                      
                      <div className="space-y-3">
                        <div>
                          <label className="text-xs text-slate-400 block mb-1">Dosya Adı</label>
                          <input
                            type="text"
                            value={ingestFilename}
                            onChange={(e) => setIngestFilename(e.target.value)}
                            className="w-full bg-slate-900 border border-slate-700/80 rounded-xl px-3.5 py-2 text-sm text-white font-mono focus:outline-none focus:border-cyan-500"
                          />
                        </div>
                        <div>
                          <label className="text-xs text-slate-400 block mb-1">Ham Metin İçeriği</label>
                          <textarea
                            rows={4}
                            value={ingestText}
                            onChange={(e) => setIngestText(e.target.value)}
                            className="w-full bg-slate-900 border border-slate-700/80 rounded-xl px-3.5 py-2 text-sm text-white font-mono focus:outline-none focus:border-cyan-500"
                            placeholder="Alınacak ham metni buraya yazın..."
                          />
                        </div>
                        <button
                          onClick={handleIngestText}
                          disabled={ingestLoading}
                          className="w-full py-2.5 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white font-medium text-sm transition-all flex items-center justify-center space-x-2 shadow-lg shadow-cyan-600/30"
                        >
                          <Play className="w-4 h-4 fill-white" />
                          <span>{ingestLoading ? 'Alınıyor...' : 'Ham Veriyi Al (Ingest)'}</span>
                        </button>
                      </div>
                    </div>

                    <div className="glass-panel rounded-2xl p-6 border border-slate-800 space-y-3">
                      <h3 className="font-bold text-white text-base flex items-center space-x-2">
                        <Upload className="w-4 h-4 text-indigo-400" />
                        <span>Dosya Yükleme (PDF, TXT, MD, CSV)</span>
                      </h3>
                      <div className="border-2 border-dashed border-slate-700 hover:border-indigo-500 rounded-xl p-6 text-center transition-all bg-slate-900/40">
                        <input
                          type="file"
                          id="file-upload"
                          onChange={handleFileUpload}
                          className="hidden"
                          accept=".txt,.md,.csv,.pdf"
                        />
                        <label htmlFor="file-upload" className="cursor-pointer block space-y-2">
                          <Upload className="w-8 h-8 text-indigo-400 mx-auto" />
                          <span className="text-xs text-slate-300 block font-medium">
                            Dosya seçmek için tıklayın (.txt, .md, .csv, .pdf)
                          </span>
                          <span className="text-[11px] text-slate-500 block">
                            SHA-256 otomatik hesaplanıp raw/ havuzuna mühürlenir
                          </span>
                        </label>
                      </div>
                    </div>
                  </div>

                  {/* Feedback */}
                  <div className="lg:col-span-6 space-y-6">
                    {lastPedagogy && lastRecord ? (
                      <div className="glass-panel rounded-2xl p-6 border border-cyan-500/40 space-y-5 bg-cyan-950/20">
                        <div className="flex items-center justify-between border-b border-cyan-800/40 pb-3">
                          <div className="flex items-center space-x-2">
                            <FileCheck className="w-5 h-5 text-cyan-400" />
                            <h3 className="font-bold text-white text-base">{lastPedagogy.title}</h3>
                          </div>
                          <span className="text-xs px-2.5 py-0.5 rounded-full bg-cyan-500/20 text-cyan-300 font-mono font-bold">
                            {lastRecord.id}
                          </span>
                        </div>

                        <div className="space-y-3 text-xs">
                          <div className="p-3 rounded-xl bg-black/40 border border-slate-800 space-y-1">
                            <span className="font-bold text-cyan-300 block">📌 Ne Yapıldı?</span>
                            <p className="text-slate-300">{lastPedagogy.what_done}</p>
                          </div>

                          <div className="p-3 rounded-xl bg-black/40 border border-slate-800 space-y-1">
                            <span className="font-bold text-amber-300 block">🎯 Neden Yapıldı? (Pedagojik Gerekçe)</span>
                            <p className="text-slate-300 leading-relaxed">{lastPedagogy.why_done}</p>
                          </div>

                          <div className="p-3 rounded-xl bg-black/40 border border-slate-800 space-y-1">
                            <span className="font-bold text-emerald-300 flex items-center space-x-1">
                              <ShieldCheck className="w-3.5 h-3.5" />
                              <span>SHA-256 Checksum (Bütünlük Mührü)</span>
                            </span>
                            <p className="font-mono text-[11px] text-slate-400 break-all bg-black/60 p-2 rounded">
                              {lastRecord.sha256}
                            </p>
                          </div>

                          <div className="grid grid-cols-2 gap-3 font-mono text-[11px]">
                            <div className="p-2.5 rounded-lg bg-black/30 border border-slate-800">
                              <span className="text-slate-500 block">Data Lineage</span>
                              <span className="text-indigo-300">{lastPedagogy.lineage_step}</span>
                            </div>
                            <div className="p-2.5 rounded-lg bg-black/30 border border-slate-800">
                              <span className="text-slate-500 block">Donanım / I/O</span>
                              <span className="text-rose-300">{lastPedagogy.hardware_aspect}</span>
                            </div>
                          </div>
                        </div>
                      </div>
                    ) : (
                      <div className="glass-panel rounded-2xl p-10 border border-slate-800 text-center text-slate-500 space-y-3">
                        <Database className="w-10 h-10 mx-auto text-slate-600" />
                        <p className="text-sm">
                          Soldaki panelden bir metin veya dosya alımı yapın.<br />
                          Burada dosyanın SHA-256 parmak izi, data lineage adımı ve pedagojik açıklaması görüntülenecektir.
                        </p>
                      </div>
                    )}
                  </div>
                </div>

                {/* Manifest Table */}
                <div className="glass-panel rounded-2xl p-6 border border-slate-800 space-y-4">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center space-x-2">
                      <Hash className="w-4 h-4 text-indigo-400" />
                      <h3 className="font-bold text-white text-base">
                        Manifest Kayıtları (datasets/manifest/files.json)
                      </h3>
                      <span className="text-xs px-2 py-0.5 rounded-full bg-slate-800 text-slate-400 font-mono">
                        {ingestedFiles.length} Dosya
                      </span>
                    </div>
                    <button
                      onClick={loadFiles}
                      className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 transition-all text-xs flex items-center space-x-1"
                    >
                      <RefreshCw className="w-3.5 h-3.5" />
                      <span>Yenile</span>
                    </button>
                  </div>

                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs font-mono">
                      <thead>
                        <tr className="border-b border-slate-800 text-slate-400">
                          <th className="pb-3 font-semibold">ID</th>
                          <th className="pb-3 font-semibold">Dosya Adı</th>
                          <th className="pb-3 font-semibold">Tip</th>
                          <th className="pb-3 font-semibold">Boyut</th>
                          <th className="pb-3 font-semibold">Kelime / Karakter</th>
                          <th className="pb-3 font-semibold">SHA-256 Hash</th>
                          <th className="pb-3 font-semibold">Durum</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/60">
                        {ingestedFiles.map((file: any) => (
                          <tr
                            key={file.id}
                            onClick={() => setSelectedFile(file)}
                            className="hover:bg-slate-800/40 cursor-pointer transition-colors"
                          >
                            <td className="py-3 text-cyan-400 font-bold">{file.id}</td>
                            <td className="py-3 text-white">{file.filename}</td>
                            <td className="py-3 text-slate-400">{file.media_type} ({file.extension})</td>
                            <td className="py-3 text-slate-300">{file.size_bytes} B</td>
                            <td className="py-3 text-slate-300">{file.word_count} kelime</td>
                            <td className="py-3 text-slate-500">{file.sha256.substring(0, 16)}...</td>
                            <td className="py-3">
                              <span className="px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 text-[10px]">
                                MÜHÜRLÜ
                              </span>
                            </td>
                          </tr>
                        ))}
                        {ingestedFiles.length === 0 && (
                          <tr>
                            <td colSpan={7} className="py-6 text-center text-slate-500">
                              Henüz hiçbir dosya alınmadı. Yukarıdan ilk dosyanızı sisteme yükleyin.
                            </td>
                          </tr>
                        )}
                      </tbody>
                    </table>
                  </div>

                  {selectedFile && (
                    <div className="p-4 rounded-xl bg-black/40 border border-slate-800 space-y-2 mt-4">
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-bold text-indigo-300 font-mono">
                          Seçili Dosya Önizleme: {selectedFile.filename} ({selectedFile.id})
                        </span>
                        <span className="text-slate-500 font-mono">{selectedFile.relative_path}</span>
                      </div>
                      <pre className="text-xs font-mono text-slate-300 bg-black/60 p-3 rounded-lg overflow-x-auto whitespace-pre-wrap max-h-48">
                        {selectedFile.extracted_preview || 'Önizleme metni yok.'}
                      </pre>
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* 2. CANONICAL DATASET & COMPILER SUB-TAB (Faz 2) */}
            {dataLabTab === 'canonical' && (
              <div className="space-y-6">
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                  {/* Canonical Builder Card */}
                  <div className="glass-panel rounded-2xl p-6 border border-slate-800 space-y-4">
                    <h3 className="font-bold text-white text-base flex items-center space-x-2">
                      <Layers className="w-4 h-4 text-indigo-400" />
                      <span>Canonical Dataset Üretici (Clean + PII + Dedup)</span>
                    </h3>
                    <p className="text-xs text-slate-400">
                      Manifest kayıtlı ham belgeleri alır; HTML ve kontrol karakterlerini ayıklar, PII verilerini maskeler, MinHash ile tekrarları eler ve `datasets/normalized/canonical.parquet` dosyasını üretir.
                    </p>
                    <div className="pt-2">
                      <button
                        onClick={handleBuildCanonical}
                        disabled={canonicalLoading}
                        className="w-full py-3 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white font-medium text-sm transition-all flex items-center justify-center space-x-2 shadow-lg shadow-indigo-600/30"
                      >
                        <RefreshCw className={`w-4 h-4 ${canonicalLoading ? 'animate-spin' : ''}`} />
                        <span>{canonicalLoading ? 'Derleniyor...' : 'Canonical Dataset Üret (Parquet / JSONL)'}</span>
                      </button>
                    </div>
                  </div>

                  {/* Split Compiler Card */}
                  <div className="glass-panel rounded-2xl p-6 border border-slate-800 space-y-4">
                    <h3 className="font-bold text-white text-base flex items-center space-x-2">
                      <Split className="w-4 h-4 text-emerald-400" />
                      <span>Train / Validation / Test Bölümleyici</span>
                    </h3>
                    <p className="text-xs text-slate-400">
                      Veri sızıntısını (Data Leakage) önleyerek Canonical Dataset&apos;i deterministik seed (42) ile Train (%{(trainRatio * 100).toFixed(0)}), Val, Test bölümlerine ayırır.
                    </p>
                    <div className="space-y-3 pt-1">
                      <div className="flex justify-between text-xs font-mono">
                        <span className="text-slate-400">Train Oranı:</span>
                        <span className="text-emerald-400 font-bold">{(trainRatio * 100).toFixed(0)}%</span>
                      </div>
                      <input
                        type="range"
                        min="0.5"
                        max="0.9"
                        step="0.05"
                        value={trainRatio}
                        onChange={(e) => setTrainRatio(Number(e.target.value))}
                        className="w-full accent-emerald-500 cursor-pointer"
                      />
                      <button
                        onClick={handleCompileSplits}
                        disabled={splitLoading || canonicalRecords.length === 0}
                        className="w-full py-2.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 disabled:bg-slate-800 text-white font-medium text-sm transition-all flex items-center justify-center space-x-2 shadow-lg shadow-emerald-600/30"
                      >
                        <Play className="w-4 h-4 fill-white" />
                        <span>{splitLoading ? 'Bölünüyor...' : 'Bölümleri Derle (datasets/splits/)'}</span>
                      </button>
                    </div>
                  </div>
                </div>

                {/* Pedagogy Card */}
                {canonicalPedagogy && (
                  <div className="glass-panel rounded-2xl p-6 border border-indigo-500/40 bg-indigo-950/20 space-y-3 text-xs">
                    <div className="flex items-center space-x-2 border-b border-indigo-800/40 pb-2">
                      <CheckCircle2 className="w-4 h-4 text-indigo-400" />
                      <h4 className="font-bold text-white text-sm">{canonicalPedagogy.title}</h4>
                    </div>
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                      <div className="space-y-1">
                        <span className="font-semibold text-indigo-300 block">📌 Ne Yapıldı?</span>
                        <p className="text-slate-300">{canonicalPedagogy.what_done}</p>
                      </div>
                      <div className="space-y-1">
                        <span className="font-semibold text-emerald-300 block">🎯 Neden Yapıldı?</span>
                        <p className="text-slate-300">{canonicalPedagogy.why_done}</p>
                      </div>
                    </div>
                    <div className="flex flex-wrap gap-4 pt-2 font-mono text-[11px] text-slate-400 border-t border-indigo-800/40">
                      <span>{canonicalPedagogy.clean_metrics}</span>
                      <span>•</span>
                      <span>{canonicalPedagogy.dedup_metrics}</span>
                      <span>•</span>
                      <span className="text-indigo-300">{canonicalPedagogy.storage}</span>
                    </div>
                  </div>
                )}

                {/* Splits Result Card */}
                {splitResult && (
                  <div className="glass-panel rounded-2xl p-5 border border-emerald-500/40 bg-emerald-950/20 space-y-2 text-xs font-mono">
                    <div className="flex items-center justify-between">
                      <span className="font-bold text-emerald-300 text-sm">✅ Sızdırmaz Bölümleme Başarılı</span>
                      <span className="text-slate-400">Seed: {splitResult.seed}</span>
                    </div>
                    <div className="grid grid-cols-3 gap-3 pt-2">
                      <div className="p-2.5 rounded-lg bg-black/40 border border-slate-800 text-center">
                        <span className="text-slate-400 block text-[11px]">Train Set</span>
                        <span className="text-emerald-400 font-bold text-base">{splitResult.train_count}</span>
                      </div>
                      <div className="p-2.5 rounded-lg bg-black/40 border border-slate-800 text-center">
                        <span className="text-slate-400 block text-[11px]">Validation Set</span>
                        <span className="text-cyan-400 font-bold text-base">{splitResult.val_count}</span>
                      </div>
                      <div className="p-2.5 rounded-lg bg-black/40 border border-slate-800 text-center">
                        <span className="text-slate-400 block text-[11px]">Test Set</span>
                        <span className="text-amber-400 font-bold text-base">{splitResult.test_count}</span>
                      </div>
                    </div>
                  </div>
                )}

                {/* Canonical Records Table */}
                <div className="glass-panel rounded-2xl p-6 border border-slate-800 space-y-4">
                  <div className="flex items-center justify-between">
                    <h4 className="font-bold text-white text-base flex items-center space-x-2">
                      <Database className="w-4 h-4 text-indigo-400" />
                      <span>Canonical Korpus (datasets/normalized/canonical.parquet)</span>
                    </h4>
                    <span className="text-xs px-2 py-0.5 rounded-full bg-indigo-500/20 text-indigo-300 font-mono">
                      {canonicalRecords.length} Örnek
                    </span>
                  </div>

                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs font-mono">
                      <thead>
                        <tr className="border-b border-slate-800 text-slate-400">
                          <th className="pb-3 font-semibold">Canonical ID</th>
                          <th className="pb-3 font-semibold">Kaynak ID</th>
                          <th className="pb-3 font-semibold">Temiz Metin</th>
                          <th className="pb-3 font-semibold">Kelime / Karakter</th>
                          <th className="pb-3 font-semibold">PII Maskeli?</th>
                          <th className="pb-3 font-semibold">Format</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/60">
                        {canonicalRecords.map((rec: any) => (
                          <tr key={rec.id} className="hover:bg-slate-800/40">
                            <td className="py-3 text-indigo-400 font-bold">{rec.id}</td>
                            <td className="py-3 text-cyan-400">{rec.source_id}</td>
                            <td className="py-3 text-slate-200 max-w-md truncate">{rec.text}</td>
                            <td className="py-3 text-slate-300">{rec.word_count} w / {rec.char_count} c</td>
                            <td className="py-3">
                              <span className={`px-2 py-0.5 rounded text-[10px] ${rec.pii_redacted ? 'bg-amber-500/20 text-amber-300' : 'bg-slate-800 text-slate-400'}`}>
                                {rec.pii_redacted ? 'PII MASKELİ' : 'TEMİZ'}
                              </span>
                            </td>
                            <td className="py-3 text-emerald-400 font-bold">Parquet</td>
                          </tr>
                        ))}
                        {canonicalRecords.length === 0 && (
                          <tr>
                            <td colSpan={6} className="py-6 text-center text-slate-500">
                              Henüz Canonical Dataset derlenmedi. Yukarıdaki &quot;Canonical Dataset Üret&quot; butonuna basın.
                            </td>
                          </tr>
                        )}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            )}

            {/* 3. CLEANER LIVE LAB SUB-TAB (Faz 2) */}
            {dataLabTab === 'cleaner' && (
              <div className="space-y-6">
                <div className="glass-panel rounded-2xl p-6 border border-slate-800 space-y-4">
                  <div>
                    <h3 className="text-lg font-bold text-white flex items-center space-x-2">
                      <Scissors className="w-5 h-5 text-emerald-400" />
                      <span>Canlı Metin Temizleme ve PII Maskeleme Simülatörü</span>
                    </h3>
                    <p className="text-xs text-slate-400">
                      HTML etiketlerini, çoklu boşlukları/satırları temizleme ve TCKN, E-posta, Telefon, IP adreslerini maskeleme test alanı
                    </p>
                  </div>

                  <div className="space-y-3">
                    <textarea
                      rows={4}
                      value={cleanerInput}
                      onChange={(e) => setCleanerInput(e.target.value)}
                      className="w-full bg-slate-900 border border-slate-700/80 rounded-xl px-4 py-3 text-sm text-white font-mono focus:outline-none focus:border-emerald-500"
                      placeholder="Test edilecek kirli metni yazın..."
                    />
                    <div className="flex justify-end">
                      <button
                        onClick={handleCleanPreview}
                        className="px-6 py-2.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white font-medium text-sm transition-all flex items-center space-x-2 shadow-lg shadow-emerald-600/30"
                      >
                        <Play className="w-4 h-4 fill-white" />
                        <span>Filtrele & Maskele</span>
                      </button>
                    </div>
                  </div>
                </div>

                {cleanerResult && (
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                    {/* Cleaned Diff */}
                    <div className="glass-panel rounded-2xl p-6 border border-slate-800 space-y-4">
                      <div className="flex items-center justify-between border-b border-slate-800 pb-3">
                        <span className="font-bold text-white text-sm">Temizlenmiş & Maskelenmiş Çıktı</span>
                        <span className="text-xs text-emerald-400 font-mono">
                          -%{cleanerResult.cleaning_stats.reduction_percentage} Küçülme
                        </span>
                      </div>
                      <pre className="text-xs font-mono text-emerald-200 bg-black/60 p-4 rounded-xl whitespace-pre-wrap">
                        {cleanerResult.final_redacted_text}
                      </pre>
                    </div>

                    {/* Detected PII Badges */}
                    <div className="glass-panel rounded-2xl p-6 border border-slate-800 space-y-4">
                      <div className="flex items-center justify-between border-b border-slate-800 pb-3">
                        <span className="font-bold text-white text-sm">Tespit Edilen PII Varlıkları</span>
                        <span className="text-xs text-amber-400 font-mono">
                          {cleanerResult.pii_stats.detected_count} Hassas Veri
                        </span>
                      </div>

                      <div className="space-y-2">
                        {cleanerResult.pii_stats.entities.map((ent: any, idx: number) => (
                          <div
                            key={idx}
                            className="p-3 rounded-lg bg-slate-900/80 border border-slate-800 flex items-center justify-between text-xs font-mono"
                          >
                            <span className="px-2 py-0.5 rounded bg-amber-500/20 text-amber-300 font-bold">
                              {ent.type}
                            </span>
                            <span className="text-slate-400">{ent.match}</span>
                            <span className="text-emerald-400">Maskelendi</span>
                          </div>
                        ))}
                        {cleanerResult.pii_stats.entities.length === 0 && (
                          <div className="text-slate-500 text-xs text-center py-6">
                            Hiçbir kişisel veri (PII) tespit edilmedi. Metin güvenli.
                          </div>
                        )}
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
  );
}
