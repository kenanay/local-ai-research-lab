'use client';

import React from 'react';
import { MathFormula } from '@/components/MathFormula';
import {
  Binary,
  BookOpen,
  CheckCircle2,
  Code2,
  HardDrive,
  Info
} from 'lucide-react';

export function JourneyTab({ ctx }: { ctx: any }) {
  const {
    selectedStage,
    setSelectedStage,
    stages,
  } = ctx;

  return (
          <div className="space-y-6">
            <div className="relative overflow-hidden rounded-2xl glass-panel p-6 sm:p-8 border border-slate-800">
              <div className="absolute top-0 right-0 w-96 h-96 bg-indigo-500/10 rounded-full blur-3xl pointer-events-none -mr-20 -mt-20" />
              <div className="relative z-10 max-w-3xl space-y-3">
                <div className="inline-flex items-center space-x-2 text-xs font-semibold px-2.5 py-1 rounded-full bg-indigo-500/10 text-indigo-400 border border-indigo-500/20">
                  <BookOpen className="w-3.5 h-3.5" />
                  <span>Aşama Aşama AI Sistemleri Yaşam Döngüsü</span>
                </div>
                <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-white">
                  Ham Veriden Model Servisine: <span className="bg-gradient-to-r from-indigo-400 to-cyan-300 bg-clip-text text-transparent">Uygulamalı Öğrenme Yolu</span>
                </h1>
                <p className="text-sm sm:text-base text-slate-300 leading-relaxed">
                  Hiçbir kritik yapay zeka kavramı kara kutu bırakılmaz. Veri formatından tokenizasyona, GEMM matris çarpımından MHA attention mekanizmasına kadar her adım matematiksel formülü, kaynak kodu ve donanım etkileşimiyle açıklanır.
                </p>
              </div>

              <div className="mt-6 pt-6 border-t border-slate-800/80 flex items-center justify-between text-xs text-slate-400 overflow-x-auto gap-4">
                <span className="font-medium text-slate-300 flex items-center space-x-1.5 whitespace-nowrap">
                  <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                  <span>Toplam 10 Aşama Tanımlı</span>
                </span>
                <div className="flex items-center space-x-1 font-mono text-[11px] whitespace-nowrap">
                  <span className="text-indigo-400">Veri Ingestion</span>
                  <span>→</span>
                  <span className="text-cyan-400">Tokenizer</span>
                  <span>→</span>
                  <span className="text-amber-400">Attention</span>
                  <span>→</span>
                  <span className="text-emerald-400">Transformer</span>
                  <span>→</span>
                  <span className="text-purple-400">Inference</span>
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
              <div className="lg:col-span-5 space-y-3">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 px-1">
                  Öğrenme Yolculuğu Adımları ({stages.length})
                </h3>
                <div className="space-y-2.5 max-h-[640px] overflow-y-auto pr-1">
                  {stages.map((stage: any) => {
                    const isSelected = selectedStage?.id === stage.id;
                    return (
                      <div
                        key={stage.id}
                        onClick={() => setSelectedStage(stage)}
                        className={`p-4 rounded-xl cursor-pointer transition-all border ${
                          isSelected
                            ? 'glass-panel-glow bg-indigo-950/30 border-indigo-500/50'
                            : 'glass-panel border-slate-800/80 hover:border-slate-700 hover:bg-slate-900/60'
                        }`}
                      >
                        <div className="flex items-start justify-between">
                          <div className="space-y-1">
                            <div className="flex items-center space-x-2">
                              <span className="text-xs font-bold text-indigo-400 font-mono">
                                #{String(stage.id).padStart(2, '0')}
                              </span>
                              <span className="text-xs px-2 py-0.5 rounded-full bg-slate-800 text-slate-300 font-medium">
                                {stage.category}
                              </span>
                            </div>
                            <h4 className="font-semibold text-sm text-slate-100">
                              {stage.title}
                            </h4>
                          </div>
                          <span className="text-[11px] text-slate-500 font-mono">
                            {stage.difficulty}
                          </span>
                        </div>
                        <p className="text-xs text-slate-400 mt-2 line-clamp-2">
                          {stage.summary}
                        </p>
                      </div>
                    );
                  })}
                </div>
              </div>

              <div className="lg:col-span-7">
                {selectedStage ? (
                  <div className="glass-panel rounded-2xl p-6 sm:p-7 border border-slate-800 space-y-6 sticky top-24">
                    <div className="flex items-start justify-between border-b border-slate-800 pb-4">
                      <div>
                        <div className="flex items-center space-x-2 text-xs font-mono text-indigo-400">
                          <span>AŞAMA {selectedStage.id}</span>
                          <span>•</span>
                          <span>{selectedStage.category}</span>
                        </div>
                        <h2 className="text-xl font-bold text-white mt-1">
                          {selectedStage.title}
                        </h2>
                      </div>
                      <span className="text-xs px-2.5 py-1 rounded-md bg-indigo-500/20 text-indigo-300 border border-indigo-500/30 font-medium">
                        {selectedStage.difficulty}
                      </span>
                    </div>

                    <div className="grid grid-cols-1 gap-4">
                      <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800/80 space-y-2">
                        <div className="flex items-center space-x-2 text-xs font-semibold text-cyan-400">
                          <Info className="w-4 h-4" />
                          <span>1. Ne Yapıyoruz & Neden Yapıyoruz?</span>
                        </div>
                        <p className="text-xs sm:text-sm text-slate-300 leading-relaxed">
                          {selectedStage.summary}
                        </p>
                      </div>

                      <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800/80 space-y-2">
                        <div className="flex items-center space-x-2 text-xs font-semibold text-amber-400">
                          <Binary className="w-4 h-4" />
                          <span>2. Matematiksel & Algoritmik Formül</span>
                        </div>
                        <div className="p-3 rounded-lg bg-black/40 text-sm text-amber-200 border border-amber-500/20 overflow-x-auto">
                          <MathFormula formula={selectedStage.formula} displayMode />
                        </div>
                      </div>

                      <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800/80 space-y-2">
                        <div className="flex items-center space-x-2 text-xs font-semibold text-rose-400">
                          <HardDrive className="w-4 h-4" />
                          <span>3. Donanım & Bellek Seviyesinde Ne Oluyor?</span>
                        </div>
                        <p className="text-xs sm:text-sm text-slate-300">
                          {selectedStage.hardware}
                        </p>
                      </div>

                      <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800/80 space-y-2">
                        <div className="flex items-center space-x-2 text-xs font-semibold text-emerald-400">
                          <Code2 className="w-4 h-4" />
                          <span>4. Kod Karşılığı & Modül Eşlemesi</span>
                        </div>
                        <div className="flex items-center justify-between p-2.5 rounded-lg bg-black/30 font-mono text-xs">
                          <span className="text-emerald-300">{selectedStage.code_module}</span>
                          <span className="text-slate-500">Repository Modülü</span>
                        </div>
                      </div>
                    </div>

                    <div>
                      <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
                        Anahtar Kavramlar
                      </h4>
                      <div className="flex flex-wrap gap-2">
                        {selectedStage.key_concepts.map((concept: string, idx: number) => (
                          <span
                            key={idx}
                            className="px-2.5 py-1 rounded-lg bg-slate-800 text-slate-300 text-xs border border-slate-700/60"
                          >
                            {concept}
                          </span>
                        ))}
                      </div>
                    </div>
                  </div>
                ) : (
                  <div className="glass-panel rounded-2xl p-12 text-center text-slate-500">
                    Ayrıntılarını görmek için bir aşama seçin.
                  </div>
                )}
              </div>
            </div>
          </div>
  );
}
