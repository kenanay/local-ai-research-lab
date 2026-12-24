'use client';

import React from 'react';
import {
  Activity,
  FileText,
  Network,
  Play,
  RefreshCw,
  Sliders,
  Sparkles,
  Terminal
} from 'lucide-react';

export function ApplicationsTab({ ctx }: { ctx: any }) {
  const {
    appAgentLoading,
    appAgentMode,
    appAgentResult,
    appConstrainedLoading,
    appConstrainedSimResult,
    appConstrainedTokens,
    appEnforceCfg,
    appRawJsonInput,
    appReactGoal,
    appReflectionPrompt,
    appRepairLoading,
    appRepairResult,
    appSchemas,
    appSelectedSchemaKey,
    appSelectedWorkflowId,
    appSubTab,
    appToolPlanLoading,
    appToolPlanResult,
    appToolQuery,
    appToolsList,
    appWorkflowLoading,
    appWorkflowResult,
    appWorkflowsList,
    loadAppTools,
    loadAppWorkflows,
    runAppConstrainedSim,
    runAppReactAgent,
    runAppReflectionAgent,
    runAppRepair,
    runAppToolPlan,
    runAppWorkflow,
    setAppAgentMode,
    setAppEnforceCfg,
    setAppRawJsonInput,
    setAppReactGoal,
    setAppReflectionPrompt,
    setAppSelectedSchemaKey,
    setAppSelectedWorkflowId,
    setAppSubTab,
    setAppToolQuery,
  } = ctx;

  return (
          <div className="space-y-8 animate-in fade-in duration-500">
            {/* Header */}
            <div className="glass-panel p-6 sm:p-8 rounded-3xl border border-pink-500/20 bg-gradient-to-br from-slate-900/90 via-slate-900/60 to-pink-950/20 relative overflow-hidden">
              <div className="absolute top-0 right-0 w-96 h-96 bg-pink-500/10 rounded-full blur-3xl -z-10 pointer-events-none" />
              <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
                <div className="space-y-2">
                  <div className="flex items-center space-x-3">
                    <span className="p-2.5 rounded-2xl bg-pink-500/20 border border-pink-500/30 text-pink-400">
                      <Terminal className="w-6 h-6" />
                    </span>
                    <div>
                      <div className="flex items-center space-x-2">
                        <span className="text-xs font-mono font-bold px-2 py-0.5 rounded bg-pink-500/20 text-pink-300 border border-pink-500/30">
                          Faz 19
                        </span>
                        <span className="text-xs text-slate-400 font-mono">Bölüm 105 • AI Applications</span>
                      </div>
                      <h2 className="text-2xl font-bold tracking-tight text-white mt-1">
                        AI Applications Lab: Structured Output, Tools, Workflows & Agents
                      </h2>
                    </div>
                  </div>
                  <p className="text-sm text-slate-400 max-w-3xl">
                    Gramer Kısıtlı Kod Çözme (Constrained CFG Decoding), Şema Doğrulama, Paralel Araç Çağrısı (Tool & Function Calling), Çok Adımlı DAG İş Akışları ve Otonom ReAct / Reflection Ajanları.
                  </p>
                </div>

                <div className="flex flex-wrap md:flex-col items-end gap-2 text-xs font-mono">
                  <div className="px-3 py-1.5 rounded-lg bg-slate-900/80 border border-pink-500/30 text-pink-300">
                    <span className="text-slate-400">Şemalar:</span> {Object.keys(appSchemas || {}).length || 3} Yerleşik JSON Şema
                  </div>
                  <div className="px-3 py-1.5 rounded-lg bg-slate-900/80 border border-cyan-500/30 text-cyan-300">
                    <span className="text-slate-400">Araç Havuzu:</span> {appToolsList?.length || 4} Aktif Araç
                  </div>
                  <div className="px-3 py-1.5 rounded-lg bg-slate-900/80 border border-emerald-500/30 text-emerald-300">
                    <span className="text-slate-400">Ajan Modu:</span> {appAgentMode === 'react' ? 'ReAct Loop' : 'Self-Reflection'}
                  </div>
                </div>
              </div>

              {/* Subtab Navigation */}
              <div className="flex flex-wrap gap-2 mt-6 pt-6 border-t border-slate-800/80">
                <button
                  id="tab-app-structured"
                  onClick={() => setAppSubTab('structured')}
                  className={`flex items-center space-x-2 px-3.5 py-2 rounded-xl text-xs font-semibold transition-all ${
                    appSubTab === 'structured'
                      ? 'bg-pink-600 text-white shadow-lg shadow-pink-600/30'
                      : 'bg-slate-900/60 text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 border border-slate-800'
                  }`}
                >
                  <FileText className="w-4 h-4 text-pink-400" />
                  <span>1. Yapılandırılmış Çıktı & JSON Şema</span>
                </button>
                <button
                  id="tab-app-tools"
                  onClick={() => {
                    setAppSubTab('tools');
                    if (appToolsList.length === 0) loadAppTools();
                  }}
                  className={`flex items-center space-x-2 px-3.5 py-2 rounded-xl text-xs font-semibold transition-all ${
                    appSubTab === 'tools'
                      ? 'bg-pink-600 text-white shadow-lg shadow-pink-600/30'
                      : 'bg-slate-900/60 text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 border border-slate-800'
                  }`}
                >
                  <Terminal className="w-4 h-4 text-cyan-400" />
                  <span>2. Araç Çağrısı (Tool & Function Calling)</span>
                </button>
                <button
                  id="tab-app-workflows"
                  onClick={() => {
                    setAppSubTab('workflows');
                    if (appWorkflowsList.length === 0) loadAppWorkflows();
                  }}
                  className={`flex items-center space-x-2 px-3.5 py-2 rounded-xl text-xs font-semibold transition-all ${
                    appSubTab === 'workflows'
                      ? 'bg-pink-600 text-white shadow-lg shadow-pink-600/30'
                      : 'bg-slate-900/60 text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 border border-slate-800'
                  }`}
                >
                  <Network className="w-4 h-4 text-amber-400" />
                  <span>3. Çok Adımlı DAG İş Akışları</span>
                </button>
                <button
                  id="tab-app-agents"
                  onClick={() => setAppSubTab('agents')}
                  className={`flex items-center space-x-2 px-3.5 py-2 rounded-xl text-xs font-semibold transition-all ${
                    appSubTab === 'agents'
                      ? 'bg-pink-600 text-white shadow-lg shadow-pink-600/30'
                      : 'bg-slate-900/60 text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 border border-slate-800'
                  }`}
                >
                  <Sparkles className="w-4 h-4 text-emerald-400" />
                  <span>4. Otonom Ajanlar (ReAct & Reflection)</span>
                </button>
              </div>
            </div>

            {/* ================================================================= */}
            {/* SUBTAB 1: STRUCTURED OUTPUT & JSON SCHEMA                         */}
            {/* ================================================================= */}
            {appSubTab === 'structured' && (
              <div className="space-y-6">
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                  {/* Left Column: Constrained Decoding Simulator */}
                  <div className="lg:col-span-6 space-y-4">
                    <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                      <div className="flex items-center justify-between">
                        <h3 className="text-sm font-semibold text-white flex items-center space-x-2">
                          <Sliders className="w-4 h-4 text-pink-400" />
                          <span>Gramer Kısıtlı Kod Çözme Simülatörü</span>
                        </h3>
                        <span className="text-[10px] px-2 py-0.5 rounded bg-pink-500/20 text-pink-300 font-mono">
                          CFG Logit Masking
                        </span>
                      </div>

                      <div className="space-y-3">
                        <div>
                          <label className="text-xs text-slate-400 font-mono block mb-1">Hedef JSON Şeması:</label>
                          <select
                            id="select-app-schema"
                            value={appSelectedSchemaKey}
                            onChange={(e) => {
                              setAppSelectedSchemaKey(e.target.value);
                              runAppConstrainedSim(e.target.value, appConstrainedTokens, appEnforceCfg);
                            }}
                            className="w-full p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-xs text-white font-mono focus:outline-none focus:border-pink-500/50"
                          >
                            <option value="classification">Intent & Topic Classification (Niyet & Konu)</option>
                            <option value="entity_extraction">Named Entity Extraction (Varlık Çıkarımı)</option>
                            <option value="sql_generation">Structured SQL Generation (Parametrik SQL)</option>
                          </select>
                        </div>

                        <div className="flex items-center justify-between p-3 rounded-xl bg-slate-900/60 border border-slate-800">
                          <div>
                            <span className="text-xs text-white font-medium block">Gramer Kısıtlamasını Zorla (Enforce CFG)</span>
                            <span className="text-[10px] text-slate-400">Geçersiz token lojitlerini -sonsuz ile maskeler</span>
                          </div>
                          <input
                            type="checkbox"
                            checked={appEnforceCfg}
                            onChange={(e) => {
                              setAppEnforceCfg(e.target.checked);
                              runAppConstrainedSim(appSelectedSchemaKey, appConstrainedTokens, e.target.checked);
                            }}
                            className="w-4 h-4 rounded bg-slate-800 border-slate-700 text-pink-600 focus:ring-0 cursor-pointer"
                          />
                        </div>

                        <button
                          id="btn-run-app-constrained"
                          onClick={() => runAppConstrainedSim(appSelectedSchemaKey, appConstrainedTokens, appEnforceCfg)}
                          disabled={appConstrainedLoading}
                          className="w-full py-2.5 rounded-xl bg-pink-600 hover:bg-pink-500 text-white font-medium text-xs flex items-center justify-center space-x-2 shadow-lg shadow-pink-600/30 transition-all disabled:opacity-50"
                        >
                          {appConstrainedLoading ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
                          <span>Kısıtlı Üretimi Simüle Et</span>
                        </button>
                      </div>

                      {/* Constrained Sim Results */}
                      {appConstrainedSimResult && (
                        <div className="space-y-3 pt-2 border-t border-slate-800/80 font-mono text-xs">
                          <div className="grid grid-cols-2 gap-2 text-center">
                            <div className="p-3 rounded-xl bg-slate-950/60 border border-slate-800">
                              <span className="text-[10px] text-slate-400 block">Sözdizimi Geçerliliği:</span>
                              <span className={`text-lg font-bold ${appConstrainedSimResult.validity_pct === 100 ? 'text-emerald-400' : 'text-amber-400'}`}>
                                %{appConstrainedSimResult.validity_pct}
                              </span>
                            </div>
                            <div className="p-3 rounded-xl bg-slate-950/60 border border-slate-800">
                              <span className="text-[10px] text-slate-400 block">Sözdizimi Hata Sayısı:</span>
                              <span className={`text-lg font-bold ${appConstrainedSimResult.rejections_or_repairs === 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                                {appConstrainedSimResult.rejections_or_repairs} Hata
                              </span>
                            </div>
                          </div>

                          <div className="p-3 rounded-xl bg-slate-950/80 border border-slate-800 space-y-1 text-[11px]">
                            <div className="text-slate-400 font-bold">Mod: {appConstrainedSimResult.decoding_mode}</div>
                            <div className="text-cyan-400">Tahmini Gecikme: {appConstrainedSimResult.estimated_latency_ms} ms ({appConstrainedSimResult.total_tokens} token)</div>
                          </div>

                          <div className="space-y-1">
                            {appConstrainedSimResult.guarantees?.map((g: string, i: number) => (
                              <div key={i} className="text-[10px] text-slate-400 flex items-start space-x-1.5 font-sans">
                                <span className="text-emerald-400 mt-0.5">✦</span>
                                <span>{g}</span>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Right Column: Malformed JSON Repair Playground */}
                  <div className="lg:col-span-6 space-y-4">
                    <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                      <div className="flex items-center justify-between">
                        <h3 className="text-sm font-semibold text-white flex items-center space-x-2">
                          <Activity className="w-4 h-4 text-emerald-400" />
                          <span>Bozuk JSON Onarım & Şema Doğrulama Laboratuvarı</span>
                        </h3>
                        <span className="text-[10px] px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 font-mono">
                          Syntax Auto-Fix
                        </span>
                      </div>

                      <div className="space-y-2">
                        <label className="text-xs text-slate-400 font-mono block">
                          Ham LLM Çıktısı (Markdown, tek tırnak, kapanmamış parantez vb.):
                        </label>
                        <textarea
                          rows={6}
                          value={appRawJsonInput}
                          onChange={(e) => setAppRawJsonInput(e.target.value)}
                          className="w-full p-3 rounded-xl bg-slate-950 border border-slate-800 text-xs text-pink-300 font-mono placeholder-slate-600 focus:outline-none focus:border-emerald-500/50"
                        />
                      </div>

                      <button
                        id="btn-run-app-repair"
                        onClick={() => runAppRepair(appRawJsonInput, appSelectedSchemaKey)}
                        disabled={appRepairLoading}
                        className="w-full py-2.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white font-medium text-xs flex items-center justify-center space-x-2 shadow-lg shadow-emerald-600/30 transition-all disabled:opacity-50"
                      >
                        {appRepairLoading ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
                        <span>JSON Metnini Onar ve Doğrula</span>
                      </button>

                      {/* Repair Output */}
                      {appRepairResult && (
                        <div className="space-y-3 pt-2 border-t border-slate-800 font-mono text-xs">
                          <div className="flex items-center justify-between">
                            <span className="text-slate-400">Onarım Durumu:</span>
                            {appRepairResult.repair_result?.success ? (
                              <span className="px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 font-bold">
                                ✓ Başarıyla Onarıldı & Parse Edildi
                              </span>
                            ) : (
                              <span className="px-2 py-0.5 rounded bg-rose-500/20 text-rose-300 font-bold">
                                ✗ Parse Hatası: {appRepairResult.repair_result?.error}
                              </span>
                            )}
                          </div>

                          {appRepairResult.validation_result && (
                            <div className="flex items-center justify-between">
                              <span className="text-slate-400">Şema Uyumu:</span>
                              {appRepairResult.validation_result?.is_valid ? (
                                <span className="px-2 py-0.5 rounded bg-cyan-500/20 text-cyan-300 font-bold">
                                  ✓ Şemaya %100 Uyumlu ({appRepairResult.validation_result?.valid_fields_count} Alan Doğrulandı)
                                </span>
                              ) : (
                                <span className="px-2 py-0.5 rounded bg-rose-500/20 text-rose-300 font-bold">
                                  ⚠ {appRepairResult.validation_result?.errors?.length} Alan Hatası
                                </span>
                              )}
                            </div>
                          )}

                          {appRepairResult.repair_result?.parsed_data && (
                            <div className="space-y-1">
                              <span className="text-slate-400 text-[10px]">Temizlenmiş JSON Nesnesi:</span>
                              <pre className="p-3 rounded-xl bg-slate-900 text-[11px] text-emerald-300 overflow-x-auto border border-slate-800 max-h-48">
                                {JSON.stringify(appRepairResult.repair_result.parsed_data, null, 2)}
                              </pre>
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              </div>
            )}

            {/* ================================================================= */}
            {/* SUBTAB 2: TOOL CALLING & FUNCTION CALLING                         */}
            {/* ================================================================= */}
            {appSubTab === 'tools' && (
              <div className="space-y-6">
                {/* Tools Catalog Carousel */}
                <div className="glass-panel p-5 rounded-2xl border border-slate-800 space-y-3">
                  <div className="flex items-center justify-between">
                    <h3 className="text-base font-semibold text-white flex items-center space-x-2">
                      <Terminal className="w-4 h-4 text-cyan-400" />
                      <span>Kayıtlı Araç Bildirim Kataloğu (Function Calling Registry)</span>
                    </h3>
                    <span className="text-xs text-slate-400 font-mono">OpenAI / Anthropic Şema Formatı</span>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 pt-1">
                    {appToolsList?.map((tool: any) => (
                      <div key={tool.name} className="p-4 rounded-xl bg-slate-900/70 border border-slate-800 space-y-2">
                        <div className="flex items-center justify-between">
                          <span className="font-mono text-xs font-bold text-cyan-400">{tool.name}</span>
                          <span className="text-[9px] px-1.5 py-0.5 rounded bg-cyan-500/20 text-cyan-300 font-mono">Tool</span>
                        </div>
                        <p className="text-[11px] text-slate-400 leading-relaxed font-sans">{tool.description}</p>
                        <div className="text-[10px] text-slate-500 font-mono pt-1">
                          Parametreler: {Object.keys(tool.parameters?.properties || {}).join(', ')}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Natural Language Tool Planner Input */}
                <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    <div>
                      <h3 className="text-sm font-semibold text-white flex items-center space-x-2">
                        <Sparkles className="w-4 h-4 text-pink-400" />
                        <span>Doğal Dil Araç Planlayıcı & Paralel Çalıştırma</span>
                      </h3>
                      <p className="text-xs text-slate-400 mt-1">
                        Sorgunuzdan otomatik fonksiyon çağrıları üretilir, bağımsız araçlar paralel çalıştırılır ve yanıt sentezlenir.
                      </p>
                    </div>

                    <div className="flex flex-wrap gap-2 text-xs font-mono">
                      <button
                        onClick={() => {
                          const q = "H100 GPU özelliklerini getir ve 8 GPU için 48 saatlik maliyeti hesapla";
                          setAppToolQuery(q);
                          runAppToolPlan(q);
                        }}
                        className="px-2.5 py-1 rounded-lg bg-slate-900 border border-slate-800 text-slate-300 hover:text-white hover:border-cyan-500/50"
                      >
                        Örnek 1: H100 Donanım & Maliyet
                      </button>
                      <button
                        onClick={() => {
                          const q = "Küme durumunu ve sunucu doluluğunu listele";
                          setAppToolQuery(q);
                          runAppToolPlan(q);
                        }}
                        className="px-2.5 py-1 rounded-lg bg-slate-900 border border-slate-800 text-slate-300 hover:text-white hover:border-cyan-500/50"
                      >
                        Örnek 2: Küme Durumu
                      </button>
                    </div>
                  </div>

                  <div className="flex flex-col sm:flex-row gap-3">
                    <input
                      type="text"
                      value={appToolQuery}
                      onChange={(e) => setAppToolQuery(e.target.value)}
                      placeholder="Doğal dille bir görev girin..."
                      className="flex-1 p-3 rounded-xl bg-slate-900 border border-slate-800 text-xs text-white placeholder-slate-500 font-sans focus:outline-none focus:border-cyan-500/50"
                    />
                    <button
                      id="btn-run-app-tool-plan"
                      onClick={() => runAppToolPlan(appToolQuery)}
                      disabled={appToolPlanLoading || !appToolQuery.trim()}
                      className="px-6 py-2.5 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white font-medium text-xs flex items-center justify-center space-x-2 shadow-lg shadow-cyan-600/30 transition-all disabled:opacity-50"
                    >
                      {appToolPlanLoading ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
                      <span>Planla & Çalıştır</span>
                    </button>
                  </div>

                  {/* Plan Execution Results */}
                  {appToolPlanResult && (
                    <div className="space-y-4 pt-4 border-t border-slate-800">
                      <div className="flex items-center justify-between text-xs font-mono">
                        <span className="text-slate-400">Çağrılan Araç Sayısı:</span>
                        <span className="px-2.5 py-0.5 rounded-full bg-cyan-500/20 text-cyan-300 font-bold">
                          {appToolPlanResult.tool_calls_count} Araç Çalıştırıldı ({appToolPlanResult.latency_ms} ms)
                        </span>
                      </div>

                      {/* Tool Calls Grid */}
                      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                        {appToolPlanResult.executions?.map((ex: any, idx: number) => (
                          <div key={idx} className="p-4 rounded-xl bg-slate-950/80 border border-slate-800 space-y-2 font-mono text-xs">
                            <div className="flex items-center justify-between">
                              <span className="text-cyan-400 font-bold">⚡ {ex.tool_name}</span>
                              <span className="text-[10px] text-slate-500">{ex.call_id}</span>
                            </div>
                            <div className="text-[11px] text-slate-400">
                              Argümanlar: {JSON.stringify(ex.arguments)}
                            </div>
                            <div className="p-2.5 rounded-lg bg-slate-900 text-emerald-300 text-[11px] overflow-x-auto">
                              Gözlem: {JSON.stringify(ex.observation)}
                            </div>
                          </div>
                        ))}
                      </div>

                      {/* Synthesized Response */}
                      <div className="p-4 rounded-xl bg-slate-900/90 border border-cyan-500/30 space-y-2">
                        <span className="text-xs text-cyan-400 font-bold font-mono block">Sentezlenmiş LLM Yanıtı:</span>
                        <div className="text-xs text-slate-200 leading-relaxed font-sans whitespace-pre-line">
                          {appToolPlanResult.synthesized_response}
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* ================================================================= */}
            {/* SUBTAB 3: MULTI-STEP WORKFLOWS & DAG ORCHESTRATOR                 */}
            {/* ================================================================= */}
            {appSubTab === 'workflows' && (
              <div className="space-y-6">
                <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    <div>
                      <h3 className="text-base font-semibold text-white flex items-center space-x-2">
                        <Network className="w-5 h-5 text-amber-400" />
                        <span>Çok Adımlı DAG İş Akışı Orkestratörü</span>
                      </h3>
                      <p className="text-xs text-slate-400 mt-1">
                        Sıralı (sequential), paralel dallanmalı ve koşullu (conditional) adımlardan oluşan deterministik kurumsal boru hatları.
                      </p>
                    </div>

                    <button
                      id="btn-run-app-workflow"
                      onClick={() => runAppWorkflow(appSelectedWorkflowId)}
                      disabled={appWorkflowLoading}
                      className="px-5 py-2.5 rounded-xl bg-amber-600 hover:bg-amber-500 text-white font-medium text-xs flex items-center space-x-2 shadow-lg shadow-amber-600/30 transition-all disabled:opacity-50"
                    >
                      {appWorkflowLoading ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
                      <span>İş Akışını Çalıştır</span>
                    </button>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-2">
                    {appWorkflowsList?.map((wf: any) => (
                      <button
                        key={wf.workflow_id}
                        onClick={() => {
                          setAppSelectedWorkflowId(wf.workflow_id);
                          runAppWorkflow(wf.workflow_id);
                        }}
                        className={`p-4 rounded-xl border text-left transition-all ${
                          appSelectedWorkflowId === wf.workflow_id
                            ? 'bg-amber-950/30 border-amber-500/50 text-white shadow-md shadow-amber-950/20'
                            : 'bg-slate-900/60 border-slate-800 text-slate-400 hover:bg-slate-800/40 hover:text-slate-200'
                        }`}
                      >
                        <div className="flex items-center justify-between">
                          <span className="font-bold text-xs text-amber-300">{wf.title}</span>
                          <span className="text-[10px] px-2 py-0.5 rounded bg-slate-800 text-slate-400 font-mono">
                            {wf.steps_count} Adım
                          </span>
                        </div>
                        <p className="text-[11px] text-slate-400 mt-1 font-sans leading-relaxed">{wf.description}</p>
                      </button>
                    ))}
                  </div>

                  {/* Workflow Execution Trace */}
                  {appWorkflowResult && (
                    <div className="space-y-4 pt-4 border-t border-slate-800">
                      <div className="flex items-center justify-between text-xs font-mono">
                        <span className="text-slate-400">Toplam Yürütme Süresi:</span>
                        <span className="px-2.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300 font-bold">
                          ✓ {appWorkflowResult.total_steps} Adım Tamamlandı ({appWorkflowResult.total_duration_ms} ms)
                        </span>
                      </div>

                      <div className="space-y-3">
                        {appWorkflowResult.execution_trace?.map((step: any) => (
                          <div key={step.step_id} className="p-4 rounded-xl bg-slate-950/70 border border-slate-800 flex flex-col md:flex-row md:items-center justify-between gap-3 font-mono text-xs">
                            <div className="space-y-1">
                              <div className="flex items-center space-x-2">
                                <span className="w-5 h-5 rounded-full bg-amber-500/20 text-amber-300 text-[11px] flex items-center justify-center font-bold">
                                  {step.step_index}
                                </span>
                                <span className="font-bold text-white text-xs">{step.name}</span>
                                <span className="text-[9px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-400">
                                  {step.type}
                                </span>
                              </div>
                              <div className="text-[11px] text-slate-400 pl-7">
                                Bağımlılıklar: {step.dependencies?.length > 0 ? step.dependencies.join(', ') : 'Kök Düğüm (Root)'}
                              </div>
                            </div>

                            <div className="flex items-center space-x-3 pl-7 md:pl-0">
                              <div className="text-[11px] text-emerald-300 bg-slate-900 px-3 py-1.5 rounded-lg border border-slate-800">
                                Çıktı: {JSON.stringify(step.output)}
                              </div>
                              <span className="text-[10px] text-slate-500 whitespace-nowrap">
                                {step.latency_ms} ms
                              </span>
                            </div>
                          </div>
                        ))}
                      </div>

                      <div className="p-4 rounded-xl bg-slate-900 border border-emerald-500/30 text-xs text-emerald-300 font-mono">
                        ✦ {appWorkflowResult.final_summary}
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* ================================================================= */}
            {/* SUBTAB 4: AUTONOMOUS AGENTS (REACT & SELF-REFLECTION)             */}
            {/* ================================================================= */}
            {appSubTab === 'agents' && (
              <div className="space-y-6">
                {/* Agent Mode Selector */}
                <div className="flex flex-wrap gap-2">
                  <button
                    onClick={() => {
                      setAppAgentMode('react');
                      runAppReactAgent(appReactGoal);
                    }}
                    className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-xs font-semibold transition-all ${
                      appAgentMode === 'react'
                        ? 'bg-emerald-600 text-white shadow-lg shadow-emerald-600/30'
                        : 'bg-slate-900/60 text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 border border-slate-800'
                    }`}
                  >
                    <Activity className="w-4 h-4 text-emerald-400" />
                    <span>ReAct Döngüsü (Thought → Action → Observation)</span>
                  </button>
                  <button
                    onClick={() => {
                      setAppAgentMode('reflection');
                      runAppReflectionAgent(appReflectionPrompt);
                    }}
                    className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-xs font-semibold transition-all ${
                      appAgentMode === 'reflection'
                        ? 'bg-purple-600 text-white shadow-lg shadow-purple-600/30'
                        : 'bg-slate-900/60 text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 border border-slate-800'
                    }`}
                  >
                    <Sparkles className="w-4 h-4 text-purple-400" />
                    <span>Öz-Eleştiri Döngüsü (Draft → Critique → Revision)</span>
                  </button>
                </div>

                {/* ReAct Agent Mode View */}
                {appAgentMode === 'react' && (
                  <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                    <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                      <div>
                        <h3 className="text-base font-semibold text-white flex items-center space-x-2">
                          <Activity className="w-5 h-5 text-emerald-400" />
                          <span>ReAct (Reasoning and Acting) Otonom Ajan İzleme Hattı</span>
                        </h3>
                        <p className="text-xs text-slate-400 mt-1">
                          Ajan hedef doğrultusunda kendi kendine düşünür, araç seçer, gözlemi değerlendirir ve nihai sonuca ulaşır.
                        </p>
                      </div>

                      <button
                        id="btn-run-app-react"
                        onClick={() => runAppReactAgent(appReactGoal)}
                        disabled={appAgentLoading}
                        className="px-5 py-2.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white font-medium text-xs flex items-center space-x-2 shadow-lg shadow-emerald-600/30 transition-all disabled:opacity-50"
                      >
                        {appAgentLoading ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
                        <span>ReAct Döngüsünü Başlat</span>
                      </button>
                    </div>

                    <div className="space-y-1.5">
                      <label className="text-xs text-slate-400 font-mono">Ajan Hedefi (Goal):</label>
                      <input
                        type="text"
                        value={appReactGoal}
                        onChange={(e) => setAppReactGoal(e.target.value)}
                        className="w-full p-3 rounded-xl bg-slate-900 border border-slate-800 text-xs text-white placeholder-slate-500 font-sans focus:outline-none focus:border-emerald-500/50"
                      />
                    </div>

                    {/* ReAct Trace Timeline */}
                    {appAgentResult?.trace && (
                      <div className="space-y-3 pt-3 border-t border-slate-800">
                        {appAgentResult.trace.map((item: any, idx: number) => (
                          <div
                            key={idx}
                            className={`p-4 rounded-xl border text-xs font-mono space-y-1.5 ${
                              item.type === 'thought'
                                ? 'bg-slate-950/60 border-slate-800 text-slate-300'
                                : item.type === 'action'
                                ? 'bg-cyan-950/20 border-cyan-500/30 text-cyan-300'
                                : item.type === 'observation'
                                ? 'bg-amber-950/20 border-amber-500/30 text-amber-300'
                                : 'bg-emerald-950/40 border-emerald-500/50 text-emerald-200'
                            }`}
                          >
                            <div className="flex items-center justify-between">
                              <span className="font-bold uppercase tracking-wider text-[10px]">
                                {item.type === 'thought' && '💭 Düşünce (Thought)'}
                                {item.type === 'action' && `⚡ Eylem: [${item.tool}]`}
                                {item.type === 'observation' && '👁 Gözlem (Observation)'}
                                {item.type === 'final_answer' && '🎯 Nihai Sonuç (Final Answer)'}
                              </span>
                              <span className="text-[10px] text-slate-500">Adım {item.iteration}</span>
                            </div>
                            <div className="text-[11px] leading-relaxed whitespace-pre-line font-sans">
                              {typeof item.content === 'object' ? JSON.stringify(item.content, null, 2) : item.content}
                            </div>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}

                {/* Reflection Mode View */}
                {appAgentMode === 'reflection' && (
                  <div className="glass-panel p-6 rounded-2xl border border-slate-800 space-y-4">
                    <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                      <div>
                        <h3 className="text-base font-semibold text-white flex items-center space-x-2">
                          <Sparkles className="w-5 h-5 text-purple-400" />
                          <span>Öz-Eleştiri ve Doğrulama Ajanı (Self-Reflection)</span>
                        </h3>
                        <p className="text-xs text-slate-400 mt-1">
                          Modelin ilk ham çıktısındaki halüsinasyon ve donanım imkansızlıkları eleştirel gözle denetlenir ve düzeltilir.
                        </p>
                      </div>

                      <button
                        id="btn-run-app-reflection"
                        onClick={() => runAppReflectionAgent(appReflectionPrompt)}
                        disabled={appAgentLoading}
                        className="px-5 py-2.5 rounded-xl bg-purple-600 hover:bg-purple-500 text-white font-medium text-xs flex items-center space-x-2 shadow-lg shadow-purple-600/30 transition-all disabled:opacity-50"
                      >
                        {appAgentLoading ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
                        <span>Öz-Eleştiri Döngüsünü Başlat</span>
                      </button>
                    </div>

                    <div className="space-y-1.5">
                      <label className="text-xs text-slate-400 font-mono">Kullanıcı İsteği:</label>
                      <input
                        type="text"
                        value={appReflectionPrompt}
                        onChange={(e) => setAppReflectionPrompt(e.target.value)}
                        className="w-full p-3 rounded-xl bg-slate-900 border border-slate-800 text-xs text-white placeholder-slate-500 font-sans focus:outline-none focus:border-purple-500/50"
                      />
                    </div>

                    {/* Reflection 3-Column Comparison */}
                    {appAgentResult?.initial_draft && (
                      <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-3 border-t border-slate-800 font-sans text-xs">
                        {/* 1. Initial Draft */}
                        <div className="p-4 rounded-xl bg-slate-950/70 border border-rose-500/30 space-y-2">
                          <span className="font-bold text-rose-400 uppercase tracking-wider text-[10px] block font-mono">
                            1. Aşama: İlk Ham Yanıt (Halüsinasyon Riski)
                          </span>
                          <p className="text-slate-300 text-[11px] leading-relaxed">
                            {appAgentResult.initial_draft}
                          </p>
                        </div>

                        {/* 2. Self-Critique */}
                        <div className="p-4 rounded-xl bg-slate-950/70 border border-amber-500/30 space-y-2">
                          <div className="flex items-center justify-between">
                            <span className="font-bold text-amber-400 uppercase tracking-wider text-[10px] font-mono">
                              2. Aşama: Öz-Eleştiri Raporu
                            </span>
                            <span className="text-[10px] text-amber-300 font-mono font-bold">
                              Puan: {appAgentResult.critique?.critique_score}
                            </span>
                          </div>
                          <ul className="space-y-1.5 text-[11px] text-slate-300">
                            {appAgentResult.critique?.flaws_detected?.map((flaw: string, i: number) => (
                              <li key={i} className="flex items-start space-x-1.5">
                                <span className="text-amber-400 mt-0.5">⚠</span>
                                <span>{flaw}</span>
                              </li>
                            ))}
                          </ul>
                        </div>

                        {/* 3. Refined Output */}
                        <div className="p-4 rounded-xl bg-slate-950/70 border border-emerald-500/30 space-y-2">
                          <div className="flex items-center justify-between">
                            <span className="font-bold text-emerald-400 uppercase tracking-wider text-[10px] font-mono">
                              3. Aşama: Düzeltilmiş Doğrulanmış Yanıt
                            </span>
                            <span className="text-[10px] text-emerald-300 font-mono font-bold">
                              +%{appAgentResult.improvement_pct} İyileşme
                            </span>
                          </div>
                          <p className="text-slate-200 text-[11px] leading-relaxed whitespace-pre-line">
                            {appAgentResult.refined_output}
                          </p>
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
  );
}
