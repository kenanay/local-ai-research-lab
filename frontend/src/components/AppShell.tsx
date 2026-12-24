'use client';

import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  Binary,
  Bot,
  Box,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Compass,
  Cpu,
  Database,
  ExternalLink,
  Eye,
  Flame,
  Layers,
  Menu,
  Network,
  PanelLeftClose,
  PanelLeftOpen,
  Search,
  Server,
  ShieldAlert,
  Sliders,
  Sparkles,
  Target,
  Terminal,
  X,
  Zap,
} from 'lucide-react';
import { API_BASE_URL } from '@/lib/api';
import { SystemInfo, TabId } from '@/types/lab';
import { JobsDrawer } from '@/components/JobsDrawer';
import { ToastContainer } from '@/components/ToastProvider';

export interface LabNavItem {
  id: TabId;
  label: string;
  phase?: string;
  category: string;
  description: string;
  keywords: string[];
  accent: string;
  badgeClass: string;
  icon: React.ComponentType<{ className?: string }>;
}

export const LAB_NAV_ITEMS: LabNavItem[] = [
  // Başlangıç & Genel Bakış
  {
    id: 'journey',
    label: 'Guided Journey',
    phase: 'Başlangıç',
    category: 'Başlangıç & Genel Bakış',
    description: 'Veriden üretime adım adım yapay zekâ yaşam döngüsü rehberi',
    keywords: ['yol', 'rehber', 'journey', 'başlangıç', 'aşama', 'öğrenme'],
    accent: 'text-indigo-400',
    badgeClass: 'bg-indigo-500/15 text-indigo-300',
    icon: Compass,
  },
  {
    id: 'workspace',
    label: 'Workspace',
    phase: 'Özet',
    category: 'Başlangıç & Genel Bakış',
    description: 'Dataset, model, checkpoint ve proje genel görünümü',
    keywords: ['workspace', 'proje', 'çalışma', 'alanı', 'özet'],
    accent: 'text-slate-300',
    badgeClass: 'bg-slate-500/15 text-slate-300',
    icon: Cpu,
  },

  // 1. Veri & Tokenization
  {
    id: 'datalab',
    label: 'Data Lab',
    phase: 'Faz 1–2',
    category: '1. Veri & Tokenization',
    description: 'Ham veri alımı, PII maskeleme, temizleme ve canonical dataset derleme',
    keywords: ['data', 'veri', 'ingestion', 'pii', 'dataset', 'parquet', 'clean'],
    accent: 'text-sky-400',
    badgeClass: 'bg-sky-500/15 text-sky-300',
    icon: Database,
  },
  {
    id: 'tokenizer',
    label: 'Tokenizer Lab',
    phase: 'Faz 3',
    category: '1. Veri & Tokenization',
    description: 'BPE eğitimi, tokenizasyon adımları ve kelime dağarcığı karşılaştırması',
    keywords: ['tokenizer', 'bpe', 'vocab', 'subword', 'merge', 'encode'],
    accent: 'text-cyan-400',
    badgeClass: 'bg-cyan-500/15 text-cyan-300',
    icon: Binary,
  },

  // 2. Çekirdek Mimari
  {
    id: 'tensor',
    label: 'Tensor & NN Lab',
    phase: 'Faz 4',
    category: '2. Çekirdek Mimari',
    description: 'Tensör şekilleri, GEMM, aktivasyonlar ve ileri yayılım temelleri',
    keywords: ['tensor', 'matris', 'gemm', 'nn', 'neural', 'relu', 'gelu', 'softmax'],
    accent: 'text-violet-400',
    badgeClass: 'bg-violet-500/15 text-violet-300',
    icon: Box,
  },
  {
    id: 'attention',
    label: 'Attention Lab',
    phase: 'Faz 5',
    category: '2. Çekirdek Mimari',
    description: 'Q/K/V projeksiyonları, Multi-Head Attention ve FlashAttention pedagojisi',
    keywords: ['attention', 'qkv', 'multi-head', 'flash', 'causal', 'mask'],
    accent: 'text-amber-400',
    badgeClass: 'bg-amber-500/15 text-amber-300',
    icon: Sparkles,
  },
  {
    id: 'transformer',
    label: 'Transformer Lab',
    phase: 'Faz 6',
    category: '2. Çekirdek Mimari',
    description: 'LayerNorm, RMSNorm, RoPE, FFN ve tam Transformer bloğu analizi',
    keywords: ['transformer', 'layernorm', 'ffn', 'rope', 'positional', 'residual'],
    accent: 'text-emerald-400',
    badgeClass: 'bg-emerald-500/15 text-emerald-300',
    icon: Cpu,
  },
  {
    id: 'minigpt',
    label: 'Mini-GPT',
    phase: 'Faz 7',
    category: '2. Çekirdek Mimari',
    description: 'Sıfırdan Causal LM mimarisi, ileri geçiş ve örnekleme simülatörü',
    keywords: ['gpt', 'minigpt', 'causal', 'lm', 'generation', 'sampling', 'temperature'],
    accent: 'text-purple-400',
    badgeClass: 'bg-purple-500/15 text-purple-300',
    icon: Bot,
  },
  {
    id: 'atlas',
    label: 'Architecture Atlas',
    phase: 'Faz 14',
    category: '2. Çekirdek Mimari',
    description: 'Transformer, MoE, Mamba/SSM ve hibrit mimari karşılaştırma atlası',
    keywords: ['atlas', 'mimari', 'moe', 'mamba', 'ssm', 'gqa', 'karşılaştırma'],
    accent: 'text-amber-400',
    badgeClass: 'bg-amber-500/15 text-amber-300',
    icon: Compass,
  },

  // 3. Eğitim & Adaptasyon
  {
    id: 'training',
    label: 'Training Lab',
    phase: 'Faz 8',
    category: '3. Eğitim & Adaptasyon',
    description: 'SGD/AdamW optimizasyonu, LR scheduler eğrileri, backprop ve checkpoint',
    keywords: ['training', 'eğitim', 'adamw', 'sgd', 'scheduler', 'loss', 'checkpoint'],
    accent: 'text-orange-400',
    badgeClass: 'bg-orange-500/15 text-orange-300',
    icon: Flame,
  },
  {
    id: 'evaluation',
    label: 'Evaluation Lab',
    phase: 'Faz 9',
    category: '3. Eğitim & Adaptasyon',
    description: 'Perplexity, F1, Exact Match ve çoklu model benchmark değerlendirmesi',
    keywords: ['eval', 'evaluation', 'değerlendirme', 'perplexity', 'f1', 'benchmark'],
    accent: 'text-emerald-400',
    badgeClass: 'bg-emerald-500/15 text-emerald-300',
    icon: CheckCircle2,
  },
  {
    id: 'finetuning',
    label: 'Fine-Tuning Lab',
    phase: 'Faz 11',
    category: '3. Eğitim & Adaptasyon',
    description: 'LoRA, QLoRA 4-bit VRAM karşılaştırması, ağırlık birleştirme ve SFT',
    keywords: ['finetuning', 'lora', 'qlora', 'sft', 'adaptör', 'merge', 'peft'],
    accent: 'text-purple-400',
    badgeClass: 'bg-purple-500/15 text-purple-300',
    icon: Sliders,
  },
  {
    id: 'post_training',
    label: 'Post-Training Lab',
    phase: 'Faz 15',
    category: '3. Eğitim & Adaptasyon',
    description: 'Continued Pretraining, Instruction SFT maskeleme, DPO ve sıkıştırma',
    keywords: ['post-training', 'dpo', 'rlhf', 'chatml', 'alignment', 'compression'],
    accent: 'text-teal-400',
    badgeClass: 'bg-teal-500/15 text-teal-300',
    icon: Target,
  },

  // 4. Uygulama & Çok Modluluk
  {
    id: 'rag',
    label: 'RAG Lab',
    phase: 'Faz 10',
    category: '4. Uygulama & Çok Modluluk',
    description: 'Chunking stratejileri, vektör arama, yanıt üretimi ve RAG karar rehberi',
    keywords: ['rag', 'chunk', 'vector', 'embedding', 'retrieval', 'arama'],
    accent: 'text-cyan-400',
    badgeClass: 'bg-cyan-500/15 text-cyan-300',
    icon: Database,
  },
  {
    id: 'multimodal',
    label: 'Multimodal Lab',
    phase: 'Faz 12',
    category: '4. Uygulama & Çok Modluluk',
    description: 'ViT yama çıkarma, multimodal projektör ve Vision-Language (VLM) akışı',
    keywords: ['multimodal', 'vlm', 'vit', 'vision', 'görsel', 'image', 'patch'],
    accent: 'text-fuchsia-400',
    badgeClass: 'bg-fuchsia-500/15 text-fuchsia-300',
    icon: Eye,
  },
  {
    id: 'applications',
    label: 'AI Applications Lab',
    phase: 'Faz 19',
    category: '4. Uygulama & Çok Modluluk',
    description: 'Structured Output, Tool Calling, Workflow ve ReAct / Reflection ajanları',
    keywords: ['app', 'agent', 'ajan', 'tool', 'workflow', 'react', 'json', 'schema'],
    accent: 'text-pink-400',
    badgeClass: 'bg-pink-500/15 text-pink-300',
    icon: Terminal,
  },

  // 5. Sistemler, Ölçekleme & Üretim
  {
    id: 'serving',
    label: 'Inference & Serving',
    phase: 'Faz 16',
    category: '5. Sistemler, Ölçekleme & Üretim',
    description: 'KV-Cache analizi, Prefill/Decode, Continuous Batching ve runtime metrikleri',
    keywords: ['inference', 'serving', 'kv-cache', 'batching', 'vllm', 'ttft', 'tpot'],
    accent: 'text-cyan-400',
    badgeClass: 'bg-cyan-500/15 text-cyan-300',
    icon: Server,
  },
  {
    id: 'simulator',
    label: 'Systems & Sim Lab',
    phase: 'Faz 17',
    category: '5. Sistemler, Ölçekleme & Üretim',
    description: 'GPU bellek hiyerarşisi, darboğaz analizi, VRAM ve quantization simülatörleri',
    keywords: ['system', 'simulator', 'vram', 'gpu', 'quantization', 'roofline', 'hbm'],
    accent: 'text-emerald-400',
    badgeClass: 'bg-emerald-500/15 text-emerald-300',
    icon: Cpu,
  },
  {
    id: 'scaling',
    label: 'Distributed AI Lab',
    phase: 'Faz 13 & 18',
    category: '5. Sistemler, Ölçekleme & Üretim',
    description: 'DDP, FSDP, Tensor/Pipeline/Context/Expert Parallelism ve küme ölçekleme',
    keywords: ['distributed', 'scaling', 'fsdp', 'ddp', 'tensor parallel', 'allreduce', 'nccl'],
    accent: 'text-emerald-400',
    badgeClass: 'bg-emerald-500/15 text-emerald-300',
    icon: Network,
  },
  {
    id: 'mlops',
    label: 'Production & MLOps',
    phase: 'Faz 20',
    category: '5. Sistemler, Ölçekleme & Üretim',
    description: 'Model Registry, Canary/Shadow dağıtım, drift izleme ve deney takibi',
    keywords: ['mlops', 'production', 'registry', 'deploy', 'drift', 'monitoring', 'canary'],
    accent: 'text-sky-400',
    badgeClass: 'bg-sky-500/15 text-sky-300',
    icon: Layers,
  },
  {
    id: 'security',
    label: 'AI Security Lab',
    phase: 'Faz 21',
    category: '5. Sistemler, Ölçekleme & Üretim',
    description: 'Prompt Injection, RAG Poisoning, veri sızıntısı ve Tool Guardrails testi',
    keywords: ['security', 'güvenlik', 'injection', 'poisoning', 'guardrail', 'leakage'],
    accent: 'text-rose-400',
    badgeClass: 'bg-rose-500/15 text-rose-300',
    icon: ShieldAlert,
  },
];

interface AppShellProps {
  activeTab: TabId;
  setActiveTab: (tab: TabId) => void;
  backendOnline: boolean;
  systemInfo: SystemInfo | null;
  children: React.ReactNode;
}

export function AppShell({
  activeTab,
  setActiveTab,
  backendOnline,
  systemInfo,
  children,
}: AppShellProps) {
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [jobsOpen, setJobsOpen] = useState(false);
  const [activeJobsCount, setActiveJobsCount] = useState(0);
  const [sidebarFilter, setSidebarFilter] = useState('');
  const [paletteQuery, setPaletteQuery] = useState('');
  const [paletteSelectedIdx, setPaletteSelectedIdx] = useState(0);

  const validTabIds = useMemo(() => new Set<string>(LAB_NAV_ITEMS.map((i) => i.id)), []);

  // Restore active tab from URL ?tab=... or localStorage on initial load
  useEffect(() => {
    if (typeof window === 'undefined') return;
    const params = new URLSearchParams(window.location.search);
    const urlTab = params.get('tab');
    const savedTab = window.localStorage.getItem('ai_lab_active_tab');
    const target = urlTab && validTabIds.has(urlTab)
      ? urlTab
      : savedTab && validTabIds.has(savedTab)
        ? savedTab
        : null;
    if (target && target !== activeTab) {
      setActiveTab(target as TabId);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Sync activeTab to URL query parameter and localStorage
  useEffect(() => {
    if (typeof window === 'undefined') return;
    window.localStorage.setItem('ai_lab_active_tab', activeTab);
    const url = new URL(window.location.href);
    if (url.searchParams.get('tab') !== activeTab) {
      url.searchParams.set('tab', activeTab);
      window.history.replaceState(null, '', url.toString());
    }
  }, [activeTab]);

  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const paletteInputRef = useRef<HTMLInputElement | null>(null);

  const currentIdx = useMemo(
    () => Math.max(0, LAB_NAV_ITEMS.findIndex((item) => item.id === activeTab)),
    [activeTab]
  );
  const currentItem = LAB_NAV_ITEMS[currentIdx] || LAB_NAV_ITEMS[0];
  const prevItem = currentIdx > 0 ? LAB_NAV_ITEMS[currentIdx - 1] : null;
  const nextItem = currentIdx < LAB_NAV_ITEMS.length - 1 ? LAB_NAV_ITEMS[currentIdx + 1] : null;

  const groupedNav = useMemo(() => {
    const q = sidebarFilter.trim().toLowerCase();
    const filtered = q
      ? LAB_NAV_ITEMS.filter(
          (item) =>
            item.label.toLowerCase().includes(q) ||
            item.description.toLowerCase().includes(q) ||
            (item.phase && item.phase.toLowerCase().includes(q)) ||
            item.keywords.some((k) => k.toLowerCase().includes(q))
        )
      : LAB_NAV_ITEMS;

    const groups: { category: string; items: LabNavItem[] }[] = [];
    for (const item of filtered) {
      let group = groups.find((g) => g.category === item.category);
      if (!group) {
        group = { category: item.category, items: [] };
        groups.push(group);
      }
      group.items.push(item);
    }
    return groups;
  }, [sidebarFilter]);

  const paletteMatches = useMemo(() => {
    const q = paletteQuery.trim().toLowerCase();
    if (!q) return LAB_NAV_ITEMS;
    return LAB_NAV_ITEMS.filter(
      (item) =>
        item.label.toLowerCase().includes(q) ||
        item.category.toLowerCase().includes(q) ||
        item.description.toLowerCase().includes(q) ||
        (item.phase && item.phase.toLowerCase().includes(q)) ||
        item.keywords.some((k) => k.toLowerCase().includes(q))
    );
  }, [paletteQuery]);

  const openPalette = () => {
    setPaletteQuery('');
    setPaletteSelectedIdx(0);
    const dlg = dialogRef.current;
    if (dlg && !dlg.open) {
      dlg.showModal();
      setTimeout(() => paletteInputRef.current?.focus(), 0);
    }
  };

  const closePalette = () => {
    const dlg = dialogRef.current;
    if (dlg && dlg.open) {
      dlg.close();
    }
  };

  const handleSelectTab = (id: TabId) => {
    setActiveTab(id);
    setMobileMenuOpen(false);
    closePalette();
    if (typeof window !== 'undefined') {
      window.scrollTo({ top: 0, behavior: 'smooth' });
    }
  };

  // Global Cmd+K / Ctrl+K shortcut for Command Palette
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        if (dialogRef.current?.open) {
          closePalette();
        } else {
          openPalette();
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  useEffect(() => {
    setPaletteSelectedIdx(0);
  }, [paletteQuery]);

  const handlePaletteKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      setPaletteSelectedIdx((prev) =>
        paletteMatches.length ? (prev + 1) % paletteMatches.length : 0
      );
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setPaletteSelectedIdx((prev) =>
        paletteMatches.length ? (prev - 1 + paletteMatches.length) % paletteMatches.length : 0
      );
    } else if (e.key === 'Enter' && paletteMatches[paletteSelectedIdx]) {
      e.preventDefault();
      handleSelectTab(paletteMatches[paletteSelectedIdx].id);
    }
  };

  const CurrentIcon = currentItem.icon;

  return (
    <div className="min-h-screen text-slate-100 flex">
      {/* Mobile Sidebar Backdrop */}
      {mobileMenuOpen && (
        <div
          className="fixed inset-0 z-40 bg-slate-950/75 backdrop-blur-sm lg:hidden"
          onClick={() => setMobileMenuOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Left Sidebar Navigation */}
      <aside
        aria-label="Laboratuvar Navigasyonu"
        className={`fixed lg:sticky top-0 left-0 z-50 h-screen flex flex-col border-r border-slate-800/80 bg-slate-950/95 backdrop-blur-xl transition-all duration-200 ${
          sidebarCollapsed ? 'lg:w-[74px]' : 'lg:w-[276px]'
        } ${
          mobileMenuOpen ? 'translate-x-0 w-[280px]' : '-translate-x-full lg:translate-x-0'
        }`}
      >
        {/* Brand Header */}
        <div className="flex items-center justify-between px-4 py-4 border-b border-slate-800/80">
          <button
            onClick={() => handleSelectTab('journey')}
            className="flex items-center gap-3 text-left min-w-0 group"
          >
            <div className="w-9 h-9 shrink-0 rounded-xl bg-gradient-to-tr from-indigo-600 via-indigo-500 to-cyan-400 p-[2px] shadow-lg shadow-indigo-500/20">
              <div className="w-full h-full bg-slate-950 rounded-[10px] flex items-center justify-center">
                <Sparkles className="w-4 h-4 text-indigo-400 group-hover:scale-110 transition-transform" />
              </div>
            </div>
            {!sidebarCollapsed && (
              <div className="min-w-0">
                <div className="flex items-center gap-1.5">
                  <span className="font-bold text-sm tracking-tight text-white truncate">
                    AI Research Lab
                  </span>
                  <span className="text-[10px] font-semibold px-1.5 py-0.5 rounded-full bg-indigo-500/15 text-indigo-300 border border-indigo-500/25">
                    v1.2
                  </span>
                </div>
                <p className="text-[11px] text-slate-400 truncate">
                  Local-First AI Platform
                </p>
              </div>
            )}
          </button>

          <button
            onClick={() => setMobileMenuOpen(false)}
            className="lg:hidden p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800"
            aria-label="Menüyü kapat"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Sidebar Search Input */}
        {!sidebarCollapsed && (
          <div className="px-3 pt-3 pb-2">
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="text"
                value={sidebarFilter}
                onChange={(e) => setSidebarFilter(e.target.value)}
                placeholder="Modül filtrele..."
                aria-label="Modül filtrele"
                className="w-full pl-8 pr-7 py-1.5 text-xs rounded-lg bg-slate-900/90 border border-slate-800 text-slate-200 placeholder:text-slate-500 focus:outline-none focus:border-indigo-500/60"
              />
              {sidebarFilter && (
                <button
                  onClick={() => setSidebarFilter('')}
                  className="absolute right-2 top-1/2 -translate-y-1/2 text-slate-500 hover:text-slate-300"
                  aria-label="Filtreyi temizle"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              )}
            </div>
          </div>
        )}

        {/* Categorized Scrollable Nav */}
        <nav className="flex-1 overflow-y-auto px-2.5 py-2 space-y-4">
          {groupedNav.map((group) => (
            <div key={group.category}>
              {!sidebarCollapsed && (
                <div className="px-2.5 mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                  {group.category}
                </div>
              )}
              <div className="space-y-0.5">
                {group.items.map((item) => {
                  const Icon = item.icon;
                  const isActive = item.id === activeTab;
                  return (
                    <button
                      key={item.id}
                      id={`nav-${item.id}-btn`}
                      onClick={() => handleSelectTab(item.id)}
                      title={sidebarCollapsed ? `${item.label} (${item.phase || ''})` : undefined}
                      aria-current={isActive ? 'page' : undefined}
                      className={`w-full flex items-center ${
                        sidebarCollapsed ? 'justify-center px-2' : 'justify-between px-2.5'
                      } py-2 rounded-lg text-xs font-medium transition-all ${
                        isActive
                          ? 'bg-indigo-600/90 text-white shadow-md shadow-indigo-600/25'
                          : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/60'
                      }`}
                    >
                      <span className="flex items-center gap-2.5 min-w-0">
                        <Icon
                          className={`w-4 h-4 shrink-0 ${
                            isActive ? 'text-white' : item.accent
                          }`}
                        />
                        {!sidebarCollapsed && <span className="truncate">{item.label}</span>}
                      </span>
                      {!sidebarCollapsed && item.phase && (
                        <span
                          className={`text-[10px] px-1.5 py-0.5 rounded font-mono shrink-0 ${
                            isActive ? 'bg-white/20 text-white' : item.badgeClass
                          }`}
                        >
                          {item.phase}
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>
            </div>
          ))}
          {groupedNav.length === 0 && !sidebarCollapsed && (
            <p className="px-3 py-6 text-xs text-center text-slate-500">
              Eşleşen laboratuvar bulunamadı.
            </p>
          )}
        </nav>

        {/* Sidebar Footer: Collapse Toggle & Docs */}
        <div className="border-t border-slate-800/80 p-2.5 flex items-center justify-between gap-2">
          {!sidebarCollapsed && (
            <a
              href={`${API_BASE_URL}/docs`}
              target="_blank"
              rel="noreferrer"
              className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-[11px] text-slate-400 hover:text-indigo-300 hover:bg-slate-800/60 transition-colors"
            >
              <ExternalLink className="w-3.5 h-3.5" />
              <span>Swagger API</span>
            </a>
          )}
          <button
            onClick={() => setSidebarCollapsed((c) => !c)}
            className="hidden lg:flex items-center justify-center p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800/70 transition-colors ml-auto"
            title={sidebarCollapsed ? 'Kenar çubuğunu genişlet' : 'Kenar çubuğunu daralt'}
            aria-label={sidebarCollapsed ? 'Kenar çubuğunu genişlet' : 'Kenar çubuğunu daralt'}
          >
            {sidebarCollapsed ? (
              <PanelLeftOpen className="w-4 h-4" />
            ) : (
              <PanelLeftClose className="w-4 h-4" />
            )}
          </button>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* Clean Sticky Top Header */}
        <header className="sticky top-0 z-30 glass-panel border-b border-slate-800/80 px-4 md:px-6 py-3 backdrop-blur-xl">
          <div className="max-w-7xl mx-auto flex items-center justify-between gap-3">
            {/* Left: Mobile Menu + Active Lab Breadcrumb */}
            <div className="flex items-center gap-3 min-w-0">
              <button
                onClick={() => setMobileMenuOpen(true)}
                className="lg:hidden p-2 rounded-lg bg-slate-900/90 border border-slate-800 text-slate-300 hover:text-white"
                aria-label="Navigasyon menüsünü aç"
              >
                <Menu className="w-4 h-4" />
              </button>

              <div className="w-8 h-8 rounded-lg bg-slate-900 border border-slate-800 hidden sm:flex items-center justify-center shrink-0">
                <CurrentIcon className={`w-4 h-4 ${currentItem.accent}`} />
              </div>

              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <h1 className="text-sm md:text-base font-semibold text-white truncate">
                    {currentItem.label}
                  </h1>
                  {currentItem.phase && (
                    <span
                      className={`text-[10px] font-mono px-1.5 py-0.5 rounded shrink-0 ${currentItem.badgeClass}`}
                    >
                      {currentItem.phase}
                    </span>
                  )}
                </div>
                <p className="text-[11px] text-slate-400 truncate hidden md:block">
                  {currentItem.description}
                </p>
              </div>
            </div>

            {/* Right: Quick Search (Cmd+K), Prev/Next Phase, Status Pills */}
            <div className="flex items-center gap-2 shrink-0">
              <button
                onClick={openPalette}
                className="flex items-center gap-2 px-3 py-1.5 rounded-lg bg-slate-900/90 hover:bg-slate-800 border border-slate-800 text-xs text-slate-400 hover:text-slate-200 transition-colors"
                title="Hızlı Lab Arama (⌘K)"
              >
                <Search className="w-3.5 h-3.5" />
                <span className="hidden sm:inline">Hızlı Geçiş...</span>
                <kbd className="hidden md:inline-block px-1.5 py-0.5 text-[10px] font-mono rounded bg-slate-800 text-slate-400 border border-slate-700">
                  ⌘K
                </kbd>
              </button>

              {/* Step-by-step Prev / Next Phase */}
              <div className="hidden xl:flex items-center rounded-lg bg-slate-900/90 border border-slate-800 p-0.5">
                <button
                  onClick={() => prevItem && handleSelectTab(prevItem.id)}
                  disabled={!prevItem}
                  title={prevItem ? `Önceki: ${prevItem.label}` : 'İlk modül'}
                  className="p-1.5 rounded-md text-slate-400 hover:text-white hover:bg-slate-800 disabled:opacity-30 disabled:pointer-events-none transition-colors"
                  aria-label="Önceki modül"
                >
                  <ChevronLeft className="w-3.5 h-3.5" />
                </button>
                <span className="px-2 text-[11px] font-mono text-slate-500">
                  {currentIdx + 1}/{LAB_NAV_ITEMS.length}
                </span>
                <button
                  onClick={() => nextItem && handleSelectTab(nextItem.id)}
                  disabled={!nextItem}
                  title={nextItem ? `Sonraki: ${nextItem.label}` : 'Son modül'}
                  className="p-1.5 rounded-md text-slate-400 hover:text-white hover:bg-slate-800 disabled:opacity-30 disabled:pointer-events-none transition-colors"
                  aria-label="Sonraki modül"
                >
                  <ChevronRight className="w-3.5 h-3.5" />
                </button>
              </div>

              {/* Background Jobs Drawer Trigger */}
              <button
                onClick={() => setJobsOpen(true)}
                className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-slate-900/90 hover:bg-slate-800 border border-slate-800 text-[11px] font-mono text-slate-300 transition-colors"
                title="Arka Plan Görevleri (/api/v1/jobs)"
              >
                <Activity className={`w-3.5 h-3.5 ${activeJobsCount > 0 ? 'text-amber-400 animate-pulse' : 'text-indigo-400'}`} />
                <span className="hidden sm:inline">Görevler</span>
                {activeJobsCount > 0 && (
                  <span className="px-1.5 py-0.2 rounded-full bg-amber-500/20 text-amber-300 text-[10px]">
                    {activeJobsCount}
                  </span>
                )}
              </button>

              {/* Backend Status */}
              <div
                className="hidden sm:flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-slate-900/90 border border-slate-800 text-[11px] font-mono"
                title={backendOnline ? `Bağlı: ${API_BASE_URL}` : 'Backend çevrimdışı'}
              >
                <span
                  className={`w-2 h-2 rounded-full ${
                    backendOnline ? 'bg-emerald-400 animate-pulse' : 'bg-rose-400'
                  }`}
                />
                <span className="text-slate-300">{backendOnline ? 'API Aktif' : 'Offline'}</span>
              </div>

              {/* Hardware Badge */}
              <div className="hidden md:flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-indigo-950/40 border border-indigo-800/40 text-indigo-300 text-[11px] font-mono">
                <Zap className="w-3.5 h-3.5 text-indigo-400" />
                <span className="max-w-[140px] truncate">
                  {systemInfo?.device || 'CPU / MPS'}
                </span>
              </div>
            </div>
          </div>
        </header>

        {/* Active Lab Content */}
        <main className="flex-1 max-w-7xl w-full mx-auto p-4 sm:p-6 md:p-8 space-y-8">
          {children}
        </main>

        {/* Footer */}
        <footer className="border-t border-slate-800/80 py-3.5 px-6 text-xs text-slate-500 glass-panel">
          <div className="max-w-7xl mx-auto flex flex-col sm:flex-row items-center justify-between gap-2">
            <span>
              Local AI Research Lab v1.2 • Mimari &amp; Geliştirme: <strong className="text-slate-300 font-medium">Kenan AY</strong> • Kütahya-TÜRKİYE • 2026
            </span>
            <span className="font-mono text-[11px] text-slate-500">
              Hızlı geçiş için <kbd className="px-1.5 py-0.5 rounded bg-slate-800 text-slate-300">⌘K</kbd>
            </span>
          </div>
        </footer>
      </div>

      {/* Background Jobs Slide-Over Drawer */}
      <JobsDrawer
        open={jobsOpen}
        onClose={() => setJobsOpen(false)}
        onActiveCountChange={setActiveJobsCount}
      />

      {/* Global Toast Notifications */}
      <ToastContainer />

      {/* Native <dialog> Command Palette */}
      <dialog
        ref={dialogRef}
        onClick={(e) => {
          if (e.target === dialogRef.current) closePalette();
        }}
        className="w-full max-w-xl rounded-2xl bg-slate-900/95 text-slate-100 border border-slate-700/80 shadow-2xl p-0 overflow-hidden backdrop:bg-slate-950/70 backdrop:backdrop-blur-sm"
      >
        <div className="flex items-center gap-3 px-4 py-3 border-b border-slate-800">
          <Search className="w-4 h-4 text-indigo-400 shrink-0" />
          <input
            ref={paletteInputRef}
            type="text"
            value={paletteQuery}
            onChange={(e) => setPaletteQuery(e.target.value)}
            onKeyDown={handlePaletteKeyDown}
            placeholder="Laboratuvar veya konu ara (örn. LoRA, RAG, Attention, BPE, Security)..."
            className="flex-1 bg-transparent text-sm text-white placeholder:text-slate-500 focus:outline-none"
          />
          <button
            onClick={closePalette}
            className="text-[11px] font-mono px-1.5 py-0.5 rounded bg-slate-800 text-slate-400 hover:text-white"
          >
            ESC
          </button>
        </div>

        <div className="max-h-[380px] overflow-y-auto p-2 space-y-1">
          {paletteMatches.map((item, idx) => {
            const Icon = item.icon;
            const selected = idx === paletteSelectedIdx;
            return (
              <button
                key={item.id}
                onClick={() => handleSelectTab(item.id)}
                onMouseEnter={() => setPaletteSelectedIdx(idx)}
                className={`w-full flex items-center justify-between gap-3 px-3 py-2.5 rounded-xl text-left transition-colors ${
                  selected
                    ? 'bg-indigo-600/25 border border-indigo-500/40 text-white'
                    : 'border border-transparent text-slate-300 hover:bg-slate-800/60'
                }`}
              >
                <div className="flex items-center gap-3 min-w-0">
                  <div className="w-8 h-8 rounded-lg bg-slate-800/90 flex items-center justify-center shrink-0">
                    <Icon className={`w-4 h-4 ${item.accent}`} />
                  </div>
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="text-sm font-medium truncate">{item.label}</span>
                      {item.phase && (
                        <span className={`text-[10px] font-mono px-1.5 py-0.5 rounded ${item.badgeClass}`}>
                          {item.phase}
                        </span>
                      )}
                    </div>
                    <p className="text-xs text-slate-400 truncate">{item.description}</p>
                  </div>
                </div>
                <span className="text-[10px] text-slate-500 shrink-0 hidden sm:inline">
                  {item.category}
                </span>
              </button>
            );
          })}
          {paletteMatches.length === 0 && (
            <div className="py-10 text-center text-sm text-slate-500">
              &ldquo;{paletteQuery}&rdquo; ile eşleşen laboratuvar bulunamadı.
            </div>
          )}
        </div>
      </dialog>
    </div>
  );
}
