'use client';

import React from 'react';
import { TabId } from '@/types/lab';
import { AppShell } from '@/components/AppShell';
import { useLabState } from '@/hooks/useLabState';
import { JourneyTab } from '@/components/labs/JourneyTab';
import { DataLabTab } from '@/components/labs/DataLabTab';
import { TokenizerTab } from '@/components/labs/TokenizerTab';
import { TensorTab } from '@/components/labs/TensorTab';
import { AttentionTab } from '@/components/labs/AttentionTab';
import { TransformerTab } from '@/components/labs/TransformerTab';
import { MiniGptTab } from '@/components/labs/MiniGptTab';
import { SimulatorTab } from '@/components/labs/SimulatorTab';
import { ApplicationsTab } from '@/components/labs/ApplicationsTab';
import { MlopsTab } from '@/components/labs/MlopsTab';
import { SecurityTab } from '@/components/labs/SecurityTab';
import { WorkspaceTab } from '@/components/labs/WorkspaceTab';
import { TrainingTab } from '@/components/labs/TrainingTab';
import { EvaluationTab } from '@/components/labs/EvaluationTab';
import { RagTab } from '@/components/labs/RagTab';
import { FinetuningTab } from '@/components/labs/FinetuningTab';
import { MultimodalTab } from '@/components/labs/MultimodalTab';
import { ScalingTab } from '@/components/labs/ScalingTab';
import { AtlasTab } from '@/components/labs/AtlasTab';
import { PostTrainingTab } from '@/components/labs/PostTrainingTab';
import { ServingTab } from '@/components/labs/ServingTab';

export default function Home() {
  const ctx = useLabState();

  return (
    <AppShell
      activeTab={ctx.activeTab as TabId}
      setActiveTab={(tab) => ctx.setActiveTab(tab)}
      backendOnline={ctx.backendOnline}
      systemInfo={ctx.systemInfo}
    >
        
        {/* ========================================================= */}
        {/* TAB 1: GUIDED JOURNEY */}
        {/* ========================================================= */}
        {ctx.activeTab === 'journey' && <JourneyTab ctx={ctx} />}

        {/* ========================================================= */}
        {/* TAB 2: DATA LAB (Faz 1 & Faz 2) */}
        {/* ========================================================= */}
        {ctx.activeTab === 'datalab' && <DataLabTab ctx={ctx} />}

        {/* ========================================================= */}
        {/* TAB: TOKENIZER LAB (FAZ 3) */}
        {/* ========================================================= */}
        {ctx.activeTab === 'tokenizer' && <TokenizerTab ctx={ctx} />}

        {/* ========================================================= */}
        {/* TAB: TENSOR & NEURAL NETWORK LAB (FAZ 4) */}
        {/* ========================================================= */}
        {ctx.activeTab === 'tensor' && <TensorTab ctx={ctx} />}

        {/* ========================================================= */}
        {/* TAB: ATTENTION & MULTI-HEAD ATTENTION LAB (FAZ 5) */}
        {/* ========================================================= */}
        {ctx.activeTab === 'attention' && <AttentionTab ctx={ctx} />}

        {/* ========================================================= */}
        {/* TAB: TRANSFORMER LAB (FAZ 6)                              */}
        {/* ========================================================= */}
        {ctx.activeTab === 'transformer' && <TransformerTab ctx={ctx} />}

        {/* ========================================================= */}
        {/* TAB: MINI-GPT (FAZ 7)                                     */}
        {/* ========================================================= */}
        {ctx.activeTab === 'minigpt' && <MiniGptTab ctx={ctx} />}

        {/* ========================================================= */}
        {/* FAZ 17: SYSTEMS & SIMULATION LAB (BÖLÜM 102 & 103) */}
        {/* ========================================================= */}
        {ctx.activeTab === 'simulator' && <SimulatorTab ctx={ctx} />}

        {/* ==================================================================== */}
        {/* FAZ 19: AI APPLICATIONS LAB VIEW (BÖLÜM 105)                         */}
        {/* ==================================================================== */}
        {ctx.activeTab === 'applications' && <ApplicationsTab ctx={ctx} />}

        {/* ==================================================================== */}
        {/* FAZ 20: PRODUCTION / MLOPS LAB VIEW (BÖLÜM 106)                      */}
        {/* ==================================================================== */}
        {ctx.activeTab === 'mlops' && <MlopsTab ctx={ctx} />}

        {/* ==================================================================== */}
        {/* FAZ 21: AI SECURITY LAB VIEW (BÖLÜM 107)                             */}
        {/* ==================================================================== */}
        {ctx.activeTab === 'security' && <SecurityTab ctx={ctx} />}

        {/* ========================================================= */}
        {/* TAB 4: WORKSPACE */}
        {/* ========================================================= */}
        {ctx.activeTab === 'workspace' && <WorkspaceTab ctx={ctx} />}

        {/* ========================================================================= */}
        {/* FAZ 8: TRAINING LAB & OPTIMIZER ENGINE VIEW                                */}
        {/* ========================================================================= */}
        {ctx.activeTab === 'training' && <TrainingTab ctx={ctx} />}

        {/* ==========================================
            FAZ 9: EVALUATION LAB & MODEL COMPARISON
            ========================================== */}
        {ctx.activeTab === 'evaluation' && <EvaluationTab ctx={ctx} />}

        {/* ==========================================
            FAZ 10: RAG (RETRIEVAL-AUGMENTED GENERATION) & CHUNKING STUDIO
            ========================================== */}
        {ctx.activeTab === 'rag' && <RagTab ctx={ctx} />}

        {/* ==================================================================== */}
        {/* Faz 11: Fine-Tuning Lab & Model Adaptation (LoRA, QLoRA, SFT)         */}
        {/* ==================================================================== */}
        {ctx.activeTab === 'finetuning' && <FinetuningTab ctx={ctx} />}

        {/* ==================================================================== */}
        {/* Faz 12: Multimodal & Vision-Language Models (VLM)                    */}
        {/* ==================================================================== */}
        {ctx.activeTab === 'multimodal' && <MultimodalTab ctx={ctx} />}

        {/* ==================================================================== */}
        {/* FAZ 13 & 18: SCALING & DISTRIBUTED SYSTEMS LAB VIEW                  */}
        {/* ==================================================================== */}
        {ctx.activeTab === 'scaling' && <ScalingTab ctx={ctx} />}

        {/* ==================================================================== */}
        {/* FAZ 14: ARCHITECTURE ATLAS LAB VIEW (BÖLÜM 100)                      */}
        {/* ==================================================================== */}
        {ctx.activeTab === 'atlas' && <AtlasTab ctx={ctx} />}

        {/* ============================================================= */}
        {/* FAZ 15: POST-TRAINING LAB (BÖLÜM 101)                         */}
        {/* ============================================================= */}
        {ctx.activeTab === 'post_training' && <PostTrainingTab ctx={ctx} />}

        {/* ============================================================= */}
        {/* FAZ 16: INFERENCE & SERVING LAB (BÖLÜM 33.2 - 33.4)          */}
        {/* ============================================================= */}
        {ctx.activeTab === 'serving' && <ServingTab ctx={ctx} />}
    </AppShell>
  );
}
