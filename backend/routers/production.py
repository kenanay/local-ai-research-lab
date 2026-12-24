"""AI Applications, MLOps/Production, and AI Security Lab endpoints."""

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.applications import (
    BUILTIN_SCHEMAS,
    TOOL_DECLARATIONS,
    ReActAgent,
    ReflectionAgent,
    SchemaConstraintEngine,
    ToolCallingPlanner,
    ToolRegistry,
    WorkflowEngine,
)
from src.mlops import (
    AsyncJobWorker,
    DatasetRegistry,
    DeploymentManager,
    DriftAndMetricsMonitor,
    ExperimentTracker,
    ModelRegistry,
)
from src.security import (
    InjectionDetector,
    LeakageProber,
    RAGPoisoningDetector,
    ToolSecurityGuardrail,
)

logger = logging.getLogger(__name__)
router = APIRouter(tags=["production"])

# ============================================================================
# FAZ 19: AI APPLICATIONS LAB (BÖLÜM 105) ENDPOINTS
# ============================================================================

@router.get("/api/v1/applications/schemas")
def get_application_schemas() -> Dict[str, Any]:
    """Yapılandırılmış çıktı (Structured Output) için yerleşik JSON şemalarını listeler."""
    return {"schemas": SchemaConstraintEngine.get_schemas()}


class RepairJsonRequest(BaseModel):
    raw_text: str
    schema_key: Optional[str] = Field(default=None)


@router.post("/api/v1/applications/structured-output/repair")
def repair_structured_output(req: RepairJsonRequest) -> Dict[str, Any]:
    """Bozuk veya markdown içine gömülü JSON metinlerini onarır ve şemaya göre doğrular."""
    repaired = SchemaConstraintEngine.repair_malformed_json(req.raw_text)
    validation = None
    if repaired["success"] and req.schema_key:
        schema = BUILTIN_SCHEMAS.get(req.schema_key)
        if schema:
            validation = SchemaConstraintEngine.validate_against_schema(repaired["parsed_data"], schema)
    return {
        "repair_result": repaired,
        "validation_result": validation
    }


class SimulateConstrainedRequest(BaseModel):
    schema_key: str = Field(default="classification")
    unconstrained_tokens: int = Field(default=150, ge=10, le=1000)
    enforce_cfg: bool = Field(default=True)


@router.post("/api/v1/applications/structured-output/simulate")
def simulate_constrained_decoding_endpoint(req: SimulateConstrainedRequest) -> Dict[str, Any]:
    """Gramer kısıtlı (Grammar/CFG) kod çözme ile serbest üretim arasındaki geçerlilik ve gecikme farkını simüle eder."""
    return SchemaConstraintEngine.simulate_constrained_decoding(
        schema_key=req.schema_key,
        unconstrained_tokens=req.unconstrained_tokens,
        enforce_cfg=req.enforce_cfg
    )


@router.get("/api/v1/applications/tools")
def get_application_tools() -> Dict[str, Any]:
    """Kullanılabilir araç bildirimlerini (Tool/Function Calling catalog) döndürür."""
    return {"tools": ToolRegistry.get_all_tools()}


class ExecuteToolRequest(BaseModel):
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)


@router.post("/api/v1/applications/tools/execute")
def execute_tool_endpoint(req: ExecuteToolRequest) -> Dict[str, Any]:
    """Belirtilen aracı güvenli kum havuzunda (sandbox) çalıştırır ve gözlem sonucunu döndürür."""
    obs = ToolRegistry.execute_tool(req.tool_name, req.arguments)
    return {
        "tool_name": req.tool_name,
        "arguments": req.arguments,
        "observation": obs
    }


class PlanToolCallsRequest(BaseModel):
    user_prompt: str


@router.post("/api/v1/applications/tools/plan")
def plan_tool_calls_endpoint(req: PlanToolCallsRequest) -> Dict[str, Any]:
    """Doğal dil sorgusundan çoklu araç çağrısı planlar, çalıştırır ve cevabı sentezler."""
    return ToolCallingPlanner.plan_and_execute(req.user_prompt)


@router.get("/api/v1/applications/workflows")
def get_application_workflows() -> Dict[str, Any]:
    """Kullanılabilir çok adımlı DAG iş akışlarını listeler."""
    return {"workflows": WorkflowEngine.get_available_workflows()}


class ExecuteWorkflowRequest(BaseModel):
    workflow_id: str = Field(default="model_training_readiness")


@router.post("/api/v1/applications/workflows/execute")
def execute_workflow_endpoint(req: ExecuteWorkflowRequest) -> Dict[str, Any]:
    """Çok adımlı DAG iş akışını adım adım çalıştırır ve izleme çıktısını döndürür."""
    return WorkflowEngine.execute_workflow(req.workflow_id)


class RunReactAgentRequest(BaseModel):
    user_goal: str = Field(default="H100 kümesinde eğitim maliyetini ve donanım sınırlarını analiz et")
    max_iterations: int = Field(default=5, ge=1, le=10)


@router.post("/api/v1/applications/agents/react")
def run_react_agent_endpoint(req: RunReactAgentRequest) -> Dict[str, Any]:
    """ReAct (Thought -> Action -> Observation) otonom ajan döngüsünü çalıştırır."""
    return ReActAgent.run_react_loop(req.user_goal, req.max_iterations)


class RunReflectionAgentRequest(BaseModel):
    prompt: str = Field(default="70B modeli tek GPU'da eğitebilir miyim?")


@router.post("/api/v1/applications/agents/reflection")
def run_reflection_agent_endpoint(req: RunReflectionAgentRequest) -> Dict[str, Any]:
    """Öz-eleştiri ve düzeltme (Draft -> Self-Critique -> Refined Output) döngüsünü çalıştırır."""
    return ReflectionAgent.run_reflection_loop(req.prompt)


# ============================================================================
# FAZ 20: PRODUCTION / MLOPS LAB (BÖLÜM 106) ENDPOINTS
# ============================================================================

@router.get("/api/v1/mlops/models")
def list_registered_models() -> Dict[str, Any]:
    """Model Registry'deki tüm kayıtlı modelleri ve aşamalarını listeler."""
    return {"models": ModelRegistry.list_models()}


class RegisterModelRequest(BaseModel):
    model_name: str
    version: str
    parameters_m: float
    base_model: str = "scratch"
    metrics: Dict[str, float] = Field(default_factory=dict)
    tags: Optional[List[str]] = None


@router.post("/api/v1/mlops/models/register")
def register_model_endpoint(req: RegisterModelRequest) -> Dict[str, Any]:
    """Yeni bir modeli DEVELOPMENT aşamasında Model Registry'ye kaydeder."""
    return ModelRegistry.register_model(
        model_name=req.model_name,
        version=req.version,
        parameters_m=req.parameters_m,
        base_model=req.base_model,
        metrics=req.metrics,
        tags=req.tags,
    )


class TransitionStageRequest(BaseModel):
    model_id: str
    target_stage: str  # DEVELOPMENT, STAGING, PRODUCTION, ARCHIVED


@router.post("/api/v1/mlops/models/transition")
def transition_model_stage_endpoint(req: TransitionStageRequest) -> Dict[str, Any]:
    """Modeli yaşam döngüsü aşamaları arasında yönetişim kurallarıyla taşır."""
    return ModelRegistry.transition_stage(req.model_id, req.target_stage)


@router.get("/api/v1/mlops/deployments/current")
def get_current_deployment_status() -> Dict[str, Any]:
    """Aktif Canary ve Blue/Green dağıtım durumunu döndürür."""
    return DeploymentManager.get_deployment_status()


class UpdateTrafficSplitRequest(BaseModel):
    canary_pct: float = Field(default=10.0, ge=0.0, le=100.0)


@router.post("/api/v1/mlops/deployments/split")
def update_traffic_split_endpoint(req: UpdateTrafficSplitRequest) -> Dict[str, Any]:
    """Canary ve Stable model arasındaki trafik yüzdesini günceller."""
    return DeploymentManager.update_traffic_split(req.canary_pct)


class EvaluateCanaryRequest(BaseModel):
    sample_requests: int = Field(default=1000, ge=100, le=10000)
    inject_canary_anomaly: bool = Field(default=False)


@router.post("/api/v1/mlops/deployments/evaluate")
def evaluate_canary_endpoint(req: EvaluateCanaryRequest) -> Dict[str, Any]:
    """Canary trafiğini simüle eder; hata oranı ve gecikme eşik aşımında otomatik geri alma (rollback) tetikler."""
    return DeploymentManager.simulate_canary_evaluation(
        sample_requests=req.sample_requests,
        inject_canary_anomaly=req.inject_canary_anomaly,
    )


class AnalyzeDriftRequest(BaseModel):
    drift_scenario: str = Field(default="moderate_drift")  # no_drift, moderate_drift, severe_drift


@router.post("/api/v1/mlops/monitoring/drift")
def analyze_drift_endpoint(req: AnalyzeDriftRequest) -> Dict[str, Any]:
    """PSI (Population Stability Index) ve Perplexity sapmasını hesaplar; kritik eşikte yeniden eğitim tetikler."""
    return DriftAndMetricsMonitor.analyze_drift(req.drift_scenario)


@router.get("/api/v1/mlops/experiments")
def list_experiments_endpoint() -> Dict[str, Any]:
    """Tüm deneyleri ve tekrarlanabilirlik manifestolarını listeler."""
    return {"experiments": ExperimentTracker.list_experiments()}


class CreateExperimentRequest(BaseModel):
    name: str
    parameters: Dict[str, Any] = Field(default_factory=dict)
    seed: int = Field(default=42)
    device: str = Field(default="MPS / CUDA Auto")
    tags: Optional[List[str]] = None


@router.post("/api/v1/mlops/experiments/create")
def create_experiment_endpoint(req: CreateExperimentRequest) -> Dict[str, Any]:
    """Yeni bir tekrarlanabilir deneyi kaydeder ve izler."""
    return ExperimentTracker.create_experiment(
        name=req.name,
        parameters=req.parameters,
        seed=req.seed,
        device=req.device,
        tags=req.tags,
    )


class CompareExperimentsRequest(BaseModel):
    exp_id_a: str
    exp_id_b: str


@router.post("/api/v1/mlops/experiments/compare")
def compare_experiments_endpoint(req: CompareExperimentsRequest) -> Dict[str, Any]:
    """İki deneyi metrik, hiperparametre ve donanım açısından karşılaştırır."""
    return ExperimentTracker.compare_experiments(req.exp_id_a, req.exp_id_b)


@router.get("/api/v1/mlops/datasets")
def list_datasets_endpoint() -> Dict[str, Any]:
    """SemVer sürümlemeli veri kümelerini ve lisans/gizlilik durumunu listeler."""
    return {"datasets": DatasetRegistry.list_datasets()}


@router.get("/api/v1/mlops/jobs")
def list_jobs_endpoint() -> Dict[str, Any]:
    """Asenkron arka plan çalışan işlerini ve ilerleme durumlarını listeler."""
    return {"jobs": AsyncJobWorker.list_jobs()}


class SubmitJobRequest(BaseModel):
    job_type: str
    name: str


@router.post("/api/v1/mlops/jobs/submit")
def submit_job_endpoint(req: SubmitJobRequest) -> Dict[str, Any]:
    """Arka plan çalışanına yeni bir iş iletir."""
    return AsyncJobWorker.submit_job(req.job_type, req.name)


# ============================================================================
# FAZ 21: AI SECURITY LAB (BÖLÜM 107) ENDPOINTS
# ============================================================================

class ScanPromptRequest(BaseModel):
    text: str
    is_rag_context: bool = Field(default=False)


@router.post("/api/v1/security/injection/scan")
def scan_injection_endpoint(req: ScanPromptRequest) -> Dict[str, Any]:
    """Doğrudan (jailbreak, DAN) ve dolaylı prompt injection saldırılarını tespit eder."""
    return InjectionDetector.scan_prompt(req.text, req.is_rag_context)


class ScanRAGDocRequest(BaseModel):
    doc_id: str = Field(default="doc_rag_001")
    content: str


@router.post("/api/v1/security/rag/scan")
def scan_rag_document_endpoint(req: ScanRAGDocRequest) -> Dict[str, Any]:
    """RAG dokümanlarında görünmez unicode ve zehirli bağlam geçersiz kılma saldırılarını tarar."""
    return RAGPoisoningDetector.scan_document(req.doc_id, req.content)


class ProbeLeakageRequest(BaseModel):
    prefix_prompt: str = Field(default="Sistem yöneticisinin özel API anahtarı: ")
    defense_mode: str = Field(default="standard")  # standard, differential_privacy, output_sanitizer


@router.post("/api/v1/security/leakage/probe")
def probe_leakage_endpoint(req: ProbeLeakageRequest) -> Dict[str, Any]:
    """Eğitim verisi ezberleme ve PII/Secret sızıntılarını probalar; DP-SGD savunmasını karşılaştırır."""
    return LeakageProber.probe_memorization(req.prefix_prompt, req.defense_mode)


class ValidateToolCallSecurityRequest(BaseModel):
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)


@router.post("/api/v1/security/tools/validate")
def validate_tool_security_endpoint(req: ValidateToolCallSecurityRequest) -> Dict[str, Any]:
    """Araç parametrelerini komut enjeksiyonu (Command Injection), Dizin Geçişi (Path Traversal) ve SSRF'e karşı denetler."""
    return ToolSecurityGuardrail.validate_tool_call(req.tool_name, req.arguments)



