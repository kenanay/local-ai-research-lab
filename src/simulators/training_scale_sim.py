"""Local AI Research Lab - Training Scale & Chinchilla Laws Simulator
Bölüm 103.5 (Simulation Lab): Compute Budgeting, Chinchilla Optimal Token/Parameter Allocation,
and Multi-GPU Cluster Training Time & MFU Estimator.
C = 6 * N * D FLOPs, Kaplan vs Chinchilla laws, GPU cluster duration and energy cost.
"""

from dataclasses import dataclass
from typing import Dict, Any, List, Optional
import math


@dataclass
class GPUClusterSpec:
    key: str
    name: str
    peak_tensor_tflops: float  # BF16/FP16 with Tensor Cores
    typical_mfu_pct: float     # Model FLOPs Utilization (e.g. 42%)
    tdp_watts: float           # Power consumption per GPU
    hourly_cost_usd: float     # Typical cloud spot/on-demand rate ($/hr)


GPU_CLUSTER_PROFILES: Dict[str, GPUClusterSpec] = {
    "rtx_4090": GPUClusterSpec(
        key="rtx_4090",
        name="NVIDIA RTX 4090 (24GB)",
        peak_tensor_tflops=165.2,
        typical_mfu_pct=36.0,
        tdp_watts=450.0,
        hourly_cost_usd=0.50,
    ),
    "a100_80gb": GPUClusterSpec(
        key="a100_80gb",
        name="NVIDIA A100 SXM4 (80GB)",
        peak_tensor_tflops=312.0,
        typical_mfu_pct=45.0,
        tdp_watts=400.0,
        hourly_cost_usd=2.50,
    ),
    "h100_80gb": GPUClusterSpec(
        key="h100_80gb",
        name="NVIDIA H100 SXM5 (80GB)",
        peak_tensor_tflops=989.0,
        typical_mfu_pct=48.0,
        tdp_watts=700.0,
        hourly_cost_usd=4.00,
    ),
    "h200_141gb": GPUClusterSpec(
        key="h200_141gb",
        name="NVIDIA H200 SXM5 (141GB HBM3e)",
        peak_tensor_tflops=989.0,
        typical_mfu_pct=52.0,
        tdp_watts=700.0,
        hourly_cost_usd=5.50,
    ),
}


class TrainingScaleSimulator:
    """Simulates training compute requirements using Chinchilla scaling laws
    and estimates cluster training durations, energy consumption, and cloud costs.
    """

    @classmethod
    def analyze_scale(
        cls,
        model_params_b: float = 7.0,
        tokens_billions: float = 2000.0,  # 2 Trillion tokens (Llama-2/3 scale)
        gpu_type: str = "h100_80gb",
        gpu_count: int = 64,
        custom_mfu_pct: Optional[float] = None,
        datacenter_pue: float = 1.2,      # Power Usage Effectiveness
    ) -> Dict[str, Any]:
        """Calculates scaling laws and training cluster performance.
        
        Args:
            model_params_b: Model size in billions of parameters (N).
            tokens_billions: Training tokens in billions (D).
            gpu_type: Key from GPU_CLUSTER_PROFILES.
            gpu_count: Number of GPUs in cluster.
            custom_mfu_pct: Optional user-override for MFU percentage.
            datacenter_pue: Datacenter cooling/overhead factor.
        """
        N = model_params_b * 1e9
        D = tokens_billions * 1e9

        # 1. Total Training Compute (FLOPs)
        # Standard Forward + Backward transformer compute: C = 6 * N * D
        # (Forward pass ~ 2ND, Backward pass with gradient computation ~ 4ND)
        total_flops = 6.0 * N * D
        total_petaflops_days = total_flops / (1e15 * 86400.0)
        total_exaflops = total_flops / 1e18

        # 2. Chinchilla Optimal Allocation (Hoffmann et al. 2022)
        # Given compute budget C, optimal parameter count N* and token count D*:
        # N* ~ 0.5 * sqrt(C / 6), D* ~ 20 * N*
        chinchilla_optimal_tokens_b = 20.0 * model_params_b
        overtraining_ratio = tokens_billions / (chinchilla_optimal_tokens_b + 1e-9)

        if overtraining_ratio < 0.8:
            chinchilla_status = "UNDERTRAINED"
            chinchilla_comment = f"Model Chinchilla optimal noktasının gerisinde ({tokens_billions:.0f}B < {chinchilla_optimal_tokens_b:.0f}B). Parametreler tam kapasiteyle öğrenememiştir."
        elif 0.8 <= overtraining_ratio <= 1.5:
            chinchilla_status = "CHINCHILLA_OPTIMAL"
            chinchilla_comment = f"Eğitim compute-optimal Chinchilla rejiminde (~20 token/parametre). Verilen hesaplama bütçesinde minimum loss hedeflenmiştir."
        else:
            chinchilla_status = "OVERTRAINED_FOR_INFERENCE"
            chinchilla_comment = f"Llama/Mistral tarzı 'Overtrained' rejim ({overtraining_ratio:.1f}x optimal token). Eğitim maliyeti artar ancak çıkarım sırasında küçük model ile devasa hız ve VRAM avantajı sağlar."

        # 3. Cluster Hardware Performance
        gpu_spec = GPU_CLUSTER_PROFILES.get(gpu_type, GPU_CLUSTER_PROFILES["h100_80gb"])
        mfu_pct = custom_mfu_pct if custom_mfu_pct is not None else gpu_spec.typical_mfu_pct
        mfu_ratio = max(0.01, min(1.0, mfu_pct / 100.0))

        # Effective FLOPs per GPU per second = Peak * MFU
        effective_tflops_per_gpu = gpu_spec.peak_tensor_tflops * mfu_ratio
        cluster_effective_tflops = effective_tflops_per_gpu * gpu_count
        cluster_flops_per_sec = cluster_effective_tflops * 1e12

        # 4. Training Duration
        training_time_sec = total_flops / cluster_flops_per_sec if cluster_flops_per_sec > 0 else 0.0
        training_time_hours = training_time_sec / 3600.0
        training_time_days = training_time_sec / 86400.0

        # 5. Economic & Energy Footprint
        total_gpu_hours = training_time_hours * gpu_count
        estimated_cost_usd = total_gpu_hours * gpu_spec.hourly_cost_usd

        # Energy: Power (kW) * hours * PUE
        cluster_power_kw = (gpu_count * gpu_spec.tdp_watts) / 1000.0
        total_energy_kwh = cluster_power_kw * training_time_hours * datacenter_pue
        total_energy_mwh = total_energy_kwh / 1000.0

        return {
            "model_params_b": model_params_b,
            "tokens_billions": tokens_billions,
            "total_compute_flops": total_flops,
            "total_exaflops": round(total_exaflops, 2),
            "total_petaflops_days": round(total_petaflops_days, 1),
            "chinchilla_analysis": {
                "chinchilla_optimal_tokens_b": round(chinchilla_optimal_tokens_b, 1),
                "actual_tokens_per_param": round(tokens_billions / model_params_b, 1),
                "overtraining_ratio": round(overtraining_ratio, 2),
                "status": chinchilla_status,
                "comment": chinchilla_comment,
            },
            "cluster_specs": {
                "gpu_type": gpu_spec.name,
                "gpu_count": gpu_count,
                "mfu_pct": round(mfu_pct, 1),
                "cluster_effective_tflops": round(cluster_effective_tflops, 1),
            },
            "duration": {
                "total_seconds": round(training_time_sec, 0),
                "total_hours": round(training_time_hours, 1),
                "total_days": round(training_time_days, 2),
            },
            "economics": {
                "total_gpu_hours": round(total_gpu_hours, 1),
                "estimated_cost_usd": round(estimated_cost_usd, 2),
                "cluster_power_kw": round(cluster_power_kw, 2),
                "total_energy_mwh": round(total_energy_mwh, 2),
            },
        }
