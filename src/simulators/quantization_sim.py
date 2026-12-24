"""Local AI Research Lab - Quantization Simulator
Bölüm 103.3 (Simulation Lab): Comparing Numeric Precision Formats
(FP32, BF16, FP16, FP8 E4M3/E5M2, INT8, INT4, NF4).
Theoretical memory footprints, Signal-to-Quantization-Noise Ratio (SQNR),
hardware architecture compatibility, and speedup factors.
"""

from dataclasses import dataclass
from typing import Dict, Any, List, Optional
import math


@dataclass
class NumericFormatSpec:
    key: str
    name: str
    total_bits: int
    bytes_per_value: float
    sign_bits: int
    exponent_bits: int
    mantissa_bits: int
    dynamic_range_exp: str
    min_cuda_arch: str
    target_usage: str
    typical_sqnr_db: float  # Signal-to-Quantization-Noise Ratio in dB
    description: str


NUMERIC_FORMATS: Dict[str, NumericFormatSpec] = {
    "fp32": NumericFormatSpec(
        key="fp32",
        name="FP32 (Single Precision)",
        total_bits=32,
        bytes_per_value=4.0,
        sign_bits=1,
        exponent_bits=8,
        mantissa_bits=23,
        dynamic_range_exp="~1e-38 ile ~3e38",
        min_cuda_arch="Tüm Donanımlar",
        target_usage="Klasik eğitim referansı, optimizer durumları (Adam master weights).",
        typical_sqnr_db=140.0,
        description="Tam hassasiyet. Sayısal taşma veya hassasiyet kaybı riski sıfırdır, ancak VRAM ve bellek bant genişliğini tüketir."
    ),
    "bf16": NumericFormatSpec(
        key="bf16",
        name="BF16 (Bfloat16 / Brain Floating Point)",
        total_bits=16,
        bytes_per_value=2.0,
        sign_bits=1,
        exponent_bits=8,
        mantissa_bits=7,
        dynamic_range_exp="~1e-38 ile ~3e38 (FP32 ile aynı)",
        min_cuda_arch="Ampere (SM 8.0+) / Apple M-series",
        target_usage="Modern LLM eğitimi ve fine-tuning standardı (Llama-3, Mistral).",
        typical_sqnr_db=45.0,
        description="FP32 ile aynı 8-bit üsse sahiptir, bu sayede gradyan taşması (overflow/underflow) yaşamaz. Loss scaler gerektirmez."
    ),
    "fp16": NumericFormatSpec(
        key="fp16",
        name="FP16 (Half Precision)",
        total_bits=16,
        bytes_per_value=2.0,
        sign_bits=1,
        exponent_bits=5,
        mantissa_bits=10,
        dynamic_range_exp="~6e-5 ile ~65504",
        min_cuda_arch="Volta / Turing (SM 7.0+)",
        target_usage="Eski GPU'larda çıkarım ve eğitim (Dinamik Loss Scaling zorunludur).",
        typical_sqnr_db=62.0,
        description="Daha yüksek hassasiyet (10-bit mantis), ancak dar dinamik aralık. Büyük gradyanlarda kolayca Inf/NaN üretir."
    ),
    "fp8_e4m3": NumericFormatSpec(
        key="fp8_e4m3",
        name="FP8 E4M3 (Forward Pass)",
        total_bits=8,
        bytes_per_value=1.0,
        sign_bits=1,
        exponent_bits=4,
        mantissa_bits=3,
        dynamic_range_exp="-448 ile +448",
        min_cuda_arch="Ada Lovelace / Hopper (SM 8.9+ / SM 9.0+)",
        target_usage="Transformer Engine forward pass aktivasyon ve ağırlıkları.",
        typical_sqnr_db=28.0,
        description="Hopper mimarisinde matris çarpımını (GEMM) 2 kat hızlandırır. INT8'e göre aykırı değerleri (outliers) daha iyi korur."
    ),
    "fp8_e5m2": NumericFormatSpec(
        key="fp8_e5m2",
        name="FP8 E5M2 (Backward Pass)",
        total_bits=8,
        bytes_per_value=1.0,
        sign_bits=1,
        exponent_bits=5,
        mantissa_bits=2,
        dynamic_range_exp="~5.7e-5 ile ~57344 (FP16 benzeri)",
        min_cuda_arch="Ada Lovelace / Hopper (SM 8.9+ / SM 9.0+)",
        target_usage="Transformer Engine backward pass gradyanları.",
        typical_sqnr_db=20.0,
        description="Daha geniş dinamik aralık sunarak küçük gradyanların sıfırlanmasını (underflow) engeller."
    ),
    "int8": NumericFormatSpec(
        key="int8",
        name="INT8 (Uniform Symmetric / Affine)",
        total_bits=8,
        bytes_per_value=1.0,
        sign_bits=1,
        exponent_bits=0,
        mantissa_bits=7,
        dynamic_range_exp="-128 ile +127",
        min_cuda_arch="Turing (SM 7.5+)",
        target_usage="Çıkarım (LLM.int8(), SmoothQuant) ve 8-bit AdamW optimizer.",
        typical_sqnr_db=38.0,
        description="Doğrusal ızgara (scale/zero-point). Dağılımın merkezindeki ağırlıkları mükemmel modeller, ancak uç aykırı değerlerde hata artar."
    ),
    "int4": NumericFormatSpec(
        key="int4",
        name="INT4 (AWQ / GPTQ / ExLlama)",
        total_bits=4,
        bytes_per_value=0.5,
        sign_bits=1,
        exponent_bits=0,
        mantissa_bits=3,
        dynamic_range_exp="-8 ile +7",
        min_cuda_arch="Ampere (SM 8.0+) / Turing (SM 7.5+)",
        target_usage="Tüketici GPU'larında (RTX 3060/4090) 70B model çıkarımı.",
        typical_sqnr_db=22.0,
        description="Ağırlıkları 4-bit tamsayıya sıkıştırır (grup boyutu 128 ile ölçeklenir). Bellek kullanımını FP16'ya göre %75 azaltır."
    ),
    "nf4": NumericFormatSpec(
        key="nf4",
        name="NF4 (NormalFloat4 - QLoRA)",
        total_bits=4,
        bytes_per_value=0.5,
        sign_bits=1,
        exponent_bits=0,
        mantissa_bits=0,  # Quantile distribution
        dynamic_range_exp="Standart Normal Dağılım [-1, 1]",
        min_cuda_arch="Tüm Donanımlar (bitsandbytes)",
        target_usage="QLoRA fine-tuning taban model ağırlıkları.",
        typical_sqnr_db=26.5,
        description="Normal dağılım kuantilleri üzerine inşa edilmiş bilgi-teorisi açısından en optimal 4-bit veri tipidir (Dettmers et al. 2023)."
    ),
}


class QuantizationSimulator:
    """Simulates numeric formats, memory reduction ratios, quantization error (SQNR),
    and hardware throughput speedups across model scales.
    """

    @classmethod
    def get_formats_catalog(cls) -> List[Dict[str, Any]]:
        """Returns the full catalog of numeric formats."""
        return [
            {
                "key": spec.key,
                "name": spec.name,
                "total_bits": spec.total_bits,
                "bytes_per_value": spec.bytes_per_value,
                "sign_bits": spec.sign_bits,
                "exponent_bits": spec.exponent_bits,
                "mantissa_bits": spec.mantissa_bits,
                "dynamic_range": spec.dynamic_range_exp,
                "min_cuda_arch": spec.min_cuda_arch,
                "target_usage": spec.target_usage,
                "typical_sqnr_db": spec.typical_sqnr_db,
                "description": spec.description,
            }
            for spec in NUMERIC_FORMATS.values()
        ]

    @classmethod
    def compare_model_sizes(
        cls,
        model_params_b: float = 7.0,
    ) -> Dict[str, Any]:
        """Compares memory requirements and speedups for a given model size across all formats.
        
        Args:
            model_params_b: Model size in billions of parameters.
        """
        results = []
        fp16_bytes = model_params_b * 1e9 * 2.0
        fp16_gb = fp16_bytes / 1e9

        for spec in NUMERIC_FORMATS.values():
            weight_gb = (model_params_b * 1e9 * spec.bytes_per_value) / 1e9
            # Add small metadata overhead for 4-bit grouped scales/zeros (approx 10-15%)
            if spec.total_bits == 4:
                weight_gb *= 1.12
            
            compression_ratio = round(fp16_gb / weight_gb, 2)
            memory_saved_pct = round((1.0 - (weight_gb / fp16_gb)) * 100.0, 1)

            # Estimated memory bandwidth speedup in decode phase (strictly memory-bound):
            # Speedup ~ FP16 bytes / Quant bytes
            bandwidth_speedup = round(2.0 / spec.bytes_per_value, 2)

            results.append({
                "format_key": spec.key,
                "name": spec.name,
                "bits": spec.total_bits,
                "weight_vram_gb": round(weight_gb, 2),
                "compression_ratio_vs_fp16": f"{compression_ratio}x",
                "memory_saved_pct": memory_saved_pct,
                "decode_bandwidth_speedup": f"{bandwidth_speedup}x",
                "sqnr_db": spec.typical_sqnr_db,
                "hardware_support": spec.min_cuda_arch,
                "quality_tier": "Kayıpsız" if spec.total_bits >= 16 else ("Minimal Kayıp" if spec.total_bits == 8 else "Kabul Edilebilir Kayıp"),
            })

        return {
            "model_params_b": model_params_b,
            "baseline_fp16_gb": round(fp16_gb, 2),
            "comparison": results,
            "takeaway": (
                f"{model_params_b}B parametreli bir model FP16'da {fp16_gb:.1f} GB yer kaplarken, "
                f"NF4 veya INT4 ile ~{fp16_gb/3.5:.1f} GB'a inerek 12GB/16GB tüketici GPU'larında rahatlıkla çalışabilir."
            ),
        }
