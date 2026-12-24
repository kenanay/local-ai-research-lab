"""
Tensor Operasyonları ve Bellek Düzeni Modülü (Faz 4)

Tensor rank, shape, stride, contiguity, broadcasting ve GEMM (Matris Çarpımı)
analiz ve simülasyon motoru.
"""

import math
import time
from typing import Dict, Any, List, Tuple, Optional
import torch


class TensorOps:
    """Tensor temelleri, bellek layout'u ve lineer cebir operasyonları."""

    @staticmethod
    def inspect_tensor(
        shape: List[int],
        dtype_str: str = "float32",
        simulate_transpose: bool = False
    ) -> Dict[str, Any]:
        """
        Verilen shape ve dtype'a göre tensörün anatomisini, bellek stride'larını
        ve contiguous durumunu analiz eder.
        """
        dtype_map = {
            "float32": (torch.float32, 4),
            "bfloat16": (torch.bfloat16, 2),
            "float16": (torch.float16, 2),
            "int64": (torch.int64, 8),
            "int32": (torch.int32, 4),
            "int8": (torch.int8, 1),
            "bool": (torch.bool, 1)
        }

        dtype, bytes_per_elem = dtype_map.get(dtype_str, (torch.float32, 4))
        
        # Güvenli shape denetimi
        safe_shape = [max(1, int(s)) for s in shape]
        numel = math.prod(safe_shape)
        
        # Bellek hesabı
        total_bytes = numel * bytes_per_elem
        memory_str = f"{total_bytes} bytes"
        if total_bytes >= 1024 * 1024:
            memory_str = f"{total_bytes / (1024 * 1024):.2f} MB"
        elif total_bytes >= 1024:
            memory_str = f"{total_bytes / 1024:.2f} KB"

        # Gerçek tensör oluşturarak stride ve contiguity doğrulaması
        t = torch.zeros(safe_shape, dtype=dtype)
        original_stride = list(t.stride())
        is_contig = t.is_contiguous()

        stride_display = original_stride
        if simulate_transpose and len(safe_shape) >= 2:
            t_transposed = t.transpose(-1, -2)
            stride_display = list(t_transposed.stride())
            is_contig = t_transposed.is_contiguous()

        rank = len(safe_shape)
        rank_names = {
            0: "0D - Scalar (Skaler Sayı)",
            1: "1D - Vector (Vektör / 1D Dizi)",
            2: "2D - Matrix (Matris [Satır, Sütun])",
            3: "3D - Tensor ([Batch, Seq_Len, Embedding_Dim])",
            4: "4D - Multi-Head Attention Tensor ([Batch, Heads, Seq_Len, Head_Dim])"
        }
        rank_description = rank_names.get(rank, f"{rank}D Yüksek Boyutlu Tensör")

        # Stride açıklaması
        stride_explanations = []
        for dim_idx, s in enumerate(stride_display):
            stride_explanations.append(
                f"Boyut {dim_idx} üzerinde 1 eleman ilerlemek bellekte {s} eleman ({s * bytes_per_elem} byte) atlar."
            )

        return {
            "shape": list(t_transposed.shape) if simulate_transpose and len(safe_shape) >= 2 else safe_shape,
            "rank": rank,
            "rank_description": rank_description,
            "dtype": dtype_str,
            "bytes_per_element": bytes_per_elem,
            "numel": numel,
            "total_bytes": total_bytes,
            "memory_formatted": memory_str,
            "stride": stride_display,
            "is_contiguous": is_contig,
            "stride_explanations": stride_explanations,
            "pedagogy": {
                "why_stride_matters": "GPU ve CPU önbellekleri (L1/L2 Cache), ardışık (contiguous) belleğe eriştiğinde maksimum bellek bant genişliğine ulaşır.",
                "view_vs_reshape": "Non-contiguous tensörlerde `.view()` bellek hatası fırlatır; `.contiguous().view()` veya `.reshape()` kullanılmalıdır."
            }
        }

    @staticmethod
    def check_broadcasting(shape_a: List[int], shape_b: List[int]) -> Dict[str, Any]:
        """
        NumPy / PyTorch broadcasting kurallarını sağdan sola hizalayarak
        adım adım simüle eder ve pedagojik döküm üretir.
        """
        a = [int(s) for s in shape_a]
        b = [int(s) for s in shape_b]
        
        max_len = max(len(a), len(b))
        # Başa 1 ekleyerek hizala
        padded_a = [1] * (max_len - len(a)) + a
        padded_b = [1] * (max_len - len(b)) + b
        
        aligned_steps = []
        is_compatible = True
        result_shape = []
        error_dimension = None

        for idx in range(max_len):
            dim_from_right = max_len - idx
            val_a = padded_a[idx]
            val_b = padded_b[idx]

            dim_compatible = (val_a == val_b) or (val_a == 1) or (val_b == 1)
            target_dim = max(val_a, val_b)
            
            if not dim_compatible:
                is_compatible = False
                if error_dimension is None:
                    error_dimension = f"Sağdan {dim_from_right}. eksen (Boyut index {idx})"

            explanation = ""
            if val_a == val_b:
                explanation = f"Eşit boyutlar ({val_a} == {val_b}): Değişiklik gerekmez."
            elif val_a == 1:
                explanation = f"A'nın boyutu 1: B'nin boyutu olan {val_b}'ye kopyalanarak genişletilir."
            elif val_b == 1:
                explanation = f"B'nin boyutu 1: A'nın boyutu olan {val_a}'ya kopyalanarak genişletilir."
            else:
                explanation = f"HATA! {val_a} ve {val_b} ne eşit ne de biri 1. Broadcasting imkansız!"

            aligned_steps.append({
                "axis_from_left": idx,
                "axis_from_right": -dim_from_right,
                "dim_a": val_a,
                "dim_b": val_b,
                "compatible": dim_compatible,
                "output_dim": target_dim if dim_compatible else None,
                "explanation": explanation
            })
            if dim_compatible:
                result_shape.append(target_dim)

        return {
            "shape_a": a,
            "shape_b": b,
            "padded_a": padded_a,
            "padded_b": padded_b,
            "is_compatible": is_compatible,
            "result_shape": result_shape if is_compatible else None,
            "error_dimension": error_dimension,
            "steps": aligned_steps,
            "rule_summary": "İki boyut uyumludur ancak ve ancak: 1) Birbirine eşitlerse VEYA 2) Biri 1 ise.",
            "fix_tip": "Boyut uyuşmazlığında `.unsqueeze()` veya `.view()` kullanarak eksik boyuta 1 ekleyebilirsiniz." if not is_compatible else "Tensörler otomatik olarak bellekte fiziksel kopyalama yapmadan (stride=0 ile) genişletilecektir."
        }

    @staticmethod
    def simulate_gemm(
        matrix_a: List[List[float]],
        matrix_b: List[List[float]],
        bias: Optional[List[float]] = None
    ) -> Dict[str, Any]:
        """
        C = A x B + bias matris çarpımını çalıştırır, hücre hücre dot-product
        adım dökümünü üretir ve FLOPs hesaplar.
        """
        rows_a = len(matrix_a)
        cols_a = len(matrix_a[0]) if rows_a > 0 else 0
        rows_b = len(matrix_b)
        cols_b = len(matrix_b[0]) if rows_b > 0 else 0

        if cols_a != rows_b:
            raise ValueError(
                f"Matris Çarpımı Geçersiz Boyutlar! A'nın sütun sayısı ({cols_a}), "
                f"B'nin satır sayısına ({rows_b}) eşit olmalıdır! ({rows_a}x{cols_a}) x ({rows_b}x{cols_b})"
            )

        k_dim = cols_a
        m_dim = rows_a
        n_dim = cols_b

        # Adım adım hücre çarpım hesabı
        c_matrix = []
        cell_calculations = []

        for i in range(m_dim):
            row_c = []
            for j in range(n_dim):
                terms = []
                acc = 0.0
                for k in range(k_dim):
                    val_a = matrix_a[i][k]
                    val_b = matrix_b[k][j]
                    prod = val_a * val_b
                    acc += prod
                    terms.append({
                        "a_idx": f"A[{i}][{k}]",
                        "a_val": round(val_a, 3),
                        "b_idx": f"B[{k}][{j}]",
                        "b_val": round(val_b, 3),
                        "product": round(prod, 3)
                    })
                
                b_val = 0.0
                if bias is not None and len(bias) > j:
                    b_val = bias[j]
                    acc += b_val

                rounded_acc = round(acc, 4)
                row_c.append(rounded_acc)

                formula_str = " + ".join([f"({t['a_val']} × {t['b_val']})" for t in terms])
                if bias is not None and len(bias) > j:
                    formula_str += f" + {b_val} (bias)"
                formula_str += f" = {rounded_acc}"

                cell_calculations.append({
                    "row": i,
                    "col": j,
                    "dot_product_terms": terms,
                    "bias_added": b_val,
                    "result": rounded_acc,
                    "formula": f"C[{i}][{j}] = " + formula_str
                })
            c_matrix.append(row_c)

        # FLOPs hesabı: her hücre için k adet çarpma + k-1 toplama + bias toplama ~= 2 * M * N * K
        total_flops = 2 * m_dim * n_dim * k_dim

        return {
            "shape_a": [m_dim, k_dim],
            "shape_b": [k_dim, n_dim],
            "shape_c": [m_dim, n_dim],
            "matrix_c": c_matrix,
            "cell_steps": cell_calculations,
            "total_flops": total_flops,
            "formula_notation": f"C[{m_dim}x{n_dim}] = A[{m_dim}x{k_dim}] × B[{k_dim}x{n_dim}]" + (" + bias" if bias else ""),
            "pedagogy": {
                "inner_dimension": f"Ortak boyut K = {k_dim}. Çarpım sonrası bu eksen toplanarak (reduction) yok edilir.",
                "complexity": f"Zaman Karmaşıklığı: O(M · N · K) = {total_flops // 2:,} çarpma işlemi."
            }
        }

    @staticmethod
    def benchmark_gemm(m: int = 512, k: int = 512, n: int = 512) -> Dict[str, Any]:
        """
        Aynı boyuttaki GEMM operasyonunu PyTorch CPU ve (varsa) Apple Silicon MPS Metal
        üzerinde çalıştırarak süre ve TFLOPs kıyaslaması yapar.
        """
        flops = 2 * m * n * k
        t_a = torch.randn(m, k, dtype=torch.float32)
        t_b = torch.randn(k, n, dtype=torch.float32)

        # CPU Benchmark
        # Isınma (Warmup)
        _ = torch.matmul(t_a, t_b)
        
        start_cpu = time.perf_counter()
        iterations = 5
        for _ in range(iterations):
            _ = torch.matmul(t_a, t_b)
        cpu_duration_sec = (time.perf_counter() - start_cpu) / iterations
        cpu_tflops = (flops / cpu_duration_sec) / 1e12

        # MPS (Metal Performance Shaders) Benchmark
        mps_available = torch.backends.mps.is_available()
        mps_results = None

        if mps_available:
            try:
                device_mps = torch.device("mps")
                t_a_mps = t_a.to(device_mps)
                t_b_mps = t_b.to(device_mps)
                
                # MPS Warmup & Sync
                _ = torch.matmul(t_a_mps, t_b_mps)
                torch.mps.synchronize()

                start_mps = time.perf_counter()
                for _ in range(iterations):
                    _ = torch.matmul(t_a_mps, t_b_mps)
                torch.mps.synchronize()
                mps_duration_sec = (time.perf_counter() - start_mps) / iterations
                mps_tflops = (flops / mps_duration_sec) / 1e12

                speedup = round(cpu_duration_sec / max(mps_duration_sec, 1e-9), 1)
                mps_results = {
                    "duration_ms": round(mps_duration_sec * 1000, 2),
                    "tflops": round(mps_tflops, 4),
                    "gflops": round(mps_tflops * 1000, 1),
                    "speedup_vs_cpu": f"{speedup}x daha hızlı"
                }
            except Exception as e:
                mps_results = {"error": str(e)}

        return {
            "matrix_dims": f"[{m}x{k}] × [{k}x{n}]",
            "total_flops": flops,
            "cpu": {
                "duration_ms": round(cpu_duration_sec * 1000, 2),
                "tflops": round(cpu_tflops, 4),
                "gflops": round(cpu_tflops * 1000, 1)
            },
            "mps_metal": mps_results,
            "hardware_note": "Apple Silicon'ın birleşik bellek mimarisinde (Unified Memory Architecture), CPU ve Metal GPU aynı bellek havuzunu paylaşır. GEMM işlemleri GPU matris çekirdeklerinde (AMX / Metal) paralelleştirilir."
        }
