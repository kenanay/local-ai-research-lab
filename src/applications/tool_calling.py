"""Local AI Research Lab - Tool Calling & Function Calling Engine
Faz 19: AI Applications
- Function declaration schemas (OpenAI / Anthropic compatible tool definitions)
- Tool invocation planning from natural language queries
- Multi-tool parallel dispatch
- Safe sandbox execution & observation formatting
"""

from typing import Dict, Any, List, Optional
import math
import json


# Standard Built-in Tool Declarations
TOOL_DECLARATIONS: Dict[str, Dict[str, Any]] = {
    "calculate_math": {
        "name": "calculate_math",
        "description": "Temel ve bilimsel matematiksel ifadeleri güvenli şekilde hesaplar.",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Hesaplanacak matematiksel ifade (örneğin: '6 * 70e9 * 2e12 / 1e18')"
                }
            },
            "required": ["expression"]
        }
    },
    "search_hardware_specs": {
        "name": "search_hardware_specs",
        "description": "GPU ve hızlandırıcı donanım teknik özelliklerini (VRAM, FP16 TFLOPS, HBM Bant Genişliği) arar.",
        "parameters": {
            "type": "object",
            "properties": {
                "gpu_model": {
                    "type": "string",
                    "description": "GPU model adı (örneğin: 'h100', 'a100', 'rtx4090', 'm3_max')"
                }
            },
            "required": ["gpu_model"]
        }
    },
    "query_cluster_status": {
        "name": "query_cluster_status",
        "description": "Dağıtık GPU kümesinin anlık düğüm, GPU doluluk ve ağ durumunu sorgular.",
        "parameters": {
            "type": "object",
            "properties": {
                "cluster_id": {
                    "type": "string",
                    "description": "Küme tanıtıcısı ('cluster-alpha', 'dgx-cluster-1')"
                }
            },
            "required": ["cluster_id"]
        }
    },
    "estimate_cluster_cost": {
        "name": "estimate_cluster_cost",
        "description": "Verilen GPU sayısı, saat ve donanım türü için bulut eğitim maliyetini hesaplar.",
        "parameters": {
            "type": "object",
            "properties": {
                "num_gpus": {"type": "integer", "description": "GPU adedi"},
                "hours": {"type": "number", "description": "Eğitim süresi (saat)"},
                "gpu_type": {"type": "string", "enum": ["h100", "a100", "rtx4090", "l40s"]}
            },
            "required": ["num_gpus", "hours", "gpu_type"]
        }
    }
}


class ToolRegistry:
    """Manages available tools and executes safe tool functions."""

    @classmethod
    def get_all_tools(cls) -> List[Dict[str, Any]]:
        return list(TOOL_DECLARATIONS.values())

    @classmethod
    def execute_tool(cls, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Safely executes a registered tool and returns structured output."""
        if tool_name == "calculate_math":
            expr = arguments.get("expression", "0")
            # Safe evaluation for math
            allowed_chars = set("0123456789+-*/().eE ")
            if not all(c in allowed_chars for c in expr):
                return {"error": "Güvensiz ifade: Yalnızca temel aritmetik karakterlere izin verilir."}
            try:
                # Use restricted eval for math
                result = eval(expr, {"__builtins__": {}}, {})
                return {"expression": expr, "result": result, "status": "success"}
            except Exception as e:
                return {"error": f"Hesaplama hatası: {str(e)}"}

        elif tool_name == "search_hardware_specs":
            model = arguments.get("gpu_model", "").lower().replace("-", "").replace(" ", "").replace("_", "")
            specs = {
                "h100": {"name": "NVIDIA H100 SXM5", "vram_gb": 80, "bandwidth_tb_s": 3.35, "fp16_tflops": 1979.0, "tdp_watts": 700},
                "a100": {"name": "NVIDIA A100 SXM4", "vram_gb": 80, "bandwidth_tb_s": 2.03, "fp16_tflops": 312.0, "tdp_watts": 400},
                "rtx4090": {"name": "NVIDIA GeForce RTX 4090", "vram_gb": 24, "bandwidth_tb_s": 1.01, "fp16_tflops": 165.0, "tdp_watts": 450},
                "m3max": {"name": "Apple M3 Max Unified", "vram_gb": 128, "bandwidth_tb_s": 0.40, "fp16_tflops": 35.0, "tdp_watts": 95},
            }
            matched_key = next((k for k in specs if k in model), "h100")
            return {"specs": specs[matched_key], "status": "success"}

        elif tool_name == "query_cluster_status":
            cid = arguments.get("cluster_id", "cluster-alpha")
            return {
                "cluster_id": cid,
                "total_nodes": 4,
                "total_gpus": 32,
                "active_jobs": 2,
                "gpu_utilization_pct": 92.5,
                "interconnect": "InfiniBand NDR 400Gbps",
                "health": "ALL_NODES_HEALTHY",
                "status": "success"
            }

        elif tool_name == "estimate_cluster_cost":
            gpus = arguments.get("num_gpus", 8)
            hours = arguments.get("hours", 24.0)
            gpu_type = arguments.get("gpu_type", "h100")
            rates = {"h100": 3.50, "a100": 2.20, "rtx4090": 0.80, "l40s": 1.60}
            rate_per_gpu_hour = rates.get(gpu_type, 3.50)
            total_cost = gpus * hours * rate_per_gpu_hour
            return {
                "num_gpus": gpus,
                "hours": hours,
                "gpu_type": gpu_type,
                "hourly_rate_per_gpu": rate_per_gpu_hour,
                "total_cost_usd": round(total_cost, 2),
                "status": "success"
            }

        return {"error": f"Bilinmeyen araç: '{tool_name}'"}


class ToolCallingPlanner:
    """Simulates LLM Function/Tool Calling planning, schema extraction,
    parallel tool dispatch, and observation formatting.
    """

    @classmethod
    def plan_and_execute(
        cls,
        user_prompt: str,
        enabled_tools: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Analyzes prompt intent, generates tool call plans, executes them,
        and constructs final synthesized response.
        """
        prompt_lower = user_prompt.lower()
        tool_calls: List[Dict[str, Any]] = []

        # Intent heuristic matching
        if any(w in prompt_lower for w in ["özellik", "donanım", "spec", "vram", "h100", "a100", "4090"]):
            # Target hardware lookup
            gpu = "h100" if "h100" in prompt_lower else ("a100" if "a100" in prompt_lower else ("rtx4090" if "4090" in prompt_lower else "h100"))
            tool_calls.append({
                "id": "call_hw_01",
                "tool_name": "search_hardware_specs",
                "arguments": {"gpu_model": gpu}
            })

        if any(w in prompt_lower for w in ["hesapla", "kaçtır", "çarp", "böl", "+", "*", "flop", "maliyet"]):
            if "maliyet" in prompt_lower or "dolar" in prompt_lower or "cost" in prompt_lower:
                tool_calls.append({
                    "id": "call_cost_02",
                    "tool_name": "estimate_cluster_cost",
                    "arguments": {"num_gpus": 8, "hours": 48.0, "gpu_type": "h100"}
                })
            else:
                tool_calls.append({
                    "id": "call_math_03",
                    "tool_name": "calculate_math",
                    "arguments": {"expression": "6 * 7e9 * 200e9 / 1e18"}
                })

        if any(w in prompt_lower for w in ["küme", "cluster", "sunucu", "düğüm", "durum"]):
            tool_calls.append({
                "id": "call_cluster_04",
                "tool_name": "query_cluster_status",
                "arguments": {"cluster_id": "cluster-alpha"}
            })

        # Default fallback tool call if none matched
        if not tool_calls:
            tool_calls.append({
                "id": "call_default_01",
                "tool_name": "search_hardware_specs",
                "arguments": {"gpu_model": "h100"}
            })

        # Execute planned tools
        execution_results: List[Dict[str, Any]] = []
        for tc in tool_calls:
            obs = ToolRegistry.execute_tool(tc["tool_name"], tc["arguments"])
            execution_results.append({
                "call_id": tc["id"],
                "tool_name": tc["tool_name"],
                "arguments": tc["arguments"],
                "observation": obs
            })

        # Synthesize conversational response from observations
        synthesized_text = f"Talebiniz doğrultusunda {len(tool_calls)} adet araç başarıyla çağrıldı ve çalıştırıldı.\n\n"
        for res in execution_results:
            synthesized_text += f"• **Araç [{res['tool_name']}] Çıktısı:** {json.dumps(res['observation'], ensure_ascii=False)}\n"

        return {
            "user_prompt": user_prompt,
            "tool_calls_count": len(tool_calls),
            "tool_calls": tool_calls,
            "executions": execution_results,
            "synthesized_response": synthesized_text,
            "latency_ms": round(25.0 + len(tool_calls) * 8.5, 2)
        }
