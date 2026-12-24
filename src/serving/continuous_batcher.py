"""
Continuous Batching & Iteration-Level Scheduling Engine (Bölüm 33.2 & Faz 16)
Simulates Orca / vLLM style dynamic iteration-level scheduling vs traditional static batching.
Demonstrates GPU bubble elimination, slot recycling, and throughput amplification.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional
import copy


@dataclass
class BatchRequest:
    id: str
    prompt: str
    prompt_len: int
    target_gen_len: int
    arrival_step: int = 0
    current_gen_tokens: int = 0
    status: str = "WAITING"  # WAITING, RUNNING, FINISHED
    start_step: Optional[int] = None
    finish_step: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "prompt": self.prompt,
            "prompt_len": self.prompt_len,
            "target_gen_len": self.target_gen_len,
            "arrival_step": self.arrival_step,
            "current_gen_tokens": self.current_gen_tokens,
            "status": self.status,
            "start_step": self.start_step,
            "finish_step": self.finish_step,
        }


DEFAULT_BENCHMARK_REQUESTS: List[Dict[str, Any]] = [
    {"id": "REQ-01", "prompt": "Python'da liste sıralama", "prompt_len": 24, "target_gen_len": 12, "arrival_step": 0},
    {"id": "REQ-02", "prompt": "Transformer mimarisinin tüm katmanlarını açıkla", "prompt_len": 64, "target_gen_len": 55, "arrival_step": 0},
    {"id": "REQ-03", "prompt": "Bugün hava nasıl?", "prompt_len": 15, "target_gen_len": 8, "arrival_step": 0},
    {"id": "REQ-04", "prompt": "FlashAttention bellek matematiği nedir?", "prompt_len": 48, "target_gen_len": 36, "arrival_step": 0},
    {"id": "REQ-05", "prompt": "Docker konteyner başlatma komutu", "prompt_len": 20, "target_gen_len": 14, "arrival_step": 4},
    {"id": "REQ-06", "prompt": "PostgreSQL indeks türleri ve B-Tree", "prompt_len": 35, "target_gen_len": 40, "arrival_step": 8},
]


class ContinuousBatchingSimulator:
    """
    Simulates and compares Static Batching vs Continuous (Iteration-Level) Batching.
    """

    @staticmethod
    def simulate_static_batching(
        requests_data: List[Dict[str, Any]],
        max_batch_size: int = 4,
    ) -> Dict[str, Any]:
        """
        In Static Batching:
        A batch of requests is scheduled together.
        The batch ONLY finishes when the SLOWEST request in that batch finishes.
        Requests arriving while the batch is running must wait in the queue.
        Faster finished requests produce idle GPU bubbles.
        """
        reqs = [
            BatchRequest(
                id=r["id"],
                prompt=r["prompt"],
                prompt_len=r["prompt_len"],
                target_gen_len=r["target_gen_len"],
                arrival_step=r.get("arrival_step", 0),
            )
            for r in requests_data
        ]

        current_step = 0
        total_tokens_generated = 0
        iteration_log = []

        unprocessed = list(reqs)
        completed_requests: List[BatchRequest] = []

        while unprocessed:
            # Pick next batch of up to max_batch_size
            current_batch = unprocessed[:max_batch_size]
            unprocessed = unprocessed[max_batch_size:]

            batch_max_gen = max(r.target_gen_len for r in current_batch)
            for r in current_batch:
                r.start_step = current_step
                r.status = "RUNNING"

            for step_in_batch in range(1, batch_max_gen + 1):
                current_step += 1
                active_tokens_this_step = 0

                for r in current_batch:
                    if r.current_gen_tokens < r.target_gen_len:
                        r.current_gen_tokens += 1
                        active_tokens_this_step += 1
                        total_tokens_generated += 1
                        if r.current_gen_tokens == r.target_gen_len:
                            r.finish_step = current_step
                            r.status = "FINISHED"

                idle_slots = max_batch_size - active_tokens_this_step
                iteration_log.append({
                    "step": current_step,
                    "active_requests": active_tokens_this_step,
                    "idle_slots": idle_slots,
                    "slot_utilization_pct": round((active_tokens_this_step / max_batch_size) * 100, 1),
                })

            completed_requests.extend(current_batch)

        total_latencies = [r.finish_step - r.arrival_step for r in completed_requests]
        avg_latency = sum(total_latencies) / len(total_latencies) if total_latencies else 0

        # Calculate bubble waste
        total_slots = current_step * max_batch_size
        active_slots = sum(log["active_requests"] for log in iteration_log)
        bubble_waste_pct = ((total_slots - active_slots) / max(1, total_slots)) * 100.0

        return {
            "mode": "Static Batching (Geleneksel Kaba Batchleme)",
            "max_batch_size": max_batch_size,
            "total_steps": current_step,
            "total_tokens_generated": total_tokens_generated,
            "average_request_latency_steps": round(avg_latency, 2),
            "bubble_waste_pct": round(bubble_waste_pct, 1),
            "effective_throughput_tok_step": round(total_tokens_generated / max(1, current_step), 2),
            "iteration_log": iteration_log[:30],  # preview
            "completed_requests": [r.to_dict() for r in completed_requests],
        }

    @staticmethod
    def simulate_continuous_batching(
        requests_data: List[Dict[str, Any]],
        max_batch_size: int = 4,
    ) -> Dict[str, Any]:
        """
        In Continuous (Iteration-Level) Batching:
        At EVERY iteration:
        - Running requests emit 1 token.
        - Finished requests are immediately evicted from the slot.
        - Waiting requests in queue are immediately admitted to fill the freed slots!
        - Zero GPU bubbles caused by early finishers.
        """
        all_reqs = [
            BatchRequest(
                id=r["id"],
                prompt=r["prompt"],
                prompt_len=r["prompt_len"],
                target_gen_len=r["target_gen_len"],
                arrival_step=r.get("arrival_step", 0),
            )
            for r in requests_data
        ]

        current_step = 0
        total_tokens_generated = 0
        iteration_log = []

        running_requests: List[BatchRequest] = []
        completed_requests: List[BatchRequest] = []

        while len(completed_requests) < len(all_reqs):
            current_step += 1

            # 1. Admit newly arrived / waiting requests if slots available
            available_slots = max_batch_size - len(running_requests)
            if available_slots > 0:
                waiting = [
                    r for r in all_reqs
                    if r.status == "WAITING" and r.arrival_step <= current_step
                ]
                to_admit = waiting[:available_slots]
                for r in to_admit:
                    r.status = "RUNNING"
                    r.start_step = current_step
                    running_requests.append(r)

            # 2. Step generation for running requests
            active_tokens_this_step = 0
            just_finished = []

            for r in running_requests:
                r.current_gen_tokens += 1
                active_tokens_this_step += 1
                total_tokens_generated += 1

                if r.current_gen_tokens >= r.target_gen_len:
                    r.status = "FINISHED"
                    r.finish_step = current_step
                    just_finished.append(r)
                    completed_requests.append(r)

            # 3. Evict finished requests to free slots for next iteration
            for f in just_finished:
                running_requests.remove(f)

            idle_slots = max_batch_size - active_tokens_this_step
            iteration_log.append({
                "step": current_step,
                "active_requests": active_tokens_this_step,
                "idle_slots": idle_slots,
                "slot_utilization_pct": round((active_tokens_this_step / max_batch_size) * 100, 1),
                "running_request_ids": [r.id for r in running_requests],
            })

            if current_step > 500:  # safety break
                break

        total_latencies = [r.finish_step - r.arrival_step for r in completed_requests]
        avg_latency = sum(total_latencies) / len(total_latencies) if total_latencies else 0

        total_slots = current_step * max_batch_size
        active_slots = sum(log["active_requests"] for log in iteration_log)
        bubble_waste_pct = ((total_slots - active_slots) / max(1, total_slots)) * 100.0

        return {
            "mode": "Continuous Batching (Orca / vLLM İterasyon Seviyesi Zamanlama)",
            "max_batch_size": max_batch_size,
            "total_steps": current_step,
            "total_tokens_generated": total_tokens_generated,
            "average_request_latency_steps": round(avg_latency, 2),
            "bubble_waste_pct": round(bubble_waste_pct, 1),
            "effective_throughput_tok_step": round(total_tokens_generated / max(1, current_step), 2),
            "iteration_log": iteration_log[:30],  # preview
            "completed_requests": [r.to_dict() for r in completed_requests],
        }

    @staticmethod
    def compare_batching_strategies(
        requests_data: Optional[List[Dict[str, Any]]] = None,
        max_batch_size: int = 4,
    ) -> Dict[str, Any]:
        """
        Runs both Static and Continuous batching on the same workload and returns
        head-to-head comparison metrics.
        """
        workload = requests_data or DEFAULT_BENCHMARK_REQUESTS

        static_res = ContinuousBatchingSimulator.simulate_static_batching(workload, max_batch_size)
        continuous_res = ContinuousBatchingSimulator.simulate_continuous_batching(workload, max_batch_size)

        throughput_speedup = continuous_res["effective_throughput_tok_step"] / max(0.01, static_res["effective_throughput_tok_step"])
        latency_reduction_pct = ((static_res["average_request_latency_steps"] - continuous_res["average_request_latency_steps"]) / max(1.0, static_res["average_request_latency_steps"])) * 100.0
        steps_saved = static_res["total_steps"] - continuous_res["total_steps"]

        return {
            "workload_size": len(workload),
            "max_batch_size": max_batch_size,
            "static_batching": static_res,
            "continuous_batching": continuous_res,
            "comparison": {
                "throughput_speedup": f"{throughput_speedup:.2f}x",
                "latency_reduction_pct": round(latency_reduction_pct, 1),
                "steps_saved": steps_saved,
                "bubble_eliminated_pct": round(static_res["bubble_waste_pct"] - continuous_res["bubble_waste_pct"], 1),
                "pedagogical_verdict": (
                    f"Continuous Batching, erken biten isteklerin boşalttığı slotları anında kuyruktaki yeni isteklerle doldurarak "
                    f"GPU kabarcıklarını (bubbles) %{round(static_res['bubble_waste_pct'] - continuous_res['bubble_waste_pct'], 1)} azalttı. "
                    f"Toplam iterasyon adımı {static_res['total_steps']}'den {continuous_res['total_steps']}'e indi; "
                    f"throughput {throughput_speedup:.2f}x arttı ve ortalama istek gecikmesi %{round(latency_reduction_pct, 1)} düştü."
                ),
            },
        }
