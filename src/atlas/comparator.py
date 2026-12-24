"""Local AI Research Lab - Architecture Comparator Engine
Bölüm 100 & Faz 14: Side-by-Side Comparison Matrix across Deep Learning Paradigms.
"""

from typing import Dict, Any, List, Optional
from src.atlas.definitions import ATLAS_CATALOG, ArchitectureSpec


class ArchitectureComparator:
    """Provides structured side-by-side comparisons of architectures,
    focusing on Transformer tradeoffs, memory requirements, and inductive biases.
    """

    @classmethod
    def get_all_summaries(cls) -> List[Dict[str, Any]]:
        return [
            {
                "id": arch.id,
                "name": arch.name,
                "acronym": arch.acronym,
                "category": arch.category,
                "invention_year": arch.invention_year,
                "complexity_time": arch.complexity_time,
                "complexity_space": arch.complexity_space,
                "inductive_bias": arch.inductive_bias,
                "pioneers": arch.pioneers,
                "use_cases": arch.dominant_use_cases,
            }
            for arch in ATLAS_CATALOG.values()
        ]

    @classmethod
    def compare_architectures(cls, arch_ids: List[str]) -> Dict[str, Any]:
        """Compares specified architectures side by side."""
        if not arch_ids:
            arch_ids = ["vit", "ssm_mamba", "moe"]

        selected_specs: List[ArchitectureSpec] = [
            ATLAS_CATALOG[aid] for aid in arch_ids if aid in ATLAS_CATALOG
        ]

        if not selected_specs:
            selected_specs = [ATLAS_CATALOG["vit"], ATLAS_CATALOG["ssm_mamba"]]

        comparison_matrix = {
            "architectures": [spec.name for spec in selected_specs],
            "acronyms": [spec.acronym for spec in selected_specs],
            "categories": [spec.category for spec in selected_specs],
            "time_complexities": [spec.complexity_time for spec in selected_specs],
            "space_complexities": [spec.complexity_space for spec in selected_specs],
            "inductive_biases": [spec.inductive_bias for spec in selected_specs],
            "transformer_relations": [spec.comparison_with_transformer for spec in selected_specs],
            "advantages": [spec.key_advantages for spec in selected_specs],
            "limitations": [spec.limitations for spec in selected_specs],
            "use_cases": [spec.dominant_use_cases for spec in selected_specs],
        }

        # Synthetic radar scores across 5 axes (1 to 10 scale)
        # Axes: [Sequence Scalability, Sample Efficiency, Parallel Training, Inference Speed, Representation Power]
        RADAR_PROFILES = {
            "mlp": [4, 6, 10, 10, 6],
            "cnn": [5, 9, 9, 9, 8],
            "rnn_lstm": [7, 7, 3, 10, 6],
            "vit": [8, 5, 8, 7, 9],
            "vae": [6, 7, 8, 8, 8],
            "gan": [5, 7, 7, 10, 9],
            "diffusion": [7, 8, 9, 4, 10],
            "gnn": [6, 8, 7, 8, 8],
            "moe": [9, 6, 8, 8, 10],
            "ssm_mamba": [10, 7, 8, 10, 9],
        }

        radar_data = [
            {
                "id": spec.id,
                "name": spec.acronym,
                "scores": {
                    "sequence_scalability": RADAR_PROFILES.get(spec.id, [6, 6, 6, 6, 6])[0],
                    "sample_efficiency": RADAR_PROFILES.get(spec.id, [6, 6, 6, 6, 6])[1],
                    "parallel_training": RADAR_PROFILES.get(spec.id, [6, 6, 6, 6, 6])[2],
                    "inference_speed": RADAR_PROFILES.get(spec.id, [6, 6, 6, 6, 6])[3],
                    "representation_power": RADAR_PROFILES.get(spec.id, [6, 6, 6, 6, 6])[4],
                }
            }
            for spec in selected_specs
        ]

        return {
            "compared_count": len(selected_specs),
            "matrix": comparison_matrix,
            "radar_data": radar_data,
        }
