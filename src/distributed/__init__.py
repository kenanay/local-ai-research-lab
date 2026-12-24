"""Local AI Research Lab - Distributed & Scaling Engine
Faz 13: Model Parameter Scaling (10M -> 300M -> 1B),
Distributed Parallelism Strategies (DDP, ZeRO-1/2/3 FSDP, TP, PP),
and Collective Communication Interconnect Simulator.
"""

from src.distributed.scaling_engine import (
    ModelScaleConfig,
    ModelScalingEngine,
    SCALE_PRESETS,
)
from src.distributed.parallel_strategies import (
    GPUClusterConfig,
    ParallelStrategySimulator,
)
from src.distributed.comm_simulator import (
    InterconnectProfile,
    INTERCONNECT_CATALOG,
    CollectiveCommunicationSimulator,
)
from src.distributed.advanced_parallel import (
    RankMapping,
    ContextParallelismSimulator,
    ExpertParallelismSimulator,
    MultiNodeOrchestrator,
    DistributedDecisionAdvisor,
)

__all__ = [
    "ModelScaleConfig",
    "ModelScalingEngine",
    "SCALE_PRESETS",
    "GPUClusterConfig",
    "ParallelStrategySimulator",
    "InterconnectProfile",
    "INTERCONNECT_CATALOG",
    "CollectiveCommunicationSimulator",
    "RankMapping",
    "ContextParallelismSimulator",
    "ExpertParallelismSimulator",
    "MultiNodeOrchestrator",
    "DistributedDecisionAdvisor",
]
