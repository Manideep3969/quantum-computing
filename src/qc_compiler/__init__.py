"""qc-compiler: Hardware-aware quantum circuit optimization framework.

Bridges classical GPU compilation techniques to NISQ quantum devices.
Provides six optimizations inspired by GPU compiler analogies:
  1. Gate fusion (kernel fusion)
  2. Circuit cutting (model parallelism)
  3. Adaptive error mitigation (mixed-precision training)
  4. Decoherence budget optimization (memory-bandwidth optimization)
  5. Circuit batching (batched inference)
  6. Hardware-aware autotuning (kernel autotuning)
"""

__version__ = "0.1.0"

from qc_compiler.autotuning import AutoTuner, AutotuneResult, TranspileConfig
from qc_compiler.batching import MEASUREMENT_BASIS, BatchPlan, CircuitBatcher
from qc_compiler.cost_model import CircuitMetrics, CostModel, DeviceCharacterization, ErrorBreakdown
from qc_compiler.cutting import CircuitCutter, CutLocation, CuttingResult
from qc_compiler.fusion import FusionResult, GateFusion
from qc_compiler.mitigation import AdaptiveErrorMitigation, MitigationPlan, MitigationResult
from qc_compiler.scheduling import CoherenceAwareScheduler, ScheduleResult
from qc_compiler.transpiler import OptimizerConfig, QCompiler, QCompilerResult
from qc_compiler.utils import (
    DEFAULT_READOUT_ERROR,
    DEFAULT_SINGLE_QUBIT_ERROR,
    DEFAULT_SINGLE_QUBIT_GATE_TIME,
    DEFAULT_T2_TIME,
    DEFAULT_TWO_QUBIT_ERROR,
    DEFAULT_TWO_QUBIT_GATE_TIME,
    TWO_QUBIT_GATES,
    clbit_index,
    compute_circuit_depth,
    compute_cnot_count,
    compute_idle_fraction,
    get_avg_gate_time,
    get_backend_properties,
    qubit_index,
)

__all__ = [
    "DEFAULT_READOUT_ERROR",
    "DEFAULT_SINGLE_QUBIT_ERROR",
    "DEFAULT_SINGLE_QUBIT_GATE_TIME",
    "DEFAULT_T2_TIME",
    "DEFAULT_TWO_QUBIT_ERROR",
    "DEFAULT_TWO_QUBIT_GATE_TIME",
    "MEASUREMENT_BASIS",
    "TWO_QUBIT_GATES",
    "AdaptiveErrorMitigation",
    "AutoTuner",
    "AutotuneResult",
    "BatchPlan",
    "CircuitBatcher",
    "CircuitCutter",
    "CircuitMetrics",
    "CoherenceAwareScheduler",
    "CostModel",
    "CutLocation",
    "CuttingResult",
    "DeviceCharacterization",
    "ErrorBreakdown",
    "FusionResult",
    "GateFusion",
    "MitigationPlan",
    "MitigationResult",
    "OptimizerConfig",
    "QCompiler",
    "QCompilerResult",
    "ScheduleResult",
    "TranspileConfig",
    "clbit_index",
    "compute_circuit_depth",
    "compute_cnot_count",
    "compute_idle_fraction",
    "get_avg_gate_time",
    "get_backend_properties",
    "qubit_index",
]