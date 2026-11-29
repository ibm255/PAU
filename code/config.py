"""Explicit configuration for the corrected, checkpoint-incompatible model."""
from dataclasses import dataclass


@dataclass
class PAUConfig:
    d_model: int = 768
    d_perc: int = 256
    d_perc2: int = 128
    d_res: int = 64
    d_pot1: int = 256
    d_pot2: int = 64
    n_percept: int = 8
    d_cond: int = 128
    d_film_rank: int = 16
    n_film_layers: int = 2
    n_strategies: int = 8
    a0: float = 1.0
    b: float = 1.0
    T0: float = 1.0
    dT_lo: float = 0.5
    dT_hi: float = 0.5
    dh: float = 1.0
    chi_ref: float = 10.0
    curvature_floor: float = 1e-7
    branch_tolerance: float = 1e-9
    dropout: float = 0.2
    schema_version: str = "pau1128-v2-prefix-cusp"

    def __post_init__(self):
        if min(self.a0, self.b, self.dT_lo, self.dT_hi, self.dh,
               self.chi_ref, self.curvature_floor) <= 0:
            raise ValueError("Potential scales and bounds must be positive")
        if self.d_perc2 != 2 * self.d_res:
            raise ValueError("Perception output must split into two equal branches")

    @property
    def T_range(self):
        return self.T0 - self.dT_lo, self.T0 + self.dT_hi
