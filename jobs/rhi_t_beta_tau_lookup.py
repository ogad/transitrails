# %%
import numpy as np
from pathlib import Path
from transitrails.model.core.parameter_space import ModelledParameterSpace
from transitrails.model.core.thermodynamics import p_i_0_murphy_koop


T_model = np.arange(204, 224 + 1, 1)  # 1 K resolution, includes 204..224
RHi_model = np.linspace(0.0, 1.3, int(round(1.3 / 0.05)) + 1)  # 0.05 resolution, includes 0.0..1.3
mps = ModelledParameterSpace(
    T_a=T_model,
    RHi_a=RHi_model,
    beta=[0.8, 0.9, 1.0, 1.1, 1.2],
    tau_m=[0.005, 0.01, 0.015, 0.02],
)
mps.simulate_all(processes=8)
mps.save(Path(__file__).parent/'output/t_rhi_beta_tau_lookup.pkl')
