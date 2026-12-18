"""Baseline ambient state shared by the example contrail (model_examples.py), the
mixing-line schematic (schematic_mixing.py) and the sensitivity sweeps
(model_sensitivity.py).

Rounded medians of ERA5 conditions along air traffic at SIRTA and COBALT
(counterfactual meteorology), restricted to transient contrails: SAC met
and RHi < 100 %. Medians at the two sites are T = 217 K at both,
RHi = 50 % / 52 %, p = 217 / 227 hPa.
"""

T_A = 217.0  # K
RHI_A = 0.5  # fraction
PRESSURE = 225e2  # Pa (about 11 km)

BASELINE = dict(T_a=T_A, RHi_a=RHI_A, pressure=PRESSURE)
