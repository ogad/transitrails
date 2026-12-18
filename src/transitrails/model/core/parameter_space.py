from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import xarray as xr
import numpy as np
from tqdm import tqdm
import multiprocessing
from . import microphysics as micro
from . import constants as c
from ..results import observable_lifetime

from .simulation import ContrailSimulation

# --- NEW: initializer and top-level worker to avoid repeated per-task loading ---
def _init_worker():
    try:
        micro.load_data(c.baseline_params.get('kappa_data_path'))
    except Exception as e:
        # keep this lightweight; workers should continue but warn
        print(f"Worker init: could not load kappa data: {e}")

def _run_simulation_worker(param_set):
    model = ContrailSimulation(**param_set)
    result = model.run()
    return param_set, result

class ModelledParameterSpace():
    def __init__(self, **params):
        self.params = params
        self.results = None
        
    
    @staticmethod
    def _run_simulation_for_params(param_set):
        model = ContrailSimulation(**param_set)
        result = model.run()
        return param_set, result

    def simulate_all(self, processes=12):
        if self.results is not None:
            return self.results

        total = int(np.prod([len(v) for v in self.params.values()])) if self.params else 0
        results = []

        if total == 0:
            self.results = results
            return results
        
        # --- REPLACED: Use multiprocessing.Pool with initializer to preload kappa per worker ---
        with multiprocessing.Pool(processes=processes, initializer=_init_worker) as pool:
            for param_set, result in tqdm(
                pool.imap_unordered(_run_simulation_worker, self._generate_param_sets()),
                desc="Simulating parameter space",
                unit="simulations",
                total=total,
            ):
                results.append((param_set, result))

        self.results = results
        return results
    
    
    def _generate_param_sets(self):
        from itertools import product
        
        keys = self.params.keys()
        values = self.params.values()
        
        for combination in product(*values):
            yield dict(zip(keys, combination))
        
    
    def observable_lifetime(self, threshold=0.1) -> xr.DataArray:
        if self.results is None:
            self.simulate_all()
        
        import xarray as xr
        data = []
        param_combinations = []
        
        for param_set, result in self.results:
            # Prefer precomputed t_obs if available and threshold matches
            t_obs_val = None
            if getattr(result, "optical_depth_results", None) is not None:
                t_obs_val = observable_lifetime(result.optical_depth_results, threshold=threshold)[0]
            else:
                # No OD available (compact result with different threshold) -> 0
                t_obs_val = 0.0

            data.append(t_obs_val)
            param_combinations.append(tuple(param_set.values()))
        
        param_names = list(self.params.keys())
        mi = pd.MultiIndex.from_tuples(param_combinations, names=param_names)
        
        da = xr.DataArray(
            data,
            coords={'parameter_combination': mi},
            dims=['parameter_combination']
        )
        
        da.attrs['description'] = f'Observable lifetime with optical depth threshold {threshold}'
        
        # unstack the parameter combinations into separate coordinates
        da = da.unstack('parameter_combination')
        
        return da

    def get_dataframe(self, properties=['t_obs', 'AEIi', 'tau_max', 'ri_subs'], tau_thresh=0.1):
        if self.results is None:
            self.simulate_all()
        
        records = []
        for param_set, result in self.results:
            record = param_set.copy()
            for prop in properties:
                if prop == 't_obs':
                    record[prop] = observable_lifetime(result.optical_depth_results, threshold=tau_thresh)[0]
                elif prop == 't_obs_start':
                                    record[prop] = observable_lifetime(result.optical_depth_results, threshold=tau_thresh)[1][0]
                elif prop == 't_obs_end':
                                    record[prop] = observable_lifetime(result.optical_depth_results, threshold=tau_thresh)[1][1]
                else:
                    record[prop] = getattr(result, prop, np.nan)
            records.append(record)
        
        df = pd.DataFrame(records)
        return df
    
    def get_results(self, **param_values):
        if self.results is None:
            self.simulate_all()
        
        for param_set, result in self.results:
            if all(param_set.get(k) == v for k, v in param_values.items()):
                return result
        
        raise ValueError(f"No results found for parameters: {param_values}")
    
    def save(self, path: str):
        import pickle
        with open(path, 'wb') as f:
            pickle.dump(self, f)
            
            
    @staticmethod
    def load(path: str):
        import pickle
        with open(path, 'rb') as f:
            obj = pickle.load(f)
        return obj