"""
prepare_nasa_data.py (v3 - Fixes NASA typos and dynamic root keys)
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.io import loadmat
from tqdm import tqdm
from voltlife import config

# --- PHYSICS CONSTANTS ---
EA_EV = 0.7        # Activation energy (eV)
K_BOLTZ = 8.617e-5 # Boltzmann (eV/K)
RTH_JC = 0.5       # Junction-to-case thermal resistance (K/W)
IC_DRIFT_A = 0.6   # README: collector-current drift ~600mA

def extract_trajectory(mat_path: Path):
    """Extracts steady-state time series from the nested NASA .mat struct."""
    try:
        mat = loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
        
        meas = None
        for k in mat.keys():
            if k.startswith('__'):
                continue
            obj = mat[k]
            if hasattr(obj, '_fieldnames') and 'steadyState' in obj._fieldnames:
                meas = obj
                break
        
        if meas is None:
            return None

    except Exception as e:
        print(f"  [ERROR] Failed to load {mat_path.name}: {e}")
        return None

    ss = meas.steadyState
    n = len(ss)
    
    epochs = np.zeros(n)
    vce = np.zeros(n)
    ic = np.zeros(n)
    tc = np.zeros(n)
    
    for i, s in enumerate(ss):
        epochs[i] = s.timeEpoch
        vce[i] = getattr(s.timeDomain, 'node2Voltage', getattr(s.timeDomain, 'node2voltage', np.nan))
        ic[i] = s.timeDomain.collectorEmitterCurrent
        tc[i] = getattr(s.timeDomain, 'packageTempurature', 
                 getattr(s.timeDomain, 'packageTemperature', np.nan))

    valid_mask = ~(np.isnan(epochs) | np.isnan(vce) | np.isnan(ic) | np.isnan(tc))
    epochs, vce, ic, tc = epochs[valid_mask], vce[valid_mask], ic[valid_mask], tc[valid_mask]
    
    if len(epochs) < 50:
        return None

    sort_idx = np.argsort(epochs)
    epochs, vce, ic, tc = epochs[sort_idx], vce[sort_idx], ic[sort_idx], tc[sort_idx]
    
    _, unique_idx = np.unique(epochs, return_index=True)
    epochs, vce, ic, tc = epochs[unique_idx], vce[unique_idx], ic[unique_idx], tc[unique_idx]

    ic = ic - IC_DRIFT_A
    ic = np.clip(ic, 0, None)

    Tj = tc + (RTH_JC * vce * ic)

    dt = np.diff(epochs, prepend=epochs[0])
    dt = np.where(dt > 0, dt, 1.0) 
    
    damage_rate = np.exp(-EA_EV / (K_BOLTZ * (Tj + 273.15)))
    cumulative_damage = np.cumsum(damage_rate * dt)
    physics_proxy = cumulative_damage / (cumulative_damage[-1] + 1e-12)

    time_step = np.arange(len(epochs))
    max_time = time_step[-1]
    RUL = 1.0 - (time_step / max_time)

    return pd.DataFrame({
        'time_step': time_step,
        'Vce_on': vce,
        'Ic': ic,
        'Tc': tc,
        'Tj': Tj,
        'RUL': RUL,
        'physics_proxy': physics_proxy
    })

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Path to IGBTAgingData_04022009 folder")
    ap.add_argument("--out", default="data", help="Output directory for CSVs")
    args = ap.parse_args()
    
    root = Path(args.root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    mat_files = list(root.rglob("*.mat"))
    mat_files = [f for f in mat_files if "Aging Data" in str(f) or "Aging" in str(f)]
    
    print(f"Found {len(mat_files)} aging trajectory files.")

    all_dfs = []
    sample_id = 0

    for mat_path in tqdm(mat_files, desc="Processing Devices"):
        df = extract_trajectory(mat_path)
        if df is not None:
            df['sample_id'] = sample_id
            all_dfs.append(df)
            print(f"  [OK] {mat_path.name} -> {len(df)} time steps")
            sample_id += 1
        else:
            print(f"  [SKIP] {mat_path.name} (incompatible structure or too short)")

    if not all_dfs:
        print("ERROR: No valid trajectories extracted.")
        return

    final_df = pd.concat(all_dfs, ignore_index=True)
    final_df = final_df[['sample_id', 'time_step', 'Vce_on', 'Ic', 'Tc', 'Tj', 'RUL', 'physics_proxy']]
    
    out_path = out_dir / "igbt_degradation.csv"
    final_df.to_csv(out_path, index=False)
    
    print(f"\nSUCCESS! Wrote {out_path}")
    print(f"Total samples (devices): {final_df['sample_id'].nunique()}")
    print(f"Total time steps: {len(final_df)}")
    print("\nYou can now run: python scripts/main.py")

if __name__ == "__main__":
    main()
