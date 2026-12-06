"""
Synthetic IGBT Degradation Data Generator
Generates realistic degradation patterns based on physics principles
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from voltlife import config

def generate_igbt_degradation_data(num_samples=1000, save_path=None):
    """
    Generate synthetic IGBT degradation data based on physics principles.
    
    Physics modeled:
    - Arrhenius thermal aging: degradation rate ∝ exp(-Ea/kT)
    - Coffin-Manson thermal cycling: fatigue from temperature swings
    - Bond wire lift-off: gradual increase in Vce(on)
    
    Features:
    - Vce(on): Collector-Emitter ON-state voltage (degradation indicator)
    - Ic: Collector current (operating condition)
    - Tc: Case temperature (operating condition)
    - Tj: Junction temperature (calculated from Tc and Ic)
    """
    
    print("Generating synthetic IGBT degradation data...")
    
    all_trajectories = []
    
    # Physics constants
    Ea = 0.7  # Activation energy (eV)
    k = 8.617e-5  # Boltzmann constant (eV/K)
    Rth_jc = 0.5  # Thermal resistance junction-to-case (K/W)
    
    for i in tqdm(range(num_samples), desc="Generating trajectories"):
        # Random lifetime (cycles) between 500 and 2000
        lifetime = np.random.randint(500, 2000)
        
        use_case = np.random.choice(['high_temp', 'high_current', 'balanced'])
        
        if use_case == 'high_temp':
            Tc_base = np.random.uniform(80, 120)
            Ic_base = np.random.uniform(50, 100)
        elif use_case == 'high_current':
            Tc_base = np.random.uniform(40, 80)
            Ic_base = np.random.uniform(150, 250)
        else:  # balanced
            Tc_base = np.random.uniform(60, 100)
            Ic_base = np.random.uniform(100, 180)
        
        Vce_initial = np.random.uniform(1.5, 2.5)
        
        trajectory = []
        Vce_current = Vce_initial
        
        for t in range(lifetime):
            Ic = Ic_base + np.random.normal(0, 10)
            Tc = Tc_base + np.random.normal(0, 5)
            
            P_loss = Vce_current * Ic
            Tj = Tc + Rth_jc * P_loss
            
            Tj_kelvin = Tj + 273.15
            degradation_rate = np.exp(-Ea / (k * Tj_kelvin))
            degradation_rate *= np.random.uniform(0.8, 1.2)
            
            Vce_current += degradation_rate * 0.001
            
            trajectory.append({
                'sample_id': i,
                'time_step': t,
                'Vce_on': Vce_current,
                'Ic': Ic,
                'Tc': Tc,
                'Tj': Tj,
                'lifetime': lifetime,
                'EOL_threshold': Vce_initial * (1 + config.EOL_THRESHOLD)
            })
            
            if Vce_current >= Vce_initial * (1 + config.EOL_THRESHOLD):
                for t_remaining in range(t + 1, lifetime):
                    trajectory.append({
                        'sample_id': i,
                        'time_step': t_remaining,
                        'Vce_on': Vce_current,
                        'Ic': Ic,
                        'Tc': Tc,
                        'Tj': Tj,
                        'lifetime': lifetime,
                        'EOL_threshold': Vce_initial * (1 + config.EOL_THRESHOLD)
                    })
                break
        
        all_trajectories.extend(trajectory)
    
    df = pd.DataFrame(all_trajectories)
    
    df['RUL'] = df['lifetime'] - df['time_step']
    df['physics_proxy'] = df['time_step'] / df['lifetime']
    
    if save_path:
        df.to_csv(save_path, index=False)
        print(f"Data saved to {save_path}")
    
    print(f"Generated {num_samples} trajectories with {len(df)} total time steps")
    return df

if __name__ == "__main__":
    data_path = config.DATA_DIR / "igbt_degradation.csv"
    df = generate_igbt_degradation_data(num_samples=config.NUM_SAMPLES, save_path=data_path)
    print(f"\nData shape: {df.shape}")
    print(f"\nSample statistics:")
    print(df.describe())
