"""
inspect_mat.py
Recursively dumps the structure of a NASA .mat file so we can map the fields correctly.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from scipy.io import loadmat
from pathlib import Path

def dump_obj(obj, name="", indent=0):
    prefix = "  " * indent
    if isinstance(obj, np.ndarray):
        if obj.dtype == object:
            print(f"{prefix}{name}: object array of shape {obj.shape}")
            for i, item in enumerate(obj.flat[:3]):
                dump_obj(item, f"{name}[{i}]", indent+1)
        else:
            try:
                print(f"{prefix}{name}: ndarray shape={obj.shape}, dtype={obj.dtype}, min={obj.min():.3g}, max={obj.max():.3g}")
            except Exception:
                print(f"{prefix}{name}: ndarray shape={obj.shape}, dtype={obj.dtype}")
    elif hasattr(obj, '_fieldnames'):
        print(f"{prefix}{name}: struct with fields {obj._fieldnames}")
        for fn in obj._fieldnames:
            dump_obj(getattr(obj, fn), f"{name}.{fn}", indent+1)
    elif isinstance(obj, dict):
        print(f"{prefix}{name}: dict with keys {list(obj.keys())[:5]}")
    else:
        print(f"{prefix}{name}: {type(obj).__name__} = {obj}")

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True, help="Path to a single .mat file")
    args = ap.parse_args()
    
    print(f"Inspecting: {args.file}\n")
    mat = loadmat(args.file, squeeze_me=True, struct_as_record=False)
    for k, v in mat.items():
        if not k.startswith('__'):
            dump_obj(v, k)

if __name__ == "__main__":
    main()
