"""Compare completed Python simulations with the original numerical benchmarks."""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def check(case, expected):
    folder = ROOT / 'results' / case
    if 'u_L2' in expected:
        a = np.genfromtxt(str(folder/'errors.csv'),delimiter=',',names=True)
        measured = {k:float(a[k]) for k in expected}
    else:
        data = np.genfromtxt(str(folder/'diagnostics.csv'),delimiter=',',names=True)
        measured = dict(steps=len(data)-1)
        if 'initial_energy' in expected:
            measured.update(initial_energy=data['E_modified'][0],
                            final_energy=data['E_modified'][-1],
                            peak_jump=data['jump_u'].max(),
                            max_residual=abs(data['balance_residual']).max())
        else:
            if abs(data['time'][-1]-1)>1.e-10 or not np.all(np.diff(data['time'])>0):
                raise ValueError(f'{case} has an incomplete history')
            measured.update(peak_force=np.hypot(data['reaction_x'],data['reaction_y']).max(),
                            final_fracture_energy=data['E_fracture'][-1])
    for key, target in expected.items():
        if not np.isclose(measured[key],target,rtol=1.e-5,atol=1.e-11):
            raise ValueError(f'{case} {key} measured {measured[key]}, expected {target}')
    print('PASS',case)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    groups = {'quick':('dg_verified/2d',), 'energy':('dg_verified/',),
              'accuracy':('coupled_accuracy/','temporal_exact/'),
              '2d':('fracture_q3/2d','obstacle_fracture/2d'),
              'fracture':('fracture_q3/',), 'inclusions':('obstacle_fracture/',),
              'all':('',)}
    parser.add_argument('study',choices=groups,nargs='?',default='quick')
    args = parser.parse_args()
    for case,reference in json.loads((ROOT/'reference.json').read_text()).items():
        if case.startswith(groups[args.study]):
            check(case,reference)
