import numpy as np

for name in ['easy', 'medium', 'hard']:
    lines = [l.split() for l in open(f'problems/{name}.kttsp') if l.strip() and not l.startswith(('c', 'p'))]
    data = np.array(lines, dtype=float)
    a, e, inc, raan, argp, nu = data[:,0], data[:,1], data[:,2], data[:,3], data[:,4], data[:,5]
    print(f'=== {name.upper()} ({len(data)} targets) ===')
    print(f'  a min/max: {a.min()/1e3:.1f} .. {a.max()/1e3:.1f} km')
    print(f'  e min/max: {e.min():.5f} .. {e.max():.5f}')
    low = data[a < 6e6]
    high = data[a >= 6e6]
    print(f'  Low count: {len(low)}, High count: {len(high)}')
    print(f'  Low inc: {np.unique(np.round(np.degrees(low[:,2]), 1))}')
    print(f'  Low raan: {np.unique(np.round(np.degrees(low[:,3]), 1))}')
    print(f'  High inc range: {np.degrees(high[:,2]).min():.1f} .. {np.degrees(high[:,2]).max():.1f}')
