"""Relative spectral optimizer; no absolute brightness or optical throughput model."""
import numpy as np


def curve(spectra, name, kind, grid):
    d = spectra[(spectra['name'] == name) & (spectra['spectrum_type'] == kind)]
    d = d[['wavelength_nm', 'value_norm']].dropna().groupby('wavelength_nm').mean().sort_index()
    if len(d) < 2:
        return np.full(len(grid), np.nan)
    return np.interp(grid, d.index.to_numpy(float), d['value_norm'].to_numpy(float), left=np.nan, right=np.nan)


def optimize(spectra, names, current_mp=1040, vary_mp=True, harmonics=('SHG','THG'), channel_count=4, min_mp=680, max_mp=1300, allocate_fluorescence=False, emission_tolerance=0.005):
    if not harmonics or any(h not in ('SHG','THG') for h in harmonics):
        raise ValueError('Select SHG, THG, or both.')
    if not names:
        raise ValueError('Select at least one fluorophore.')
    if not 1 <= channel_count <= 4 or len(harmonics) > channel_count:
        raise ValueError('Enable enough channels for the requested harmonics.')
    centers = np.arange(385, 796)
    grid = np.arange(380, 801)
    # Average intensity over each full 10 nm band (trapezoidal integration).
    em = np.array([curve(spectra,n,'EM',grid) for n in names])
    weights = np.array([.5]+[1.]*9+[.5])/10
    bands = np.array([np.lib.stride_tricks.sliding_window_view(row,11) @ weights for row in em])
    if not np.any(np.isfinite(bands)):
        raise ValueError('No emission spectra cover a full 10 nm detector band.')
    mp = np.arange(min_mp,max_mp+1) if vary_mp else np.array([current_mp])
    exc = np.array([curve(spectra,n,'EX_2P',mp) for n in names])
    valid = np.ones(len(mp),dtype=bool)
    # Unknown emission coverage is not assumed to be zero. Unknown excitation
    # does not exclude a wavelength, and is never rewarded as zero excitation.
    safe_bands = np.nan_to_num(bands, nan=1.0)
    harmonic_centers = {}
    harmonic_emission = []
    harmonic_unknown = []
    for h in harmonics:
        c = np.floor(mp/(2 if h=='SHG' else 3)+.5).astype(int)
        harmonic_centers[h] = c
        valid &= (c>=385)&(c<=795)
        idx = np.clip(c-385,0,410)
        harmonic_emission.append(safe_bands[:,idx])
        harmonic_unknown.append(~np.isfinite(bands[:,idx]))
    worst = np.max(np.array(harmonic_emission),axis=(0,1))
    mean = np.mean(np.array(harmonic_emission),axis=(0,1))
    unknown = np.sum(np.array(harmonic_unknown),axis=(0,1))
    measured = np.isfinite(exc).any(axis=1)
    if measured.any():
        ex_cost = np.mean(np.nan_to_num(exc[measured],nan=1.0),axis=0)
    else:
        ex_cost = np.zeros(len(mp))
    if not valid.any():
        raise ValueError('No MP wavelength places all requested 10 nm harmonic bands inside 380–800 nm.')
    ids = np.flatnonzero(valid)
    # Prefer full emission coverage, then minimize worst individual contamination.
    # Only use excitation to choose among nearly equivalent emission solutions.
    def choose(pool):
        pool = pool[unknown[pool] == unknown[pool].min()]
        pool = pool[worst[pool] <= worst[pool].min()+emission_tolerance+1e-12]
        pool = pool[mean[pool] <= mean[pool].min()+emission_tolerance+1e-12]
        return min(pool,key=lambda i:(ex_cost[i],worst[i],mean[i],abs(int(mp[i])-current_mp)))
    best = choose(ids)
    alternatives = []
    pool = ids.copy()
    for _ in range(5):
        if not len(pool): break
        i = choose(pool)
        alternatives.append({'MP (nm)':int(mp[i]),'SHG (nm)':float(mp[i]/2),'THG (nm)':float(mp[i]/3),'Worst band EM':float(worst[i]) if not unknown[i] else None,'Mean band EM':float(mean[i]) if not unknown[i] else None,'Mean 2P':float(np.mean(exc[measured,i])) if measured.any() and np.isfinite(exc[measured,i]).all() else None,'Unknown emission bands':int(unknown[i])})
        pool = pool[np.abs(mp[pool]-mp[i])>=10]
    wavelength = int(mp[best])
    windows=[]
    for h,c in harmonic_centers.items():
        center=int(c[best]); windows.append((h,center-5,center+5))
    # Greedy fluorescence allocation: high target intensity, low other-dye emission;
    # no overlap with already allocated windows or harmonic guides.
    remaining=list(range(len(names)))
    blocked=np.zeros(len(centers),dtype=bool)
    def block(c):
        nonlocal blocked
        blocked |= np.abs(centers-c)<10
    for divisor in (2,3):
        block(int(wavelength/divisor+.5))
    for _,lo,hi in windows: block((lo+hi)//2)
    while allocate_fluorescence and remaining and len(windows)<channel_count:
        candidates=[]
        for i in remaining:
            other=np.delete(safe_bands,i,axis=0)
            contamination=other.mean(axis=0) if len(other) else np.zeros(len(centers))
            utility=bands[i]-contamination
            utility[blocked|~np.isfinite(utility)]=-np.inf
            j=int(np.argmax(utility))
            if np.isfinite(utility[j]): candidates.append((float(utility[j]),i,j))
        if not candidates: break
        _,i,j=max(candidates,key=lambda x:x[0]); c=int(centers[j]); windows.append((names[i],c-5,c+5)); block(c); remaining.remove(i)
    rows=[]
    for name,i in zip(names,range(len(names))):
        row={'Fluorophore':name,'2P @ MP':float(exc[i,best]) if np.isfinite(exc[i,best]) else None}
        for label,lo,hi in windows:
            v=bands[i,(lo+hi)//2-385]; row[f'{label} {lo}–{hi}']=float(v) if np.isfinite(v) else None
        rows.append(row)
    return {'mp':wavelength,'windows':windows,'score':float(worst[best]),'mean_emission':float(mean[best]),'unknown_emission':int(unknown[best]),'alternatives':alternatives,'allocate_fluorescence':allocate_fluorescence,'rows':rows,'missing_2p':[n for i,n in enumerate(names) if not np.isfinite(exc[i,best])],'unassigned':[names[i] for i in remaining] if allocate_fluorescence else []}
