"""Relative spectral optimizer; no absolute brightness or optical throughput model."""
import numpy as np


def curve(spectra, name, kind, grid):
    d = spectra[(spectra['name'] == name) & (spectra['spectrum_type'] == kind)]
    d = d[['wavelength_nm', 'value_norm']].dropna().groupby('wavelength_nm').mean().sort_index()
    if len(d) < 2:
        return np.full(len(grid), np.nan)
    return np.interp(grid, d.index.to_numpy(float), d['value_norm'].to_numpy(float), left=np.nan, right=np.nan)


def optimize(spectra, names, current_mp=1040, vary_mp=True, harmonics=('SHG','THG'), channel_count=4, min_mp=680, max_mp=1300, allocate_fluorescence=True, emission_tolerance=0.005, crosstalk_limit=0.10, target_names=None):
    if any(h not in ('SHG','THG') for h in harmonics):
        raise ValueError('Unknown harmonic selection.')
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
    mp = np.arange(min_mp,max_mp+1) if vary_mp and harmonics else np.array([current_mp])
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
    worst = np.max(np.array(harmonic_emission),axis=(0,1)) if harmonics else np.zeros(len(mp))
    mean = np.mean(np.array(harmonic_emission),axis=(0,1)) if harmonics else np.zeros(len(mp))
    unknown = np.sum(np.array(harmonic_unknown),axis=(0,1)) if harmonics else np.zeros(len(mp),dtype=int)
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
    # Integrate every integer-boundary window of at least 10 nm. Unknown
    # samples are not assumed dark. Equal peak brightness is only a proxy.
    target_set = set(names if target_names is None else target_names)
    remaining=[i for i,n in enumerate(names) if n in target_set]
    lo_idx,hi_idx=np.triu_indices(len(grid),k=10)
    widths=hi_idx-lo_idx
    seg=(em[:,:-1]+em[:,1:])/2
    prefix=np.pad(np.cumsum(np.nan_to_num(seg,nan=0.0),axis=1),((0,0),(1,0)))
    missing=np.pad(np.cumsum(~np.isfinite(seg),axis=1),((0,0),(1,0)))
    areas=prefix[:,hi_idx]-prefix[:,lo_idx]
    known=(missing[:,hi_idx]-missing[:,lo_idx])==0
    totals=prefix[:,-1]
    blocked=np.zeros(len(lo_idx),dtype=bool)
    def block(lo,hi):
        nonlocal blocked
        blocked |= (grid[lo_idx]<hi)&(grid[hi_idx]>lo)
    # Avoid prompt harmonics even if not selected for dedicated acquisition.
    for divisor in (2,3):
        c=int(wavelength/divisor+.5)
        block(c-5,c+5)
    quality=[]
    while allocate_fluorescence and remaining and len(windows)<channel_count:
        candidates=[]
        for i in remaining:
            if totals[i]<=0: continue
            other=np.arange(len(names))!=i
            off=areas[other].sum(axis=0)
            ratio=np.divide(off,areas[i],out=np.full(len(off),np.inf),where=areas[i]>0)
            capture=areas[i]/totals[i]
            feasible=(widths<420) & ~blocked & known.all(axis=0) & (capture>=.01) & (areas[i]>0)
            clean=feasible & (ratio<=crosstalk_limit)
            if clean.any():
                # Shortest band retaining 99% of the best feasible target signal.
                near=clean & (capture>=.99*capture[clean].max())
                j=min(np.flatnonzero(near),key=lambda j:(widths[j],ratio[j],-capture[j]))
                candidates.append((True,float(capture[j]),i,j,float(ratio[j])))
            elif feasible.any():
                # Explicit compromise: maximize collection discounted by crosstalk.
                utility=np.where(feasible,capture/(1+ratio)**2,-np.inf)
                j=int(np.argmax(utility))
                candidates.append((False,float(utility[j]),i,j,float(ratio[j])))
        if not candidates: break
        clean,_,i,j,ratio=max(candidates,key=lambda x:(x[0],x[1]))
        lo,hi=int(grid[lo_idx[j]]),int(grid[hi_idx[j]])
        windows.append((names[i],lo,hi)); block(lo,hi); remaining.remove(i)
        quality.append({'Fluorophore':names[i],'Window (nm)':f'{lo}–{hi}', 'Captured known detector-range emission':float(areas[i,j]/totals[i]),'Other / target (equal peak proxy)':ratio,'Within target':bool(clean)})
    windows.sort(key=lambda w:w[1])
    rows=[]
    for i,name in enumerate(names):
        row={'Fluorophore':name,'2P @ MP':float(exc[i,best]) if np.isfinite(exc[i,best]) else None}
        for label,lo,hi in windows:
            a,b=lo-380,hi-380
            row[f'{label} {lo}–{hi}']=float((prefix[i,b]-prefix[i,a])/(hi-lo)) if missing[i,b]==missing[i,a] else None
        rows.append(row)
    return {'quality':quality,'mp':wavelength,'windows':windows,'score':float(worst[best]),'mean_emission':float(mean[best]),'unknown_emission':int(unknown[best]),'alternatives':alternatives,'allocate_fluorescence':allocate_fluorescence,'rows':rows,'missing_2p':[n for i,n in enumerate(names) if not np.isfinite(exc[i,best])],'unassigned':[names[i] for i in remaining] if allocate_fluorescence else []}
