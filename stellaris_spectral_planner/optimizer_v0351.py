"""Spectral optimizer with optional quantitative action-cross-section weighting."""
import numpy as np
from edge_rank import edge_emission, target_utility


def curve(spectra, name, kind, grid):
    d = spectra[(spectra['name'] == name) & (spectra['spectrum_type'] == kind)]
    d = d[['wavelength_nm', 'value_norm']].dropna().groupby('wavelength_nm').mean().sort_index()
    if len(d) < 2:
        return np.full(len(grid), np.nan)
    return np.interp(grid, d.index.to_numpy(float), d['value_norm'].to_numpy(float), left=np.nan, right=np.nan)


def optimize(spectra, names, current_mp=1040, vary_mp=True, harmonics=('SHG','THG'), channel_count=4, min_mp=680, max_mp=1300, allocate_fluorescence=True, emission_tolerance=0.005, crosstalk_limit=0.10, target_names=None, metadata=None, brightness_aware=False):
    if any(h not in ('SHG','THG','SHG 1045') for h in harmonics):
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
    from brightness_v033 import action_curve
    import pandas as pd
    metadata = metadata if metadata is not None else pd.DataFrame({'name':names})
    action = np.array([action_curve(spectra,metadata,n,mp)[0] for n in names])
    fixed_action = np.array([action_curve(spectra,metadata,n,[1045])[0][0] for n in names])
    fixed_exc = np.array([curve(spectra,n,'EX_2P',[1045])[0] for n in names])
    action = action + fixed_action[:,None]  # equal-weight independent-beam proxy; NaN propagates
    exc = np.maximum(exc,fixed_exc[:,None])
    target_set = set(names if target_names is None else target_names)
    # Use the full available emission area for molecular brightness density.
    totals = np.array([np.trapezoid(d.value_norm,d.wavelength_nm) if len(d)>1 else np.nan
                       for n in names for d in [spectra[(spectra.name==n)&(spectra.spectrum_type=='EM')].sort_values('wavelength_nm')]])
    density = np.divide(action,totals[:,None],out=np.full_like(action,np.nan),where=totals[:,None]>0)
    valid = np.ones(len(mp),dtype=bool)
    # Unknown emission coverage is not assumed to be zero. Unknown excitation
    # does not exclude a wavelength, and is never rewarded as zero excitation.
    edge_em = edge_emission(spectra,names,grid,em)
    edge_bands = np.array([np.lib.stride_tricks.sliding_window_view(row,11) @ weights for row in edge_em])
    safe_bands = np.nan_to_num(edge_bands, nan=1.0)
    harmonic_estimated = []
    harmonic_measured = []
    harmonic_centers = {}
    harmonic_emission = []
    harmonic_unknown = []
    for h in harmonics:
        wave = np.full(len(mp),522.5) if h=='SHG 1045' else mp/(2 if h=='SHG' else 3)
        c = np.clip(np.floor(wave+.5).astype(int),385,795)
        harmonic_centers[h] = c
        valid &= (wave>=380)&(wave<=800)
        idx = np.clip(c-385,0,410)
        harmonic_emission.append(safe_bands[:,idx])
        harmonic_unknown.append(~np.isfinite(edge_bands[:,idx]))
        harmonic_estimated.append(~np.isfinite(bands[:,idx]) & np.isfinite(edge_bands[:,idx]))
        harmonic_measured.append(bands[:,idx])
    worst = np.max(np.array(harmonic_emission),axis=(0,1)) if harmonics else np.zeros(len(mp))
    mean = np.mean(np.array(harmonic_emission),axis=(0,1)) if harmonics else np.zeros(len(mp))
    unknown = np.sum(np.array(harmonic_unknown),axis=(0,1)) if harmonics else np.zeros(len(mp),dtype=int)
    estimated = np.sum(np.array(harmonic_estimated),axis=(0,1)) if harmonics else np.zeros(len(mp),dtype=int)
    measured = np.isfinite(exc).any(axis=1)
    if measured.any():
        ex_cost = np.mean(np.nan_to_num(exc[measured],nan=1.0),axis=0)
    else:
        ex_cost = np.zeros(len(mp))
    if not valid.any():
        raise ValueError('No MP wavelength places all requested 10 nm harmonic bands inside 380–800 nm.')
    ids = np.flatnonzero(valid)
    base_ids=ids.copy()
    gm_ready=np.isfinite(density).all(axis=0)
    gm_eligible=ids[gm_ready[ids] & (unknown[ids]==0)]
    quantitative=bool(brightness_aware and len(gm_eligible))
    notices=[]
    if brightness_aware and not quantitative:
        notices.append('No candidate has complete action cross-section and harmonic-band emission coverage for every label; used emission-first ranking instead. Unknown is not zero.')
    if quantitative:
        ids=gm_eligible
        if len(ids)<len(base_ids): notices.append(f'Quantitative MP comparison covers {len(ids)} of {len(base_ids)} feasible wavelengths; excluded wavelengths have incomplete reference data.')
        weighted=np.array(harmonic_emission)*density[None,:,:]*10 if harmonics else np.zeros((1,len(names),len(mp)))
        # Worst total fluorescence across harmonic channels; no harmonic intensity model.
        gm_cost=np.max(np.sum(weighted,axis=1),axis=0)
        gm_mean=np.mean(np.sum(weighted,axis=1),axis=0)
    notices.append('Dual-beam estimates use equal excitation weights for independent 2P contributions; actual power, pulse duration, overlap and mixed-frequency signals are not modeled.')
    target_idx=[i for i,n in enumerate(names) if allocate_fluorescence and n in target_set]
    background_idx=[i for i,n in enumerate(names) if i not in target_idx and measured[i]]
    bg_cost=np.mean(np.nan_to_num(exc[background_idx],nan=1.),axis=0) if background_idx else np.zeros(len(mp))
    utility=target_utility(exc,action,quantitative,target_idx,np.asarray(harmonic_measured),em,weights)
    if harmonics and target_idx and any(not measured[i] for i in target_idx):
        notices.append('Some targets lack measured 2P excitation; their excitation cannot be optimized.')
    def choose(pool):
        # Do not reward wavelengths with genuinely unknown overlap. Low,
        # declining measured edges count as flagged estimates, not missing.
        pool=pool[unknown[pool]==unknown[pool].min()]
        if utility is not None and harmonics:
            top=utility[pool].max()
            if top>0:
                pool=pool[utility[pool]>=.90*top-1e-12]
        if quantitative:
            cost=gm_cost.copy()
            if utility is not None and harmonics:
                cost=np.divide(cost,utility,out=np.full_like(cost,np.inf),where=utility>0)
                if not np.isfinite(cost[pool]).any(): cost=gm_cost.copy()
            bestcost=cost[pool].min()
            pool=pool[cost[pool]<=bestcost*1.05+1e-12]
        else:
            pool=pool[worst[pool]<=worst[pool].min()+emission_tolerance+1e-12]
            pool=pool[mean[pool]<=mean[pool].min()+emission_tolerance+1e-12]
        if utility is not None and harmonics:
            return min(pool,key=lambda i:(-utility[i],bg_cost[i],worst[i],abs(int(mp[i])-current_mp)))
        return min(pool,key=lambda i:(gm_cost[i] if quantitative else ex_cost[i],worst[i],mean[i],abs(int(mp[i])-current_mp)))
    # Prefer distinct harmonic windows when achievable. Otherwise merge overlapping bands.
    if len(harmonic_centers)>1:
        hc=list(harmonic_centers.values()); distinct=np.ones(len(mp),dtype=bool)
        for i,a in enumerate(hc):
            for b in hc[i+1:]: distinct &= np.abs(a-b)>=10
        if distinct[ids].any(): ids=ids[distinct[ids]]
    best = choose(ids)
    if estimated[best]:
        notices.append(f'{estimated[best]} harmonic-band emission estimate(s) use the nearest low, declining measured edge (at most 10% of peak), held constant outside coverage for ranking only. This is not a measured tail or guaranteed upper bound.')
    alternatives = []
    pool = ids.copy()
    for _ in range(5):
        if not len(pool): break
        i = choose(pool)
        alternatives.append({'MP (nm)':int(mp[i]),'SHG (nm)':float(mp[i]/2),'THG (nm)':float(mp[i]/3),'Worst band EM':float(worst[i]) if not unknown[i] else None,'Mean band EM':float(mean[i]) if not unknown[i] else None,'Mean 2P':float(np.mean(exc[measured,i])) if measured.any() and np.isfinite(exc[measured,i]).all() else None,'Unknown emission bands':int(unknown[i]),'Edge-estimated bands':int(estimated[i])})
        if quantitative: alternatives[-1]['Worst harmonic band (GM proxy)']=float(gm_cost[i])
        pool = pool[np.abs(mp[pool]-mp[i])>=10]
    wavelength = int(mp[best])
    windows=[]
    for h,c in harmonic_centers.items():
        center=int(c[best]); windows.append((h,center-5,center+5))
    from laser_v0351 import merge_bands
    windows=merge_bands(windows)
    if any(' + ' in h for h,_,_ in windows): notices.append('Overlapping harmonics share a detector and cannot be distinguished spectrally.')
    # Integrate every integer-boundary window of at least 10 nm. Unknown
    # samples are not assumed dark. Equal peak brightness is only a proxy.
    target_set = set(names if target_names is None else target_names)
    remaining=[i for i,n in enumerate(names) if n in target_set]
    weighted_channels=bool(brightness_aware and np.isfinite(density[:,best]).all())
    if brightness_aware and not weighted_channels and allocate_fluorescence: notices.append('Fluorescence channel fitting uses equal peak intensities because action brightness is incomplete at the selected MP.')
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
    # Reserve requested harmonic bands, not hypothetical unused channels.
    # Still warn about unrequested harmonic wavelengths in fluorescence bands.
    for _,lo,hi in windows: block(lo,hi)
    peaks = {i:int(np.nanargmax(em[i])) for i in remaining if np.isfinite(em[i]).any() and np.nanmax(em[i])>0}
    quality=[]
    signals=areas*density[:,best,None] if weighted_channels else areas
    while allocate_fluorescence and remaining and len(windows)<channel_count:
        candidates=[]
        for i in remaining:
            if totals[i]<=0 or i not in peaks: continue
            other=np.arange(len(names))!=i
            off=signals[other].sum(axis=0)
            ratio=np.divide(off,signals[i],out=np.full(len(off),np.inf),where=signals[i]>0)
            capture=areas[i]/totals[i]
            feasible=~blocked & known[i] & (capture>=.01) & (areas[i]>0)
            if not feasible.any(): continue
            # Retain the main measured peak when physically feasible. Avoid
            # swallowing another target's distinct peak during greedy fitting.
            peak=peaks[i]
            contains=(lo_idx<=peak)&(hi_idx>=peak)
            if (feasible & contains).any(): feasible &= contains
            reserve=np.ones(len(lo_idx),dtype=bool)
            for k in remaining:
                if k!=i and k in peaks and peaks[k]!=peak:
                    reserve &= ~((lo_idx<peaks[k])&(hi_idx>peaks[k]))
            if (feasible & reserve).any(): feasible &= reserve
            # Unknown other-label coverage does not forbid collecting a known
            # target peak. It does forbid claiming a clean separation.
            known_other=known[other].all(axis=0)
            clean=feasible & known_other & (ratio<=crosstalk_limit)
            if clean.any():
                near=clean & (capture>=.99*capture[clean].max())
                j=min(np.flatnonzero(near),key=lambda j:(widths[j],ratio[j],-capture[j]))
                candidates.append((2,float(capture[j]),i,j,float(ratio[j])))
            elif (feasible & known_other & np.isfinite(ratio)).any():
                usable=feasible & known_other & np.isfinite(ratio)
                utility=np.where(usable,capture/(1+ratio)**2,-np.inf)
                j=int(np.argmax(utility))
                candidates.append((1,float(utility[j]),i,j,float(ratio[j])))
            else:
                # No quantified clean band. Collect target signal; mark
                # unmeasured contamination explicitly, not as zero.
                near=feasible & (capture>=.99*capture[feasible].max())
                j=min(np.flatnonzero(near),key=lambda j:(widths[j],-capture[j]))
                candidates.append((0,float(capture[j]),i,j,None))
        if not candidates: break
        rank,_,i,j,ratio=max(candidates,key=lambda x:(x[0],x[1]))
        lo,hi=int(grid[lo_idx[j]]),int(grid[hi_idx[j]])
        windows.append((names[i],lo,hi)); block(lo,hi); remaining.remove(i)
        peak_nm=int(grid[peaks[i]])
        if not lo<=peak_nm<=hi: notices.append(f'{names[i]}: measured emission peak {peak_nm} nm is unavailable in remaining bands.')
        if rank==0: notices.append(f'{names[i]}: target band fitted, but crosstalk is unknown or target action brightness is zero; verify experimentally.')
        quality.append({'Fluorophore':names[i],'Peak (nm)':peak_nm,'Window (nm)':f'{lo}–{hi}', 'Captured known detector-range emission':float(areas[i,j]/totals[i]),'Other / target (GM proxy)' if weighted_channels else 'Other / target (equal peak proxy)':ratio,'Within target':rank==2})
    for h,divisor in [('SHG',2),('THG',3),('SHG 1045',None)]:
        if h not in harmonics:
            wave=522.5 if divisor is None else wavelength/divisor
            for label,lo,hi in windows:
                if label not in harmonics and ' + ' not in label and lo<=wave<=hi:
                    notices.append(f'{label} band contains unrequested {h} at {wave:.1f} nm; possible prompt harmonic contamination.')
    windows.sort(key=lambda w:w[1])
    rows=[]
    for i,name in enumerate(names):
        row={'Fluorophore':name,'Max relative 2P across outputs':float(exc[i,best]) if np.isfinite(exc[i,best]) else None}
        for label,lo,hi in windows:
            a,b=lo-380,hi-380
            row[f'{label} {lo}–{hi}']=float((prefix[i,b]-prefix[i,a])/(hi-lo)) if missing[i,b]==missing[i,a] else None
        rows.append(row)
    return {'quantitative':quantitative,'weighted_channels':weighted_channels,'notices':notices,'gm_score':float(gm_cost[best]) if quantitative else None,'quality':quality,'mp':wavelength,'windows':windows,'score':float(worst[best]),'mean_emission':float(mean[best]),'unknown_emission':int(unknown[best]),'estimated_emission':int(estimated[best]),'alternatives':alternatives,'allocate_fluorescence':allocate_fluorescence,'rows':rows,'missing_2p':[n for i,n in enumerate(names) if not np.isfinite(exc[i,best])],'unassigned':[names[i] for i in remaining] if allocate_fluorescence else []}
