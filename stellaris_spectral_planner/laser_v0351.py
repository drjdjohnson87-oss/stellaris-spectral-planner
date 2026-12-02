"""Independent beam controls; dual estimates are equal-weight, independent 2P proxies."""
import numpy as np
import pandas as pd
from laser_v035 import TUNABLE,FIXED,FIXED_NM,comparison,harmonic_comparison,alternate_marker
from laser_v035 import validate_lasers as validate_single, optimize_output as optimize_single
from brightness_v033 import MODES,scale_status
from harmonic_v034 import harmonic_band
from optimizer_v0351 import optimize
from library_v029 import configuration_issues

DUAL='Both outputs'
FIXED_SHG='SHG 1045'

def source_for(tunable_on,fixed_on):
    if not (tunable_on or fixed_on): raise ValueError('Enable at least one MP output.')
    return DUAL if tunable_on and fixed_on else TUNABLE if tunable_on else FIXED

def active_mp(source,tunable):
    if source not in (TUNABLE,FIXED,DUAL): raise ValueError('Unknown laser output.')
    return FIXED_NM if source==FIXED else int(tunable)

def permitted_harmonics(source):
    return ['SHG'] if source==FIXED else ['SHG','THG',FIXED_SHG] if source==DUAL else ['SHG','THG']

def validate_lasers(config):
    from brightness_v033 import validate_shared_config
    cfg=dict(config)
    hs=cfg['harmonics']
    if not isinstance(hs,list): raise ValueError('Invalid harmonics.')
    # The existing shared validator accepts only single-output harmonic labels.
    checked=validate_shared_config({**cfg,'harmonics':[h for h in hs if h!=FIXED_SHG]})
    checked['harmonics']=hs
    source=checked.get('laser_source',TUNABLE)
    if source!=DUAL:
        return validate_single(checked)
    tunable=checked.get('tunable_mp',checked['mp'])
    if type(tunable) is not int or not 680<=tunable<=1300 or checked['mp']!=tunable: raise ValueError('Invalid tunable wavelength.')
    if len(set(hs))!=len(hs) or any(h not in permitted_harmonics(DUAL) for h in hs): raise ValueError('Invalid dual harmonic selection.')
    if type(checked.get('compare_lasers',False)) is not bool: raise ValueError('Invalid comparison setting.')
    for key,beam in [('tunable_harmonics',TUNABLE),('fixed_harmonics',FIXED),('dual_harmonics',DUAL)]:
        if key in checked and (not isinstance(checked[key],list) or any(h not in permitted_harmonics(beam) for h in checked[key])): raise ValueError('Invalid harmonic selection.')
    return checked

def wave_for(h,mp):
    return 522.5 if h==FIXED_SHG else mp/(2 if h=='SHG' else 3)

def merge_bands(windows):
    merged=[]
    for label,lo,hi in sorted(windows,key=lambda w:w[1]):
        if merged and lo<merged[-1][2]:
            prev,a,b=merged[-1]; merged[-1]=(prev+' + '+label,a,max(b,hi))
        else: merged.append((label,lo,hi))
    return merged

def optimize_output(spectra,names,source,tunable,harmonics,vary_mp=True,**kwargs):
    if source!=DUAL: return optimize_single(spectra,names,source,tunable,harmonics,vary_mp=vary_mp,**kwargs)
    if any(h not in permitted_harmonics(DUAL) for h in harmonics): raise ValueError('Invalid dual harmonic selection.')
    if names:
        r=optimize(spectra,names,current_mp=tunable,vary_mp=vary_mp,harmonics=tuple(harmonics),**kwargs)
    else:
        if not harmonics: raise ValueError('Choose a harmonic or fluorophore.')
        candidates=[]
        for mp in range(680,1301) if vary_mp else [tunable]:
            bands=[(h,harmonic_band(wave_for(h,mp))) for h in harmonics]
            if any(b is None for _,b in bands): continue
            windows=merge_bands([(h,*b) for h,b in bands])
            if len(windows)<=kwargs.get('channel_count',4): candidates.append((len(harmonics)-len(windows),abs(mp-tunable),mp,windows))
        if not candidates: raise ValueError('No feasible harmonic bands for the enabled outputs and channels.')
        _,_,mp,windows=min(candidates)
        r={'mp':mp,'windows':windows,'allocate_fluorescence':kwargs.get('allocate_fluorescence',True),'missing_2p':[],'unassigned':[],'rows':[],'notices':[]}
        if any(' + ' in h for h,_,_ in windows): r['notices'].append('Overlapping harmonic bands share a detector; individual beam contributions cannot be distinguished spectrally.')
    r['laser_source']=DUAL
    return r

def dual_scale_status(s,m,n,mp,mode):
    a,sa=scale_status(s,m,n,mp,mode); b,sb=scale_status(s,m,n,FIXED_NM,mode)
    if mode==MODES[0]: return a,sa
    if np.isfinite(a) and np.isfinite(b): return a+b,'Equal-weight sum of independent molecular action contributions; not photon counts.'
    return np.nan,f'Tunable: {sa}; fixed: {sb}'

def dual_issues(mp,harmonics,windows,names,allocate):
    issues=configuration_issues(mp,[h for h in harmonics if h!=FIXED_SHG],windows,names,False)
    if FIXED_SHG in harmonics and not any(lo<=522.5<=hi for _,lo,hi in windows): issues.append('Fixed SHG (522.5 nm) is not inside an active detection window.')
    if allocate and len(names)+len(harmonics)>4: issues.append('More requested signals than four planning channels; consider sequential acquisition.')
    for ch,lo,hi in windows:
        hits=[h for h in ('SHG','THG',FIXED_SHG) if lo<=wave_for(h,mp)<=hi]
        if len(hits)>1: issues.append(f'{ch} contains multiple harmonic lines ({", ".join(hits)}); they are not spectrally separated.')
        if FIXED_SHG in hits and FIXED_SHG not in harmonics: issues.append(f'{ch} contains unrequested fixed SHG (522.5 nm); possible prompt contamination.')
    return issues
