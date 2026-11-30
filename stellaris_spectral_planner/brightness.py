"""Explicit signal scales. Never interpret normalized FPbase arrays as absolute 2P brightness."""
import numpy as np
import pandas as pd
from optimizer_v030 import curve

MODES=['Normalized (peak = 1)','2P excitation-weighted (relative)','1P molecular brightness (at selected 1P line)','2P molecular brightness (GM)','Calibrated signal (counts/s; user supplied)']

def point(s,n,kind,w):
    return float(curve(s,n,kind,[w])[0])

def finite(v):
    try:
        v=float(v); return v if np.isfinite(v) and v>=0 else np.nan
    except (ValueError,TypeError): return np.nan

def metadata_value(meta,n,k):
    d=meta[meta.name==n]
    return finite(d.iloc[0].get(k)) if len(d) else np.nan

def reference_peak_action(s,n):
    if not {'quantity','units','value_raw'} <= set(s.columns): return np.nan
    d=s[(s.name==n)&(s.spectrum_type=='EX_2P')]
    if d.empty or not (d.quantity=='action_cross_section').all() or not (d.units=='GM').all(): return np.nan
    return finite(d.value_raw.max())

def scale(s,meta,n,mp,mode,line=488,gm=None,counts=None,abundance=1.):
    if mode==MODES[0]: return 1.
    if mode==MODES[4]: return finite(counts)
    if mode==MODES[2]:
        ex=point(s,n,'AB_1P',line)
        if not np.isfinite(ex): ex=point(s,n,'EX_1P',line)
        q=metadata_value(meta,n,'quantum_yield'); ec=metadata_value(meta,n,'ext_coeff')
        return ex*q*ec if 0<=q<=1 else np.nan
    ex=point(s,n,'EX_2P',mp)
    if mode==MODES[3]: return ex*(reference_peak_action(s,n) if gm is None else finite(gm))
    return ex*finite(abundance)

def profile(s,n,mode,factor):
    d=s[(s.name==n)&(s.spectrum_type=='EM')].sort_values('wavelength_nm')
    if d.empty: return np.array([]),np.array([])
    x=d.wavelength_nm.to_numpy(float); y=d.value_norm.to_numpy(float)
    if mode in MODES[2:]:
        # Density on known detector-range emission; units refer to that area only.
        grid=np.arange(380,801); z=curve(s,n,'EM',grid)
        seg=(z[:-1]+z[1:])/2
        total=np.nansum(seg)
        y=y/total if total>0 else np.full_like(y,np.nan)
    return x,y*factor

def channel_metrics(s,names,windows,mp,factors,mode):
    rows=[]
    grid=np.arange(380,801)
    for n in names:
        z=curve(s,n,'EM',grid); seg=(z[:-1]+z[1:])/2; total=np.nansum(seg)
        for ch,lo,hi in windows:
            vals=z[int(lo)-380:int(hi)-380+1]
            area=float(np.trapezoid(vals)) if len(vals)>1 and np.isfinite(vals).all() else np.nan
            fraction=area/total if total>0 else np.nan
            f=factors[n]
            pred=(fraction if mode in MODES[2:] else area/(hi-lo))*f
            rows.append({'Fluorophore':n,'Channel':ch,'Band (nm)':f'{lo}–{hi}','Peak-normalized mean':area/(hi-lo),'Known detector-range capture (%)':100*fraction,'Scaled signal':pred})
    return pd.DataFrame(rows)

def validate_shared_config(cfg):
    from library_v029 import validate_config
    cfg=validate_config(cfg)
    bg=cfg.get('background',[])
    if not isinstance(bg,list) or len(bg)>4 or any(not isinstance(n,str) or len(n)>300 for n in bg): raise ValueError('Invalid background list.')
    if cfg.get('signal_mode')=='2P molecular brightness (GM; user supplied)': cfg['signal_mode']=MODES[3]
    if cfg.get('signal_mode',MODES[0]) not in MODES: raise ValueError('Invalid signal mode.')
    line=cfg.get('signal_line',488)
    if type(line)!=int or not 300<=line<=800: raise ValueError('Invalid 1P line.')
    inp=cfg.get('signal_inputs',{})
    if not isinstance(inp,dict) or len(inp)>200: raise ValueError('Invalid signal inputs.')
    for n,r in inp.items():
        if not isinstance(n,str) or len(n)>300 or not isinstance(r,dict): raise ValueError('Invalid signal input.')
        for k,v in r.items():
            if k not in ('gm','counts','counts_mp','abundance') or (v is not None and (type(v) not in (int,float) or not np.isfinite(v) or v<0)): raise ValueError('Invalid brightness value.')
    return cfg
