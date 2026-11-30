"""Explicit signal scales. Never interpret normalized FPbase arrays as absolute 2P brightness."""
import numpy as np
import pandas as pd
from optimizer_v030 import curve
from curated_v032 import key as reference_key, QY, QY_SOURCE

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

def absolute_rows(s,n):
    if not {'quantity','units','value_raw'} <= set(s.columns): return s.iloc[0:0]
    d=s[(s.name==n)&(s.spectrum_type=='EX_2P_ABS')]
    if d.empty: d=s[(s.name==n)&(s.spectrum_type=='EX_2P')]
    return d[d.units=='GM'].copy()


def action_curve(s,meta,n,grid):
    """Direct interpolation of the absolute reference, not a rescaled FPbase curve."""
    d=absolute_rows(s,n)
    out=np.full(len(grid),np.nan)
    if d.empty: return out,'No verified GM data'
    quantities=set(d.quantity)
    if quantities=={'action_cross_section'}:
        q=1.; origin='Published action cross-section (digitized where indicated)'
    elif quantities=={'absorption_cross_section'}:
        q=QY.get(reference_key(n),metadata_value(meta,n,'quantum_yield'))
        origin='Absorption × quantum yield (estimate; '+(QY_SOURCE if reference_key(n) in QY else 'metadata')+')'
        if not 0<=q<=1: return out,'Absorption available, quantum yield missing'
    else: return out,'Cross-section type unverified; not used as action brightness'
    d=d[['wavelength_nm','value_raw']].apply(pd.to_numeric,errors='coerce').dropna().groupby('wavelength_nm').mean().sort_index()
    if len(d)<2 or (d.value_raw<0).any(): return out,'Invalid absolute reference'
    return np.interp(grid,d.index.to_numpy(float),d.value_raw.to_numpy(float)*q,left=np.nan,right=np.nan),origin


def reference_peak_action(s,n):
    d=absolute_rows(s,n)
    if d.empty or set(d.quantity)!={'action_cross_section'}: return np.nan
    return finite(d.value_raw.max())


def action_coverage(s,meta,n):
    d=absolute_rows(s,n)
    if d.empty: return None
    x=np.sort(d.wavelength_nm.unique().astype(float)); y,_=action_curve(s,meta,n,x)
    return (float(x.min()),float(x.max())) if len(x)>=2 and np.isfinite(y).all() else None

def coverage(s,n,kind):
    d=s[(s.name==n)&(s.spectrum_type==kind)]
    x=pd.to_numeric(d.wavelength_nm,errors='coerce')
    y=pd.to_numeric(d.value_norm,errors='coerce')
    x=x[np.isfinite(x)&np.isfinite(y)]
    return (float(x.min()),float(x.max())) if x.nunique()>=2 else None

def reference_action_estimate(s,meta,n):
    d=absolute_rows(s,n)
    x=d.wavelength_nm.to_numpy(float) if not d.empty else []
    y,origin=action_curve(s,meta,n,x)
    return (float(np.nanmax(y)) if np.isfinite(y).any() else np.nan),origin

def scale(s,meta,n,mp,mode,line=488,gm=None,counts=None,abundance=1.):
    if mode==MODES[0]: return 1.
    if mode==MODES[4]: return finite(counts)
    if mode==MODES[2]:
        ex=point(s,n,'AB_1P',line)
        if not np.isfinite(ex): ex=point(s,n,'EX_1P',line)
        q=metadata_value(meta,n,'quantum_yield'); ec=metadata_value(meta,n,'ext_coeff')
        return ex*q*ec if 0<=q<=1 else np.nan
    ex=point(s,n,'EX_2P',mp)
    if mode==MODES[3]: return float(action_curve(s,meta,n,[mp])[0][0]) if gm is None else ex*finite(gm)
    return ex*finite(abundance)

def scale_status(s,meta,n,mp,mode,line=488,gm=None,counts=None,abundance=1.):
    value=scale(s,meta,n,mp,mode,line,gm,counts,abundance)
    em=coverage(s,n,'EM')
    if em is None: return value,'No usable emission spectrum'
    if mode==MODES[0]: return value,'Normalized emission'
    if np.isfinite(value):
        if mode==MODES[3]:
            return value,'User-supplied peak action cross-section' if gm is not None else reference_action_estimate(s,meta,n)[1]
        return value,'Scale available'
    if mode==MODES[4]: return value,f'No calibrated counts/s at {mp:g} nm'
    if mode==MODES[2]:
        if not any(np.isfinite(point(s,n,k,line)) for k in ('AB_1P','EX_1P')):
            return value,f'No measured 1P excitation at {line:g} nm'
        return value,'Missing or invalid quantum yield / extinction coefficient'
    ex=action_coverage(s,meta,n) if mode==MODES[3] and gm is None else coverage(s,n,'EX_2P')
    if mode==MODES[3] and gm is None and ex is None: return value,reference_action_estimate(s,meta,n)[1]
    if ex is None: return value,'No measured 2P excitation spectrum'
    if not ex[0]<=mp<=ex[1]:
        return value,f'{mp:g} nm outside measured 2P range ({ex[0]:g}–{ex[1]:g} nm)'
    if mode==MODES[3]: return value,'No usable action cross-section (GM); enter a measured peak action value in Advanced mode'
    return value,'Relative multiplier or excitation is unavailable'


def apply_emission_scale(fig,s,names,mode,factors):
    """Keep unknown-scale profiles visible, without mixing normalized and scaled units."""
    if mode==MODES[0]: return []
    units={MODES[1]:'Relative 2P-weighted emission',MODES[2]:'1P brightness proxy / nm',MODES[3]:'2P action brightness proxy (GM/nm)',MODES[4]:'Estimated counts/s/nm'}
    unknown=[]; scaled=[]
    for trace in fig.data:
        n=next((x for x in names if trace.name==f'{x} · EM'),None)
        if n is None: continue
        x,y=profile(s,n,mode,factors[n])
        if np.isfinite(factors[n]) and np.isfinite(y).any():
            trace.x=x; trace.y=y; scaled.append(trace)
            trace.hovertemplate='%{x:.0f} nm<br>Scaled %{y:.4g}<extra>%{fullData.name}</extra>'
        else:
            unknown.append(n)
            trace.x,trace.y=profile(s,n,MODES[0],1.)
            trace.name=f'{n} · EM (normalized only)'
            trace.line.dash='dot'
            trace.hovertemplate='%{x:.0f} nm<br>Normalized %{y:.3f} (scale unknown)<extra>%{fullData.name}</extra>'
            trace.yaxis='y2'
    if scaled:
        fig.update_layout(yaxis=dict(title=units[mode],range=None,autorange=True,rangemode='tozero'))
        if unknown:
            fig.update_layout(yaxis2=dict(title='Normalized only',overlaying='y',side='right',range=[0,1.05],showgrid=False),margin=dict(r=65))
    elif unknown:
        for trace in fig.data:
            if trace.yaxis=='y2': trace.yaxis='y'
        fig.update_layout(yaxis=dict(title='Normalized emission (scale unknown)',range=[0,1.05],autorange=False))
    else:
        fig.update_layout(yaxis=dict(title=units[mode],range=None,autorange=True,rangemode='tozero'))
    return unknown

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
    if cfg.get('optimization_basis','Brightness-aware (GM where covered)') not in ('Brightness-aware (GM where covered)','Emission-first (normalized)'): raise ValueError('Invalid optimization priority.')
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
