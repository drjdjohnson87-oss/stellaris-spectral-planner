"""Estimated periodic photon arrival model; not a LAS X calibration."""
import numpy as np
from optimizer import curve


def distributions(fwhm_ps, repetition_mhz, lifetimes):
    period = 1000 / repetition_mhz
    n = int(np.ceil(period / .005))
    dt = period / n
    phase = np.arange(n) * dt
    signed = (phase + period/2) % period - period/2
    sigma = fwhm_ps / 1000 / 2.35482
    prompt = np.exp(-.5 * (signed / sigma)**2)
    prompt /= prompt.sum()
    result = {'SHG / THG': prompt}
    for name, tau in lifetimes.items():
        if tau is None or not np.isfinite(tau) or tau <= 0:
            continue
        decay = np.exp(-phase / tau)
        decay /= decay.sum()
        p = np.maximum(0, np.fft.irfft(np.fft.rfft(prompt)*np.fft.rfft(decay), n=n))
        result[name] = p / p.sum()
    order = np.argsort(signed)
    return signed[order], {name: p[order] for name,p in result.items()}


def fractions(t, distributions, start, end):
    mask = (t >= start) & (t <= end)
    return {name: float(p[mask].sum()) for name,p in distributions.items()}


def best_gate(t, prompt, retention):
    # Shortest contiguous time interval attaining target prompt retention.
    c = np.r_[0., np.cumsum(prompt)]
    end = np.searchsorted(c, c[:-1] + retention, side='left')
    starts = np.arange(len(t)); valid = end <= len(t)
    starts, end = starts[valid], end[valid]
    j = np.argmin(end - starts)
    return float(t[starts[j]]), float(t[end[j]-1])


def band_fraction(spectra, name, lo, hi):
    d = spectra[(spectra['name']==name)&(spectra['spectrum_type']=='EM')]
    d = d[['wavelength_nm','value_norm']].dropna().groupby('wavelength_nm').mean().sort_index()
    if len(d)<2 or lo<d.index.min() or hi>d.index.max(): return None
    x = d.index.to_numpy(float); y = np.maximum(0,d.value_norm.to_numpy(float))
    grid = np.r_[lo,x[(x>lo)&(x<hi)],hi]
    area = np.trapz(y,x)
    return float(np.trapz(np.interp(grid,x,y),grid)/area) if area>0 else None


def render(spectra, names, metadata, mp, windows):
    import streamlit as st
    import pandas as pd
    import plotly.graph_objects as go
    with st.expander('Advanced · TauSense / temporal filtering', expanded=False):
        if not st.checkbox('Enable simulated temporal filtering', key='tau_enable'):
            st.caption('Estimate prompt harmonic retention and fluorescence rejection using adjustable lifetimes and an estimated IRF.')
            return
        st.caption('Simulation only: Gaussian IRF, mono-exponential fluorescence, periodic excitation. Not a calibrated Leica gate or absolute photon-count prediction.')
        a,b,c = st.columns(3)
        fwhm = a.number_input('Estimated IRF FWHM (ps)',100,1500,200,25)
        rep = b.number_input('Laser repetition rate (MHz)',10.,120.,80.,1.)
        target = c.slider('Minimum harmonic retention (%)',80,99,95)
        lifetimes = {}
        for col,name in zip(st.columns(max(1,len(names))),names):
            vals = metadata.loc[metadata['name']==name,'lifetime_ns'] if 'lifetime_ns' in metadata else []
            vals = pd.to_numeric(pd.Series(vals,dtype='object'),errors='coerce').dropna()
            known = len(vals)>0 and 0<float(vals.iloc[0])<=100
            default = float(vals.iloc[0]) if known else 2.5
            lifetimes[name] = col.number_input(f'{name} lifetime (ns)',.05,100.,default,.05,key=f'tau_life_{name}')
            col.caption('Stored lifetime; editable' if known else 'Estimated 2.5 ns; editable')
        t, dist = distributions(fwhm,rep,lifetimes)
        auto = st.checkbox('Automatically optimize early gate',True)
        lo,hi = best_gate(t,dist['SHG / THG'],target/100)
        if not auto:
            limit = float(np.floor(500/rep*100)/100)
            lo,hi = st.slider('Gate relative to prompt peak (ns)',-limit,limit,(-.25,.25),.01,key=f'tau_gate_{rep}')
        ret = fractions(t,dist,lo,hi)
        a,b = st.columns([1,2])
        a.metric('Harmonic photons retained',f"{ret['SHG / THG']:.1%}")
        a.write(f'Gate: {lo*1000:.0f} to {hi*1000:.0f} ps')
        if ret['SHG / THG']+1e-8 < target/100: a.warning('Below target harmonic retention.')
        fig = go.Figure()
        for name,p in dist.items():
            fig.add_scatter(x=t,y=p/p.max(),mode='lines',name=name)
        fig.add_vrect(x0=lo,x1=hi,fillcolor='green',opacity=.15,line_width=0)
        fig.update_layout(height=280,margin=dict(l=35,r=10,t=10,b=35),xaxis_title='Time relative to prompt peak (ns)',yaxis_title='Peak-normalized arrival density',legend=dict(orientation='h'))
        b.plotly_chart(fig,use_container_width=True)
        rows=[]
        for name in names:
            rows.append({'Fluorophore':name,'Lifetime (ns)':lifetimes[name],'Retained (%)':100*ret[name],'Rejected (%)':100*(1-ret[name])})
        if rows: st.dataframe(pd.DataFrame(rows).round(2),hide_index=True,use_container_width=True)
        rows=[]
        for label,low,high in windows:
            h = ', '.join(h for h,d in [('SHG',2),('THG',3)] if low<=mp/d<=high)
            for name in names:
                s=band_fraction(spectra,name,low,high)
                e=curve(spectra,name,'EX_2P',np.array([mp]))[0]
                rows.append({'Channel':label,'Band (nm)':f'{low}–{high}','Harmonic':h or '—','Fluorophore':name,'Spectral (%)':None if s is None else 100*s,'Spectral + gate (%)':None if s is None else 100*s*ret[name],'2P-adjusted proxy (%)':None if s is None or not np.isfinite(e) else 100*s*ret[name]*e})
        if rows: st.dataframe(pd.DataFrame(rows).round(3),hide_index=True,use_container_width=True)
        st.caption('Spectral % is the fraction of total recorded emission area in the window; incomplete spectral coverage is unknown. The gate is hypothetically applied to every listed channel; for fluorescence-only channels it can be left off on the instrument. The 2P-adjusted proxy is relative, not a harmonic-to-fluorescence ratio. Actual TauGating settings and timing resolution must be verified in LAS X.')
