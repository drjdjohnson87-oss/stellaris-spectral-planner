"""Wavelength-coloured emission display; no spectral or optimizer changes."""
from __future__ import annotations
from harmonic_v034 import harmonic_band

from html import escape
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# Perceptually adjusted display colours, not a physical colour matching function.
# Beyond visible red the colours are deliberately false-colour burgundy.
ANCHORS = [(375,'#7952bd'),(400,'#7653ce'),(435,'#4c58cf'),
           (460,'#357ad0'),(480,'#159eb7'),(495,'#149d79'),
           (510,'#209a47'),(530,'#55a12c'),(550,'#82a52b'),
           (570,'#b59616'),(585,'#d58c20'),(600,'#df6a27'),
           (620,'#d74636'),(650,'#c13443'),(680,'#a32e48'),
           (720,'#8b3150'),(800,'#6e3759')]


def wavelength_color(wavelength):
    """Return a readable display colour for the given wavelength in nm."""
    w = float(wavelength)
    if not np.isfinite(w):
        return '#64748b'
    x = [a[0] for a in ANCHORS]
    rgb = [[int(h[k:k+2],16) for k in (1,3,5)] for _,h in ANCHORS]
    vals = [round(float(np.interp(w,x,[p[i] for p in rgb]))) for i in range(3)]
    return '#'+''.join(f'{v:02x}' for v in vals)


def rgba(color, alpha):
    return f'rgba({int(color[1:3],16)},{int(color[3:5],16)},{int(color[5:7],16)},{alpha})'


def emission_peak(spectra, name):
    d = spectra[(spectra['name']==name)&(spectra['spectrum_type']=='EM')]
    d = d[['wavelength_nm','value_norm']].apply(pd.to_numeric,errors='coerce')
    d = d[np.isfinite(d.wavelength_nm)&np.isfinite(d.value_norm)]
    if d.empty or d.value_norm.max()<=0:
        return np.nan
    # Centre of a flat maximum rather than the first tied sample.
    return float(d.loc[d.value_norm==d.value_norm.max(),'wavelength_nm'].median())


def make_emission_harmonic_figure(spectra, names, mp_excitation_nm, tune_windows=None, show_harmonic_bands=True, fixed_on=False):
    fig=go.Figure()
    windows=list(tune_windows or [])
    # Label lanes keep neighbouring narrow channels distinct. Stable sorting
    # is visual only: the actual channel ID and window are never changed.
    lanes=[]
    for label,lo,hi in sorted(windows,key=lambda w:(w[1]+w[2])/2):
        mid=(lo+hi)/2
        lane=next((i for i,last in enumerate(lanes) if mid-last>=76),len(lanes))
        if lane==len(lanes): lanes.append(mid)
        else: lanes[lane]=mid
        fig.add_vrect(x0=lo,x1=hi,fillcolor='rgba(100,116,139,0.12)',line_width=0,layer='below')
        # A stronger neutral header strip makes the precise band easy to see.
        fig.add_shape(type='rect',xref='x',yref='paper',x0=lo,x1=hi,y0=0.975,y1=1.0,
                      fillcolor='rgba(100,116,139,0.48)',line_width=0,layer='below')
        fig.add_annotation(x=mid,y=1.025,xref='x',yref='paper',yanchor='bottom',
                           yshift=lane*21,text=escape(str(label)),showarrow=False,
                           font=dict(size=10,color='#ffffff'),bgcolor='#536375',borderpad=3,
                           hovertext=f'{escape(str(label))}: {lo:g}–{hi:g} nm ({hi-lo:g} nm wide)')
    for name in names:
        em=spectra[(spectra['name']==name)&(spectra['spectrum_type']=='EM')]
        if em.empty: continue
        peak=emission_peak(spectra,name); color=wavelength_color(peak)
        # Similar emission peaks retain their physical hue but get a distinct
        # line style. Harmonic markers remain solid regardless.
        prior=sum(1 for t in fig.data if abs(float(t.meta['peak_nm'])-peak)<=14) if np.isfinite(peak) else 0
        dash=['solid','dash','dot','dashdot'][prior%4]
        fig.add_trace(go.Scatter(x=em['wavelength_nm'],y=em['value_norm'],mode='lines',name=f'{name} · EM',
                   line=dict(color=color,width=2.7,dash=dash),fill='tozeroy',fillcolor=rgba(color,.045),
                   meta=dict(peak_nm=peak),hovertemplate='%{x:.0f} nm<br>rel. %{y:.3f}<extra>%{fullData.name}</extra>'))
    lines=[('THG',float(mp_excitation_nm)/3),('SHG',float(mp_excitation_nm)/2)]
    if fixed_on:
        lines=[('THG · tunable',float(mp_excitation_nm)/3),('SHG · tunable',float(mp_excitation_nm)/2),('SHG · 1045',522.5)]
        if abs(float(mp_excitation_nm)/2-522.5)<1e-8: lines=[lines[0],('SHG · both',522.5)]
    for idx,(label,w) in enumerate(lines):
        center=int(w+.5); color=wavelength_color(w)
        band=harmonic_band(w)
        if show_harmonic_bands and band:
            fig.add_vrect(x0=band[0],x1=band[1],fillcolor=rgba(color,.10),line_width=0,layer='below')
        if not 375<=w<=800: continue
        fig.add_shape(type='line',xref='x',yref='paper',x0=w,x1=w,y0=0,y1=1,
                      line=dict(color=color,width=2.2,dash='solid'),layer='above')
        fig.add_annotation(x=w,y=.94-(.12 if fixed_on and label=='SHG · 1045' else 0),xref='x',yref='paper',xanchor='left',yanchor='top',xshift=5,
                           text=f'<b>{label}</b> {w:.1f} nm',showarrow=False,font=dict(size=11,color=color))
    fig.update_layout(height=390,xaxis_title='Detected wavelength (nm)',yaxis_title='Relative emission',
                      yaxis_range=[0,1.05],hovermode='x unified',
                      legend=dict(orientation='h',yanchor='top',y=-.17,xanchor='left',x=0,font=dict(size=10)),
                      margin=dict(l=48,r=15,t=max(35,21*len(lanes)+13),b=78))
    fig.update_xaxes(range=[375,800],showgrid=False,zeroline=False)
    fig.update_yaxes(gridcolor='rgba(127,127,127,0.13)',zeroline=False)
    return fig


def channel_caption(channel,lo,hi,enabled=True):
    color=wavelength_color((lo+hi)/2) if enabled else '#8b949e'
    return (f'<span style="display:inline-block;width:10px;height:10px;border-radius:3px;'
            f'background:{color};margin-right:6px;vertical-align:baseline"></span>'
            f'<span style="font-size:.78rem;opacity:{1 if enabled else .65}">'
            f'{lo:g}–{hi:g} nm · {hi-lo:g} nm'+(' · Off' if not enabled else '')+'</span>')


def channel_summary(windows, assignments=None):
    """Compact legend outside the plot; no claims about manually set targets."""
    if not windows: return ''
    assignments=assignments or {}
    parts=[]
    for ch,lo,hi in windows:
        color=wavelength_color((lo+hi)/2)
        label=escape(str(ch))
        target=assignments.get(ch)
        title=f'{label} · {escape(str(target))}' if target else label
        parts.append(f'<div style="flex:1 1 124px;min-width:0;padding:5px 8px;'
                     f'border-left:3px solid {color};background:rgba(127,127,127,.075);border-radius:3px">'
                     f'<div style="font-size:.77rem;font-weight:650;overflow-wrap:anywhere">{title}</div>'
                     f'<div style="font-size:.72rem;opacity:.8">{lo:g}–{hi:g} nm · {hi-lo:g} nm wide</div></div>')
    return '<div style="display:flex;flex-wrap:wrap;gap:6px;margin:0 0 7px">'+''.join(parts)+'</div>'
