import numpy as np
import pandas as pd
import plotly.graph_objects as go
from curated_2p import NAMES, GCAMP, reference
from brightness_v0311 import (MODES, scale_status, apply_emission_scale, channel_metrics, reference_action_estimate)


def data(n):
    m,d=reference(n)
    return m,d.assign(name=m['name'])


def plot_for(s,names):
    fig=go.Figure()
    for n in names:
        d=s[(s.name==n)&(s.spectrum_type=='EM')]
        if not d.empty: fig.add_trace(go.Scatter(x=d.wavelength_nm,y=d.value_norm,name=f'{n} · EM'))
    fig.update_yaxes(range=[0,1.05])
    return fig


def test_all_reference_excitation():
    for n in NAMES:
        m,s=data(n); name=m['name']; meta=pd.DataFrame([m]); ex=s[s.spectrum_type=='EX_2P']; lo,hi=ex.wavelength_nm.min(),ex.wavelength_nm.max()
        for w in [lo,(lo+hi)/2,hi]:
            v,_=scale_status(s,meta,name,w,MODES[1]); assert np.isfinite(v) and 0<=v<=1
        for w in [lo-1,hi+1]:
            v,_=scale_status(s,meta,name,w,MODES[1]); assert np.isnan(v)


def test_gcamp_940_and_1200():
    for n in GCAMP:
        m,s=data(n); name=m['name']; meta=pd.DataFrame([m]);
        for mode in (MODES[1],MODES[3]):
            v,status=scale_status(s,meta,name,940,mode); assert np.isfinite(v) and v>0
            f=plot_for(s,[name]); assert not apply_emission_scale(f,s,[name],mode,{name:v}); assert np.isfinite(f.data[0].y).all()
            v,status=scale_status(s,meta,name,1200,mode); assert np.isnan(v) and '720–1080' in status
            f=plot_for(s,[name]); assert apply_emission_scale(f,s,[name],mode,{name:v})==[name]
            assert np.isclose(max(f.data[0].y),1) and f.data[0].line.dash=='dot' and f.data[0].yaxis=='y'
            assert 'Normalized' in f.layout.yaxis.title.text
            t=channel_metrics(s,[name],[('Ch1',510,520)],1200,{name:v},mode); assert np.isnan(t['Scaled signal'].iloc[0])


def test_mixed_plot_and_true_zero():
    m,s=data('GCaMP6s'); n=m['name']; m2,s2=data('GCaMP6f'); n2=m2['name']; s=pd.concat([s,s2]); f=plot_for(s,[n,n2]);
    assert apply_emission_scale(f,s,[n,n2],MODES[1],{n:np.nan,n2:0.})==[n]
    assert f.data[0].yaxis=='y2' and np.isclose(max(f.data[0].y),1)
    assert max(f.data[1].y)==0 and f.layout.yaxis2.range==(0,1.05)
    assert 'Relative' in f.layout.yaxis.title.text


def test_absorption_quantum_yield_and_ambiguous_gm():
    m,s=data('EGFP'); m['quantum_yield']=.6; meta=pd.DataFrame([m]); n=m['name']; p,reason=reference_action_estimate(s,meta,n)
    assert np.isclose(p,s.value_raw.max()*.6) and 'estimate' in reason
    v,_=scale_status(s,meta,n,940,MODES[3]); assert np.isfinite(v)
    m,s=data('Alexa Fluor 488'); m['quantum_yield']=.9
    assert np.isnan(reference_action_estimate(s,pd.DataFrame([m]),m['name'])[0])


def test_unknown_reason_modes():
    m,s=data('GCaMP6s'); n=m['name']; meta=pd.DataFrame([m]);
    v,r=scale_status(s,meta,n,940,MODES[2]); assert np.isnan(v) and '1P' in r
    v,r=scale_status(s,meta,n,940,MODES[4]); assert np.isnan(v) and 'counts' in r
    v,r=scale_status(s,meta,n,940,MODES[4],counts=100); assert v==100
