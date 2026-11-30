import numpy as np
import pandas as pd
from curated_v032 import NAMES, GCAMP, QY, merge_reference
from brightness_v033 import action_curve, action_coverage, scale, MODES
from optimizer_v033 import optimize

def named(m,d): return d.assign(name=m['name'])

def test_library_audit():
    for n in NAMES:
        m,d=merge_reference(n); s=named(m,d); md=pd.DataFrame([m]); a=d[d.spectrum_type=='EX_2P_ABS']; lo,hi=a.wavelength_nm.min(),a.wavelength_nm.max()
        v,_=action_curve(s,md,m['name'],[lo,(lo+hi)/2,hi,lo-1,hi+1])
        assert np.isnan(v[-2:]).all()
        if n in GCAMP or n in QY:
            assert np.isfinite(v[:3]).all() and (v[:3]>=0).all()
            assert action_coverage(s,md,m['name'])==(lo,hi)
        else: assert np.isnan(v).all()

def test_wide_fpbase_independent():
    remote=({'name':'EGFP','source':'FPbase'},pd.DataFrame({'spectrum_type':['EX_2P']*3+['EM']*2,'wavelength_nm':[680,940,1300,500,520],'value_raw':[.1,1,.1,.7,1],'value_norm':[.1,1,.1,.7,1]}))
    m,d=merge_reference('EGFP',remote); s=named(m,d); md=pd.DataFrame([m]); assert d[d.spectrum_type=='EX_2P'].wavelength_nm.max()==1300
    assert d[d.spectrum_type=='EX_2P_ABS'].wavelength_nm.max()==1070
    assert np.isclose(scale(s,md,'EGFP',940,MODES[3]),51.032*.77)
    assert np.isnan(scale(s,md,'EGFP',1200,MODES[3]))

def test_gcamp_gm():
    m,d=merge_reference('GCaMP6s'); s=named(m,d); md=pd.DataFrame([m]); n=m['name']
    assert np.isclose(scale(s,md,n,940,MODES[3]),28.5)
    assert np.isnan(scale(s,md,n,1200,MODES[3]))
    r=optimize(s,[n],current_mp=1200,vary_mp=False,harmonics=('THG',),metadata=md,brightness_aware=True)
    assert not r['quantitative'] and r['notices'] and r['missing_2p']

def example():
    rows=[]
    for n,em,acts in [('A',520,[100,1]),('B',600,[10,20])]:
        for x in range(380,801):
            v=np.exp(-.5*((x-em)/20)**2); rows.append((n,'EM',x,v,v,'relative_emission','relative'))
        for kind in ('EX_2P','EX_2P_ABS'):
            for x,v in zip([1000,1040],acts):rows.append((n,kind,x,v,v/max(acts),'action_cross_section','GM'))
    s=pd.DataFrame(rows,columns=['name','spectrum_type','wavelength_nm','value_raw','value_norm','quantity','units']);return s,pd.DataFrame({'name':['A','B']})

def test_quant_ranking_and_target_floor():
    s,m=example()
    r=optimize(s,['A','B'],harmonics=('SHG',),min_mp=1000,max_mp=1040,metadata=m,brightness_aware=True,allocate_fluorescence=False)
    assert r['quantitative'] and r['mp']>=1035 and r['gm_score']>=0
    r=optimize(s,['A','B'],harmonics=('SHG',),min_mp=1000,max_mp=1040,metadata=m,brightness_aware=True,target_names=['A'])
    assert r['quantitative'] and r['mp']<=1036 and r['weighted_channels']
    assert 'B' not in [w[0] for w in r['windows']]
    assert all(a[2]<=b[1] for a,b in zip(r['windows'],r['windows'][1:]))

def test_unverified_fallback_and_fixed_mp():
    s,m=example(); s.loc[(s.name=='B') & s.spectrum_type.str.startswith('EX_2P'),'quantity']='cross_section_unspecified'
    r=optimize(s,['A','B'],current_mp=1020,vary_mp=False,harmonics=(),metadata=m,brightness_aware=True)
    assert not r['quantitative'] and not r['weighted_channels'] and r['mp']==1020 and r['notices']

def test_session_roundtrip(monkeypatch):
    import sys,types,importlib
    st=types.ModuleType('streamlit');st.session_state={}
    core=types.ModuleType('core');core.clean_spectrum_df=lambda d:d.assign(value_norm=d.value_raw/d.value_raw.max())
    monkeypatch.setitem(sys.modules,'streamlit',st);monkeypatch.setitem(sys.modules,'core',core)
    sys.modules.pop('session_store_v032',None)
    ss=importlib.import_module('session_store_v032')
    m,d=merge_reference('GCaMP6s');ss.upsert_fluorophore(m,d)
    spectra=ss.read_spectra(); meta=ss.read_fluorophores(); n=m['name']; assert scale(spectra,meta,n,940,MODES[3])==28.5
    export=spectra.rename(columns={'value_raw':'intensity'})
    st.session_state={};ss.import_custom_long_csv(export)
    assert scale(ss.read_spectra(),ss.read_fluorophores(),n,940,MODES[3])==28.5
    sys.modules.pop('session_store_v032',None)

def test_brightness_plot_fallback():
    import plotly.graph_objects as go
    from brightness_v033 import apply_emission_scale,channel_metrics
    m,d=merge_reference('GCaMP6s'); s=named(m,d); n=m['name']; em=s[s.spectrum_type=='EM']
    f=go.Figure(go.Scatter(x=em.wavelength_nm,y=em.value_norm,name=n+' · EM'))
    assert apply_emission_scale(f,s,[n],MODES[3],{n:np.nan})==[n]
    assert not f.data and 'GM/nm' in f.layout.yaxis.title.text
    t=channel_metrics(s,[n],[('Ch1',395,405)],1200,{n:np.nan},MODES[3]); assert np.isnan(t['Scaled signal'].iloc[0])

def test_fluorescence_peak_at_unrequested_shg():
    s,m=example()
    for aware in (False,True):
        r=optimize(s,['A'],current_mp=1040,harmonics=(),metadata=m,brightness_aware=aware)
        n,lo,hi=r['windows'][0]
        assert lo<=520<=hi and hi-lo>=10
        assert any('unrequested SHG' in t for t in r['notices'])
        assert r['quality'][0]['Captured known detector-range emission']>=.98

def test_distinct_peaks_and_partial_background():
    s,m=example()
    for aware in (False,True):
        r=optimize(s,['A','B'],current_mp=1020,harmonics=(),metadata=m,brightness_aware=aware)
        assert len(r['windows'])==2
        for n,lo,hi in r['windows']: assert lo<=({'A':520,'B':600}[n])<=hi
        assert r['windows'][0][2]<=r['windows'][1][1]
    s=s[~((s.name=='B')&(s.spectrum_type=='EM')&(s.wavelength_nm<580))]
    r=optimize(s,['A','B'],current_mp=1020,harmonics=(),metadata=m,target_names=['A'])
    assert len(r['windows'])==1 and r['windows'][0][1]<=520<=r['windows'][0][2]
    assert not r['quality'][0]['Within target']
    assert r['quality'][0]['Other / target (equal peak proxy)'] is None

def test_no_mixed_axes_absolute():
    import plotly.graph_objects as go
    from brightness_v033 import apply_emission_scale,channel_metrics
    s,m=example(); f=go.Figure()
    for n in ('A','B'):
        d=s[(s.name==n)&(s.spectrum_type=='EM')]; f.add_scatter(x=d.wavelength_nm,y=d.value_norm,name=n+' · EM')
    unknown=apply_emission_scale(f,s,['A','B'],MODES[3],{'A':100,'B':np.nan})
    assert unknown==['B'] and len(f.data)==1 and f.data[0].name=='A · EM'
    assert 'yaxis2' not in f.layout.to_plotly_json() and np.isclose(np.trapezoid(f.data[0].y,f.data[0].x),100)
