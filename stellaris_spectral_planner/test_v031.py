import sys, types
import numpy as np
import pandas as pd
from curated_2p import NAMES, GCAMP, reference, merge_reference, key
from brightness import scale, MODES, reference_peak_action
from optimizer_v030 import curve, optimize

def named(meta, d): return d.assign(name=meta['name'])

def test_library():
    assert len(NAMES)==17
    for n in NAMES:
        m,d=reference(n)
        assert key(m['name'])==n
        for k,g in d.groupby('spectrum_type'):
            assert g.wavelength_nm.is_monotonic_increasing and g.wavelength_nm.is_unique
            assert np.isclose(g.value_norm.max(),1) and (g.value_norm>=0).all()
            assert g.source.str.len().min()>10
        s=named(m,d); ex=s[s.spectrum_type=='EX_2P']
        assert np.isnan(curve(s,m['name'],'EX_2P',[ex.wavelength_nm.max()+1])[0])
        assert np.isnan(curve(s,m['name'],'EX_2P',[ex.wavelength_nm.min()-1])[0])

def test_gcamp_and_brightness():
    for n in GCAMP:
        m,d=reference(n+' [estimated EM]'); s=named(m,d)
        assert m['state']=='calcium-bound' and set(d.spectrum_type)=={'EM','EX_2P'}
        assert np.isfinite(reference_peak_action(s,m['name']))
        meta=pd.DataFrame([m]); val=scale(s,meta,m['name'],940,MODES[3])
        assert np.isclose(val,d[(d.spectrum_type=='EX_2P')&(d.wavelength_nm==940)].value_raw.iloc[0])
        assert np.isnan(scale(s,meta,m['name'],1250,MODES[3]))
    m,d=reference('GCaMP6s'); s=named(m,d)
    r=optimize(s,[m['name']],current_mp=1040,vary_mp=False,harmonics=('SHG',))
    assert any(w[0]=='SHG' for w in r['windows'])
    assert np.isnan(curve(s,m['name'],'EM',[400])[0])

def test_merge_and_no_implicit_gm():
    m,d=merge_reference('mCherry',({'name':'mCherry','source':'FPbase','quantum_yield':.22},pd.DataFrame({'wavelength_nm':[600,610,1080,1100],'value_raw':[.7,1.,1.,.5],'value_norm':[.7,1.,1.,.5],'spectrum_type':['EM','EM','EX_2P','EX_2P']})))
    assert set(d.spectrum_type)=={'EM','EX_2P'}
    assert d[d.spectrum_type=='EM'].source.unique().tolist()==['FPbase']
    assert len(d[d.spectrum_type=='EX_2P'])>2
    s=named(m,d); assert np.isnan(reference_peak_action(s,m['name']))
    assert np.isfinite(scale(s,pd.DataFrame([m]),m['name'],1300,MODES[1]))
    assert np.isnan(scale(s,pd.DataFrame([m]),m['name'],1300,MODES[3]))
    assert key('Alexa488')=='Alexa Fluor 488'
    assert key('mTagBFP2') is None  # not the same protein as EBFP2
    assert key('EYFP') is None # do not substitute generic YFP

def test_session_provenance():
    fake=types.ModuleType('streamlit'); fake.session_state={}
    core=types.ModuleType('core'); core.clean_spectrum_df=lambda x:x.assign(value_norm=x.value_raw/x.value_raw.max())
    orig={k:sys.modules.get(k) for k in ('streamlit','core','session_store')}
    sys.modules['streamlit']=fake; sys.modules['core']=core; sys.modules.pop('session_store',None)
    try:
        import session_store as ss
        m,d=reference('GCaMP6s'); ss.upsert_fluorophore(m,d)
        s=ss.read_spectra(); assert (s[s.spectrum_type=='EX_2P'].quantity=='action_cross_section').all()
        assert np.isfinite(reference_peak_action(s,m['name']))
        original=fake.session_state; fake.session_state={}; assert ss.read_spectra().empty
        fake.session_state=original
        ss.import_custom_long_csv(pd.DataFrame({'name':['Custom']*2,'spectrum_type':['EX_2P']*2,'wavelength_nm':[900,920],'intensity':[1.,2.],'units':['GM']*2,'source':['custom']*2}))
        assert np.isnan(reference_peak_action(ss.read_spectra(),'Custom'))
    finally:
        for k,v in orig.items():
            if v is None: sys.modules.pop(k,None)
            else: sys.modules[k]=v


def test_keep_wider_fpbase():
    m,d=merge_reference('Alexa Fluor 488',({'name':'Alexa Fluor 488','source':'FPbase'},pd.DataFrame({'wavelength_nm':[700,950,1250,500,520],'value_raw':[.2,1.,.05,.8,1.],'value_norm':[.2,1.,.05,.8,1.],'spectrum_type':['EX_2P','EX_2P','EX_2P','EM','EM']})))
    assert 'wider FPbase' in m['source']
    assert d[d.spectrum_type=='EX_2P'].wavelength_nm.max()==1250
