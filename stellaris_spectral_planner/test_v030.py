import sys, types
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from optimizer_v030 import optimize
from brightness import MODES,scale,profile,channel_metrics
from experiment_report import report

def data():
    rows=[]
    for n,peak,ex in [('Target',510,.02),('Background',620,1.)]:
        for w in range(380,801): rows.append((n,'EM',w,np.exp(-.5*((w-peak)/20)**2)))
        for w in range(680,1301): rows.append((n,'EX_2P',w,ex))
        for w in range(400,601): rows.append((n,'AB_1P',w,.5))
    return pd.DataFrame(rows,columns=['name','spectrum_type','wavelength_nm','value_norm'])

def test_background():
    r=optimize(data(),['Target','Background'],current_mp=1040,vary_mp=False,harmonics=(),target_names=['Target'])
    assert [w[0] for w in r['windows']]==['Target']
    assert any(r['rows'][i]['Fluorophore']=='Background' for i in range(2))
    r=optimize(data(),['Target','Background'],current_mp=1200,vary_mp=False,harmonics=('SHG','THG'),target_names=[])
    assert {w[0] for w in r['windows']}=={'SHG','THG'}

def test_scaling():
    s=data(); md=pd.DataFrame([{'name':'Target','quantum_yield':.5,'ext_coeff':50000}])
    assert np.isclose(scale(s,md,'Target',1040,MODES[1]),.02)
    assert np.isclose(scale(s,md,'Target',1040,MODES[2]),12500)
    assert np.isclose(scale(s,md,'Target',1040,MODES[3],gm=50),1.)
    assert np.isnan(scale(s,md,'Target',1040,MODES[3]))
    assert np.isnan(scale(s,md,'Target',1400,MODES[1]))
    x,y=profile(s,'Target',MODES[4],1000.)
    assert np.isclose(np.trapezoid(y,x),1000.)
    m=channel_metrics(s,['Target'],[('All',380,800)],1040,{'Target':1000.},MODES[4]); assert np.isclose(m['Scaled signal'].iloc[0],1000.)
    s=s[s.wavelength_nm>=450]; m=channel_metrics(s,['Target'],[('Partial',380,500)],1040,{'Target':1000.},MODES[4]); assert np.isnan(m['Scaled signal'].iloc[0])

def test_report():
    cfg={'mp':1040,'harmonics':['SHG'],'windows':[{'lo':515,'hi':525,'visible':True}]}
    md=pd.DataFrame([{'name':'Target','source':'<source>'}])
    html=report(cfg,['Target'],[],md,['warning <x>'],[go.Figure(go.Scatter(x=[1,2],y=[1,2]))],pd.DataFrame(),MODES[0])
    assert 'warning &lt;x&gt;' in html and '&lt;source&gt;' in html and 'Background: Target' in html and 'Plotly.newPlot' in html

def test_session_store():
    # Simulate independent session state mappings; actual Streamlit unavailable.
    fake=types.ModuleType('streamlit'); fake.session_state={}
    core=types.ModuleType('core'); core.clean_spectrum_df=lambda x:x.assign(value_norm=x.value_raw/x.value_raw.max())
    old_st,old_core=sys.modules.get('streamlit'),sys.modules.get('core')
    sys.modules['streamlit']=fake; sys.modules['core']=core
    try:
        import session_store as ss
        ss.upsert_fluorophore({'name':'Private'},pd.DataFrame({'wavelength_nm':[500,501],'value_raw':[.5,1.],'value_norm':[.5,1.],'spectrum_type':['EM','EM']}))
        a=fake.session_state; fake.session_state={}
        assert ss.read_spectra().empty
        fake.session_state=a; assert len(ss.read_spectra())==2
        ss.delete_fluorophore('Private'); assert ss.read_spectra().empty
    finally:
        for k,v in [('streamlit',old_st),('core',old_core)]:
            if v is None: sys.modules.pop(k,None)
            else: sys.modules[k]=v
