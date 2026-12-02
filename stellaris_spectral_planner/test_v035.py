import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from laser_v035 import (TUNABLE,FIXED,active_mp,permitted_harmonics,validate_lasers,optimize_output,comparison,harmonic_comparison,alternate_marker)
from mpi_db import reference
from brightness_v033 import MODES,scale_status,apply_emission_scale
from emission_style_v035 import make_emission_harmonic_figure
from experiment_report_v035 import report

def data(name):
    m,d=reference(name);d['name']=m['name'];return m['name'],d,pd.DataFrame([m])

def test_fixed_harmonics():
    assert active_mp(FIXED,920)==1045 and active_mp(TUNABLE,920)==920
    assert permitted_harmonics(FIXED)==['SHG']
    r=optimize_output(pd.DataFrame(),[],FIXED,920,['SHG'],vary_mp=True)
    assert r['mp']==1045 and r['windows']==[('SHG',518,528)] and r['laser_source']==FIXED
    with pytest.raises(ValueError): optimize_output(pd.DataFrame(),[],FIXED,920,['THG'])
    h=harmonic_comparison(1200,[('Ch 1',518,528)])
    assert h.iloc[2]['Wavelength (nm)']==522.5 and h.iloc[2]['Active channels']=='Ch 1'
    assert h.iloc[3]['Suggested band (nm)']=='Outside range'

def test_fixed_fluorescence():
    n,d,m=data('mCherry')
    r=optimize_output(d,[n],FIXED,920,[],vary_mp=True,metadata=m,brightness_aware=True)
    assert r['mp']==1045 and r['weighted_channels'] and len(r['windows'])==1
    r=optimize_output(d,[n],FIXED,920,['SHG'],metadata=m,brightness_aware=True)
    assert r['mp']==1045 and ('SHG',518,528) in r['windows']

def test_tunable_keeps_sweep():
    r=optimize_output(pd.DataFrame(),[],TUNABLE,900,['THG'],vary_mp=True)
    assert r['mp']==1140 and r['windows']==[('THG',380,390)]

def test_comparison_modes():
    n,d,m=data('GCaMP6s')
    t=comparison(d,m,[n],920,MODES[3])
    assert np.isclose(t.iloc[0,1],23.0566) and np.isfinite(t.iloc[0,2])
    t=comparison(d,m,[n],1200,MODES[3]); assert np.isnan(t.iloc[0,1])
    r=comparison(d,m,[n],920,MODES[0]); assert 0<r.iloc[0,1]<=1 and 0<=r.iloc[0,2]<=1

def test_config():
    legacy={'mp':920,'harmonics':['SHG','THG']}
    assert validate_lasers(legacy)==legacy
    fixed={'mp':1045,'laser_source':FIXED,'tunable_mp':920,'harmonics':['SHG'],'compare_lasers':True,'tunable_harmonics':['SHG','THG'],'fixed_harmonics':['SHG']}
    assert validate_lasers(fixed)==fixed
    for change in [{'mp':920},{'tunable_mp':1500},{'harmonics':['THG']},{'compare_lasers':'yes'}]:
        with pytest.raises(ValueError):validate_lasers({**fixed,**change})

def test_plot_and_report():
    n,d,m=data('mCherry')
    f=make_emission_harmonic_figure(d,[n],1045,[('Ch 1',518,528)])
    assert any('522.5 nm' in a.text for a in f.layout.annotations)
    factor=scale_status(d,m,n,1045,MODES[3])[0];apply_emission_scale(f,d,[n],MODES[3],{n:factor})
    assert len(f.data)==1 and f.data[0].yaxis is None
    assert 'GM/nm' in f.layout.yaxis.title.text
    ex=go.Figure();ex.update_xaxes(range=[700,950]);alternate_marker(ex,TUNABLE,920)
    assert ex.layout.shapes[0].x0==1045 and ex.layout.xaxis.range[1]>=1045
    c={'mp':1045,'laser_source':FIXED,'tunable_mp':920,'harmonics':['SHG'],'windows':[{'visible':True,'lo':518,'hi':528}]}
    h=harmonic_comparison(920,[('Ch 1',518,528)])
    doc=report(c,[n],[n],m,[],[ex,f],pd.DataFrame(),MODES[3],comparison_tables=[('Harmonics',h)])
    assert all(x in doc for x in ['Fixed 1045 nm','stored tunable: 920','Independent laser comparison','522.5','Stephan Junek'])
