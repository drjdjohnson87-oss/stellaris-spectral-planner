import numpy as np
import pandas as pd
import pytest
from laser_v0351 import *
from mpi_db import reference
from brightness_v033 import MODES,scale_status
from emission_style_v0351 import make_emission_harmonic_figure
from experiment_report_v0351 import report

def data(name):
    m,d=reference(name);d['name']=m['name'];return m['name'],d,pd.DataFrame([m])

def test_modes():
    assert source_for(True,False)==TUNABLE
    assert source_for(False,True)==FIXED
    assert source_for(True,True)==DUAL
    with pytest.raises(ValueError):source_for(False,False)
    assert active_mp(DUAL,920)==920
    assert permitted_harmonics(DUAL)==['SHG','THG',FIXED_SHG]

def test_harmonic_only():
    r=optimize_output(pd.DataFrame(),[],DUAL,1200,['SHG','THG',FIXED_SHG],vary_mp=False)
    assert r['windows']==[('THG',395,405),(FIXED_SHG,518,528),('SHG',595,605)]
    r=optimize_output(pd.DataFrame(),[],DUAL,1045,['SHG',FIXED_SHG],vary_mp=False)
    assert len(r['windows'])==1 and ' + ' in r['windows'][0][0]
    r=optimize_output(pd.DataFrame(),[],DUAL,1045,['SHG',FIXED_SHG],vary_mp=True)
    assert len(r['windows'])==2
    r=optimize_output(pd.DataFrame(),[],FIXED,920,['SHG'])
    assert r['mp']==1045

def test_action_sum():
    n,d,m=data('GCaMP6s')
    a=scale_status(d,m,n,920,MODES[3])[0];b=scale_status(d,m,n,1045,MODES[3])[0]
    assert np.isclose(dual_scale_status(d,m,n,920,MODES[3])[0],a+b)
    assert np.isnan(dual_scale_status(d,m,n,1200,MODES[3])[0])
    assert dual_scale_status(d,m,n,920,MODES[0])[0]==1

def test_dual_optimize():
    n,d,m=data('mCherry')
    r=optimize_output(d,[n],DUAL,920,['SHG',FIXED_SHG],vary_mp=False,metadata=m,brightness_aware=True)
    assert r['mp']==920 and ('SHG',455,465) in r['windows'] and (FIXED_SHG,518,528) in r['windows']
    assert r['weighted_channels'] and len(r['windows'])==3
    r=optimize_output(d,[n],DUAL,1045,['SHG',FIXED_SHG],vary_mp=False,metadata=m,brightness_aware=True)
    assert len(r['windows'])==2 and any(' + ' in x[0] for x in r['windows'])
    r=optimize_output(d,[n],DUAL,920,[],vary_mp=True,metadata=m,brightness_aware=True)
    assert r['mp']==920 and len(r['windows'])==1

def test_warnings_and_plot():
    n,d,m=data('mCherry')
    windows=[('Ch 1',518,528),('Ch 2',595,605),('Ch 3',395,405)]
    assert not dual_issues(1200,['SHG','THG',FIXED_SHG],windows,[],True)
    assert any('unrequested fixed SHG' in t for t in dual_issues(1200,['SHG'],windows,[],True))
    f=make_emission_harmonic_figure(d,[n],1200,windows,fixed_on=True)
    assert all(any(v in a.text for a in f.layout.annotations) for v in ['522.5 nm','600.0 nm','400.0 nm'])
    f=make_emission_harmonic_figure(d,[n],1045,windows,fixed_on=True)
    assert sum('522.5 nm' in a.text for a in f.layout.annotations)==1

def test_config():
    c={'mp':1200,'tunable_mp':1200,'laser_source':DUAL,'harmonics':['THG',FIXED_SHG],'names':[], 'windows':[{'lo':400,'hi':410,'visible':True}]*4}
    assert validate_lasers(c)['harmonics']==c['harmonics']
    for change in [{'mp':920},{'harmonics':['THG','THG']},{'harmonics':['THG','bad']},{'laser_source':TUNABLE}]:
        with pytest.raises(ValueError): validate_lasers({**c,**change})
    legacy={**c,'laser_source':FIXED,'mp':1045,'harmonics':['SHG']}
    assert validate_lasers(legacy)['laser_source']==FIXED
    n,d,m=data('mCherry')
    fig=make_emission_harmonic_figure(d,[n],1200,fixed_on=True)
    html=report(c,[n],[n],m,[],[fig],pd.DataFrame(),MODES[0])
    assert all(s in html for s in ['Both outputs','Stephan Junek','v0.35.1'])
