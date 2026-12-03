import numpy as np
import pandas as pd
from mpi_db import reference
from edge_rank import edge_emission
from optimizer_v034 import optimize
from laser_v0351 import optimize_output,TUNABLE,FIXED,DUAL

def data(n):
    m,d=reference(n); d['name']=m['name']; return m['name'],d,pd.DataFrame([m])

def test_tdtomato():
    n,d,m=data('tdTomato')
    for abs_mode in (False,True):
        r=optimize(d,[n],current_mp=1098,harmonics=['SHG'],metadata=m,brightness_aware=abs_mode)
        assert 1040<=r['mp']<=1060 and r['estimated_emission']==1
        assert np.isclose(r['score'],.02879)
        assert any(lo<=582<=hi for label,lo,hi in r['windows'] if label==n)
        assert r['unknown_emission']==0

def test_only_low_declining_edges():
    s=pd.DataFrame({'name':'test','spectrum_type':'EM','wavelength_nm':[500,505,510,515,520],'value_norm':[.03,.15,1,.6,.4]})
    g=np.arange(490,531); a=np.interp(g,s.wavelength_nm,s.value_norm,left=np.nan,right=np.nan)[None,:]
    b=edge_emission(s,['test'],g,a)
    assert np.allclose(b[0,:10],.03) and np.isnan(b[0,-10:]).all()
    assert np.isnan(a[0,0]) and np.allclose(b[0,10:31],a[0,10:31])
    s.loc[0,'value_norm']=.4
    a=np.interp(g,s.wavelength_nm,s.value_norm,left=np.nan,right=np.nan)[None,:]
    assert np.isnan(edge_emission(s,['test'],g,a)[0,0])

def test_laser_paths_and_fluorescence_only():
    n,d,m=data('tdTomato')
    for source in (TUNABLE,FIXED,DUAL):
        r=optimize_output(d,[n],source,1045,['SHG'],vary_mp=False,metadata=m,brightness_aware=True)
        assert r['mp']==1045 and len(r['windows'])==2
        r=optimize_output(d,[n],source,1045,[],metadata=m)
        assert r['mp']==1045 and len(r['windows'])==1
        assert r['windows'][0][1]<=582<=r['windows'][0][2]

def test_harmonic_only_vs_target():
    n,d,m=data('tdTomato')
    r=optimize(d,[n],current_mp=1098,harmonics=['SHG'],metadata=m,allocate_fluorescence=False)
    assert len(r['windows'])==1 and r['mp']!=1052
