import numpy as np,pandas as pd
from mpi_db import bundle,reference,resolve,badge,names
from brightness_v033 import action_curve,MODES,scale
from harmonic_v034 import harmonic_band,harmonic_only
from optimizer_v034 import optimize

def data(n):
 m,d=reference(n); d['name']=m['name']; return m,d,pd.DataFrame([m])

def test_catalogue():
 assert len(names())==779
 for n in names():
  m,d=reference(n)
  assert (d.value_raw>=0).all() and (d.value_norm<=1).all()
  assert not d[['spectrum_type','wavelength_nm']].duplicated().any(),n
  assert d.groupby('spectrum_type').value_norm.max().eq(1).all()

def test_calcium_and_units():
 m,d,md=data('GCaMP6s'); assert m['name']=='GCaMP6s (Ca-sat) [MPI]'
 assert np.isclose(action_curve(d,md,m['name'],[920])[0][0],23.0566)
 assert np.isnan(action_curve(d,md,m['name'],[1200])[0][0])
 assert d[d.spectrum_type.eq('EM')].wavelength_nm.max()==700
 assert resolve('jGCaMP8f (Ca-free) [MPI]')!=resolve('jGCaMP8f')

def test_action_not_double_scaled():
 m,d,md=data('Alexa Fluor 488'); assert np.isclose(action_curve(d,md,m['name'],[920])[0][0],34.98)
 m,d,md=data('mCherry'); assert np.isclose(action_curve(d,md,m['name'],[1040])[0][0],2.91709)

def test_unverified():
 m,d,md=data('Alexa Fluor 647'); assert not (d.spectrum_type=='EX_2P_ABS').any()
 assert np.isnan(action_curve(d,md,m['name'],[1300])[0][0])

def test_harmonic_limits():
 assert harmonic_band(380)==(380,390); assert harmonic_band(395)==(390,400)
 assert harmonic_band(800)==(790,800); assert harmonic_band(379.9) is None
 assert harmonic_only(760,['SHG'],False)['windows']==[('SHG',380,390)]
 assert harmonic_only(1140,['THG'],False)['windows']==[('THG',380,390)]

def test_optimizer_real_data():
 m,d,md=data('GCaMP6s'); n=m['name']; r=optimize(d,[n],current_mp=920,vary_mp=False,harmonics=(),metadata=md,brightness_aware=True)
 assert r['weighted_channels']; assert any(lo<=512<=hi for _,lo,hi in r['windows'])
 r=optimize(d,[n],current_mp=760,vary_mp=False,harmonics=('SHG',),metadata=md)
 assert ('SHG',380,390) in r['windows']

def test_4_channels():
 m,d,md=data('mCherry'); r=optimize(d,[m['name']],current_mp=1200,vary_mp=False,harmonics=('SHG','THG'),channel_count=4,metadata=md)
 assert len(r['windows'])<=4 and len(r['windows'])>=2
