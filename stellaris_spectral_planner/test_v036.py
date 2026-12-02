import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from mpi_db import reference
from emission_style_v036 import make_emission_harmonic_figure,harmonic_layers
from live_spectra import live_payload,accept_event
from brightness_v033 import MODES,scale_status
from experiment_report_v036 import report

def data(n):
    m,d=reference(n); d['name']=m['name'];return m['name'],d,pd.DataFrame([m])

def test_layers():
    windows=[('Ch 1',395,405),('Ch 2',518,528),('Ch 3',595,605)]
    s,a,margin=harmonic_layers(1200,windows,True,True)
    assert len(s)==6 and len(a)==3 and all(x['y']>1 for x in a)
    assert any('400.0 nm' in x['text'] for x in a)
    assert min(x['yshift'] for x in a)>=21
    s,a,_=harmonic_layers(1045,[],True,True)
    assert sum('522.5 nm' in x['text'] for x in a)==1
    assert any('both' in x['text'] for x in a)
    s,a,_=harmonic_layers(760,[],False,True)
    assert any(x['x0']==380 and x['x1']==390 for x in s)

def test_payload_and_report():
    n,d,m=data('GCaMP6s')
    windows=[('Ch 1',455,465),('Ch 2',500,540)]
    em=make_emission_harmonic_figure(d,[n],920,windows,True,False)
    ex=go.Figure(go.Scatter(x=[680,1300],y=[0,1]));ex.add_vline(x=920,annotation_text='MP 920')
    p=live_payload(d,m,[n],[n],ex,em,windows,windows,920,True,False,False,True,True,['SHG'])
    f=p['labels'][0]
    assert f['gm'][920-680]==scale_status(d,m,n,920,MODES[3])[0]
    assert f['gm'][1200-680] is None
    assert f['relative'][920-680]>0.1 and f['target']
    assert len(f['relative'])==621 and len(f['em_x'])==len(f['em_density'])
    assert len(em.layout.shapes)==2*len(windows)+2
    assert any(a.name=='live_harmonic_label' for a in em.layout.annotations)
    json.dumps(p,allow_nan=False)
    c={'mp':920,'tunable_mp':920,'laser_source':'Tunable','harmonics':['SHG'],'names':[n], 'windows':[{'lo':455,'hi':465,'visible':True}]*4}
    h=report(c,[n],[n],m,[],[ex,em],pd.DataFrame(),MODES[0]);assert 'v0.36' in h and 'Stephan Junek' in h

def test_state():
    e={'epoch':2,'token':'1','mp':1170}
    assert accept_event(e,2,None)==('1',1170)
    assert accept_event(e,2,'1') is None
    assert accept_event(e,3,None) is None
    for w in [None,True,679,1301,920.5,'920']:
        assert accept_event({**e,'mp':w},2,None) is None

def test_background_and_empty():
    n,d,m=data('GCaMP6s'); ex=go.Figure();em=make_emission_harmonic_figure(d,[n],1200)
    p=live_payload(d,m,[n],[],ex,em,[],[],1200,True,True,False,True,True,['THG'])
    assert not p['labels'][0]['target']
    p=live_payload(d,m,[],[],ex,em,[],[],1200,True,True,False,True,True,['THG'])
    assert not p['labels']
