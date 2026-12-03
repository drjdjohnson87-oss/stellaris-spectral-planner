import json
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
from mpi_db import reference
from emission_style_v036 import make_emission_harmonic_figure,relabel_figure,channel_annotations
from live_spectra import live_payload
from brightness_v033 import MODES,apply_emission_scale

def test_two_signals():
    m,d=reference('tdTomato'); n=m['name']; d['name']=n
    w=[('Ch 1',521,531),('Ch 2',550,695)]
    f=make_emission_harmonic_figure(d,[n],1052,w)
    a=list(f.layout.annotations)
    assert len(set(x.yshift for x in a if x.name=='channel_header'))==1
    sig=[x for x in a if x.name in ('live_harmonic_label','fluor_label')]
    assert len(sig)==2 and len(set(x.yshift for x in sig))==1
    assert all(x.yshift>max(c.yshift for c in a if c.name=='channel_header') for x in sig)
    assert '[MPI]' not in next(x.text for x in sig if x.name=='fluor_label')
    apply_emission_scale(f,d,[n],MODES[3],{n:float('nan')});relabel_figure(f,w,1052)
    assert not any(x.name=='fluor_label' for x in f.layout.annotations)

def test_three_signals():
    m,d=reference('tdTomato');n=m['name'];d['name']=n
    w=[('Ch 1',395,405),('Ch 2',595,605),('Ch 3',550,595)]
    f=make_emission_harmonic_figure(d,[n],1200,w)
    a=list(f.layout.annotations);h=[x.yshift for x in a if x.name=='live_harmonic_label'];assert len(h)==2 and len(set(h))==1
    assert all(x.yshift>h[0] for x in a if x.name=='fluor_label')
    assert len(set(x.yshift for x in a if x.name=='channel_header'))==1

def test_adjacent_headers():
    a=channel_annotations([('Ch 1',500,510),('Ch 2',510,520),('Ch 3',520,530),('Ch 4',530,540)])
    assert len(set(x['yshift'] for x in a))==1
    p=[(x['x']-375)/425*350+x['xshift'] for x in a]
    assert all(b-a>=35 for a,b in zip(p,p[1:]))

