import numpy as np
import pandas as pd
from emission_style import make_emission_harmonic_figure, wavelength_color, channel_caption, channel_summary


def sample():
    return pd.concat([pd.DataFrame({'name':n,'spectrum_type':'EM','wavelength_nm':np.arange(380,801),'value_norm':np.exp(-.5*((np.arange(380,801)-p)/20)**2)}) for n,p in [('EGFP',509),('mCherry',610),('GFP2',512)]],ignore_index=True)


def test_colours_stable_and_data_unchanged():
    s=sample(); f=make_emission_harmonic_figure(s,['mCherry','EGFP'],1200)
    g=make_emission_harmonic_figure(s,['EGFP'],1200)
    assert f.data[1].line.color==g.data[0].line.color==wavelength_color(509)
    assert np.array_equal(f.data[1].y,s[s.name=='EGFP'].value_norm)
    assert f.data[0].line.color==wavelength_color(610)
    assert f.layout.xaxis.range==(375,800)


def test_harmonics_and_channels():
    f=make_emission_harmonic_figure(sample(),['EGFP'],1200,[('Ch 1',395,405),('Ch 3',405,415),('Ch 4',480,550)])
    lines=[x for x in f.layout.shapes if x.type=='line']
    assert [(x.x0,x.line.color,x.line.dash) for x in lines]==[(400,wavelength_color(400),'solid'),(600,wavelength_color(600),'solid')]
    assert all(x.line.width==0 for x in f.layout.shapes if x.type=='rect')
    labels=[a for a in f.layout.annotations if a.text.startswith('Ch')]
    assert [a.text for a in labels]==['Ch 1','Ch 3','Ch 4']
    assert labels[0].yshift!=labels[1].yshift
    assert len(f.data)==1


def test_visibility_and_empty():
    f=make_emission_harmonic_figure(sample(),[],920,[],False)
    assert len(f.data)==0
    assert len(f.layout.shapes)==1 and f.layout.shapes[0].x0==460
    assert not any('THG' in a.text for a in f.layout.annotations)


def test_nearby_peaks_distinct():
    f=make_emission_harmonic_figure(sample(),['EGFP','GFP2'],1200)
    assert f.data[0].line.dash!=f.data[1].line.dash


def test_channel_summary():
    html=channel_summary([('Ch 3',510,520)],{'Ch 3':'<test>'})
    assert 'Ch 3 · &lt;test&gt;' in html and '510–520 nm' in html and 'Ch 1' not in html
    assert 'Off' in channel_caption(1,510,520,False)
    assert channel_summary([])==''
