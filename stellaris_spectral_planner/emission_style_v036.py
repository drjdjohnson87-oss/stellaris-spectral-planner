"""Compact, collision-aware signal labels above a single detector-header row."""
from html import escape
import re
import math
from harmonic_v034 import harmonic_band
from emission_style_v0351 import (ANCHORS, wavelength_color, rgba, emission_peak,
    channel_caption, channel_summary, make_emission_harmonic_figure as previous_figure)

LO, HI = 375, 800
BASE_WIDTH = 350  # Conservative native Plotly estimate; browser uses actual width.
CHANNEL_Y = 4
SIGNAL_Y = 27
ROW_STEP = 17


def short_name(name):
    s = re.sub(r'\s*\[(?:MPI|FPbase|estimated EM|previous reference)\]\s*$', '', str(name), flags=re.I).strip()
    return s if len(s)<=26 else s[:25]+'…'


def px(w, width):
    return (w-LO)/(HI-LO)*width


def text_width(s, channel=False):
    return max(29 if channel else 20, len(s)*6.5+(12 if channel else 8))


def channel_positions(windows, width=BASE_WIDTH):
    """All headers share one y level; displace horizontally only to avoid collisions."""
    items=[]
    for ch,lo,hi in sorted(windows,key=lambda w:(w[1]+w[2])/2):
        mid=(lo+hi)/2
        half=text_width(str(ch),True)/2
        items.append(dict(ch=ch,lo=lo,hi=hi,w=mid,half=half,center=px(mid,width)))
    right=0
    for a in items:
        a['placed']=max(a['center'],right+a['half'])
        right=a['placed']+a['half']+4
    right=width
    for a in reversed(items):
        a['placed']=min(a['placed'],right-a['half'])
        right=a['placed']-a['half']-4
    return items


def arrange_signals(signals,width=BASE_WIDTH):
    """Use one row when possible; with >=2 harmonics, put fluorophores above them."""
    rows=[]; out=[]
    harmonic_count=sum(s['kind']=='harmonic' for s in signals)
    for s in sorted(signals,key=lambda s:(s['kind']!='harmonic',s['w'])):
        half=text_width(s['plain'])/2
        center=px(s['w'],width)
        placed=max(half,min(width-half,center))
        interval=(placed-half,placed+half)
        start=0
        if s['kind']=='fluor' and harmonic_count>=2:
            start=1+max((x['row'] for x in out if x['kind']=='harmonic'),default=-1)
        row=start
        while row<len(rows) and any(interval[0]<b+4 and interval[1]>a-4 for a,b in rows[row]):
            row+=1
        while len(rows)<=row: rows.append([])
        rows[row].append(interval)
        out.append(dict(s,row=row,shift=placed-center))
    return out


def channel_annotations(windows,width=BASE_WIDTH):
    return [dict(name='channel_header',x=a['w'],y=1,xref='x',yref='paper',xanchor='center',yanchor='bottom',
                 yshift=CHANNEL_Y,xshift=a['placed']-a['center'],text=escape(str(a['ch'])),showarrow=False,
                 font=dict(size=10,color='#fff'),bgcolor='#536375',borderpad=3,
                 hovertext=f"{escape(str(a['ch']))}: {a['lo']:g}–{a['hi']:g} nm") for a in channel_positions(windows,width)]


def harmonic_signals(mp,dual=False):
    lines=[('THG',mp/3),('SHG',mp/2)]
    if dual:
        lines=[('THG · tunable',mp/3),('SHG · tunable',mp/2),('SHG · 1045',522.5)]
        if abs(mp/2-522.5)<1e-8: lines=[lines[0],('SHG · both',522.5)]
    return [dict(kind='harmonic',w=w,plain=f'{label} {w:.1f} nm',text=f'<b>{escape(label)}</b> {w:.1f} nm',color=wavelength_color(w)) for label,w in lines if LO<=w<=HI]


def signal_annotations(signals,width=BASE_WIDTH):
    arranged=arrange_signals(signals,width)
    annotations=[dict(name='live_harmonic_label' if a['kind']=='harmonic' else 'fluor_label',x=a['w'],y=1.001,xref='x',yref='paper',xanchor='center',yanchor='bottom',xshift=a['shift'],yshift=SIGNAL_Y+ROW_STEP*a['row'],text=a['text'],showarrow=False,font=dict(size=10,color=a['color']),hovertext=escape(a.get('full',a['plain']))) for a in arranged]
    margin=max(25,SIGNAL_Y+ROW_STEP*max((a['row'] for a in arranged),default=-1)+18)
    return annotations,margin


def harmonic_layers(mp,windows=(),dual=False,show_bands=True):
    signals=harmonic_signals(mp,dual); shapes=[]
    for h in signals:
        w=h['w']; color=h['color']; band=harmonic_band(w)
        if show_bands and band:
            shapes.append(dict(name='live_harmonic_band',type='rect',xref='x',yref='paper',x0=band[0],x1=band[1],y0=0,y1=1,fillcolor=rgba(color,.10),line=dict(width=0),layer='below'))
        shapes.append(dict(name='live_harmonic_line',type='line',xref='x',yref='paper',x0=w,x1=w,y0=0,y1=1,line=dict(color=color,width=2.2,dash='solid'),layer='above'))
    annotations,margin=signal_annotations(signals)
    return shapes,annotations,margin


def fluor_signals(fig,windows):
    out=[]
    for t in fig.data:
        if not str(t.name).endswith(' · EM'): continue
        peak=(t.meta or {}).get('peak_nm')
        if peak is None or not math.isfinite(float(peak)) or not LO<=peak<=HI: continue
        name=t.name[:-5]; display=short_name(name)
        matches=[(lo+hi)/2 for _,lo,hi in windows if lo<=peak<=hi]
        anchor=min(matches,key=lambda w:abs(w-peak)) if matches else peak
        out.append(dict(kind='fluor',w=anchor,plain=display,text=f'<b>{escape(display)}</b>',full=name,color=t.line.color or wavelength_color(peak)))
    return out


def relabel_figure(fig,windows,mp,fixed_on=False):
    """After absolute scaling, label only the curves actually retained."""
    signals=harmonic_signals(mp,fixed_on)+fluor_signals(fig,windows)
    annotations,top=signal_annotations(signals)
    other=[a for a in fig.layout.annotations if a.name not in ('channel_header','live_harmonic_label','fluor_label')]
    fig.layout.annotations=tuple(channel_annotations(windows))+tuple(annotations)+tuple(other)
    fig.update_layout(margin_t=top,height=max(340,300+top))
    return fig


def make_emission_harmonic_figure(spectra,names,mp_excitation_nm,tune_windows=None,show_harmonic_bands=True,fixed_on=False):
    windows=list(tune_windows or [])
    fig=previous_figure(spectra,names,mp_excitation_nm,windows,False,fixed_on)
    shapes,_,_=harmonic_layers(mp_excitation_nm,windows,fixed_on,show_harmonic_bands)
    fig.layout.shapes=tuple(fig.layout.shapes[:2*len(windows)])+tuple(shapes)
    fig.layout.annotations=()
    return relabel_figure(fig,windows,mp_excitation_nm,fixed_on)
