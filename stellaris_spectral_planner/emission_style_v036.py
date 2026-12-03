"""Same spectral colours as v0.35.1; dedicated harmonic labels above the axes."""
from html import escape
from harmonic_v034 import harmonic_band
from emission_style_v0351 import (ANCHORS, wavelength_color, rgba, emission_peak,
    channel_caption, channel_summary, make_emission_harmonic_figure as previous_figure)


def harmonic_layers(mp, windows=(), dual=False, show_bands=True):
    """Return Plotly shapes/annotations for in-range harmonic lines and guides."""
    lines=[('THG',mp/3),('SHG',mp/2)]
    if dual:
        lines=[('THG · tunable',mp/3),('SHG · tunable',mp/2),('SHG · 1045',522.5)]
        if abs(mp/2-522.5)<1e-8: lines=[lines[0],('SHG · both',522.5)]
    # Match the channel label lane arrangement in the existing plotting module.
    channel_lanes=[]
    for _,lo,hi in sorted(windows,key=lambda w:(w[1]+w[2])/2):
        mid=(lo+hi)/2
        i=next((i for i,last in enumerate(channel_lanes) if mid-last>=76),len(channel_lanes))
        if i==len(channel_lanes): channel_lanes.append(mid)
        else: channel_lanes[i]=mid
    shapes=[]; annotations=[]; lanes=[]
    for label,w in sorted(lines,key=lambda h:h[1]):
        if not 375<=w<=800: continue
        color=wavelength_color(w); band=harmonic_band(w)
        if show_bands and band:
            shapes.append(dict(name='live_harmonic_band',type='rect',xref='x',yref='paper',x0=band[0],x1=band[1],y0=0,y1=1,fillcolor=rgba(color,.10),line=dict(width=0),layer='below'))
        shapes.append(dict(name='live_harmonic_line',type='line',xref='x',yref='paper',x0=w,x1=w,y0=0,y1=1,line=dict(color=color,width=2.2,dash='solid'),layer='above'))
        lane=next((i for i,last in enumerate(lanes) if w-last>=145),len(lanes))
        if lane==len(lanes): lanes.append(w)
        else: lanes[lane]=w
        annotations.append(dict(name='live_harmonic_label',x=w,y=1.025,xref='x',yref='paper',xanchor='left' if w<445 else 'right' if w>720 else 'center',yanchor='bottom',yshift=21*len(channel_lanes)+22*lane,text=f'<b>{escape(label)}</b> {w:.1f} nm',showarrow=False,font=dict(size=10,color=color)))
    return shapes,annotations,max(28,19*len(channel_lanes)+20*len(lanes)+10)


def fluor_labels(spectra, names):
    annotations=[]
    lanes=[]
    for name in names:
        peak=emission_peak(spectra, name)
        if peak is None or not 375 <= peak <= 800:
            continue
        color=wavelength_color(peak)
        lane=next((i for i,last in enumerate(lanes) if abs(peak-last)>=45), len(lanes))
        if lane==len(lanes):
            lanes.append(peak)
        else:
            lanes[lane]=peak
        annotations.append(dict(name='fluor_label', x=peak, y=1.025, xref='x', yref='paper',
            xanchor='center', yanchor='bottom', yshift=18*lane, showarrow=False,
            text=f'<b>{escape(name)}</b>', font=dict(size=10, color=color)))
    return annotations, 18*max(0, len(lanes)-1)


def make_emission_harmonic_figure(spectra,names,mp_excitation_nm,tune_windows=None,show_harmonic_bands=True,fixed_on=False):
    windows=list(tune_windows or [])
    # The old figure's first two shapes per channel are the band and header;
    # the first annotation per channel is its existing channel label.
    fig=previous_figure(spectra,names,mp_excitation_nm,windows,False,fixed_on)
    shapes,annotations,margin=harmonic_layers(mp_excitation_nm,windows,fixed_on,show_harmonic_bands)
    f_annotations, f_margin = fluor_labels(spectra, names)
    fig.layout.shapes=tuple(fig.layout.shapes[:2*len(windows)])+tuple(shapes)
    fig.layout.annotations=tuple(fig.layout.annotations[:len(windows)])+tuple(annotations)+tuple(f_annotations)
    top=max(margin, 30+f_margin)
    fig.update_layout(margin_t=top,height=max(350,320+top))
    return fig
