"""Independent Insight outputs. Comparisons are sequential, not a simultaneous-beam model."""
import numpy as np
import pandas as pd
from brightness_v033 import MODES, action_curve, scale, channel_metrics
from harmonic_v034 import harmonic_band, harmonic_only
from optimizer_v034 import optimize

TUNABLE = 'Tunable'
FIXED = 'Fixed 1045 nm'
FIXED_NM = 1045


def active_mp(source, tunable):
    if source not in (TUNABLE,FIXED): raise ValueError('Unknown laser output.')
    return FIXED_NM if source == FIXED else int(tunable)


def permitted_harmonics(source):
    return ['SHG'] if source == FIXED else ['SHG','THG']


def validate_lasers(config):
    source=config.get('laser_source',TUNABLE)
    tunable=config.get('tunable_mp',config['mp'])
    if type(tunable) is not int or not 680<=tunable<=1300: raise ValueError('Invalid tunable wavelength.')
    if source not in (TUNABLE,FIXED): raise ValueError('Invalid laser output.')
    if config['mp']!=active_mp(source,tunable): raise ValueError('Active and stored laser wavelengths disagree.')
    if type(config.get('compare_lasers',False)) is not bool: raise ValueError('Invalid laser comparison setting.')
    if any(h not in permitted_harmonics(source) for h in config['harmonics']): raise ValueError('Requested harmonic is not available on the selected output.')
    for key,beam in [('tunable_harmonics',TUNABLE),('fixed_harmonics',FIXED)]:
        if key in config and (not isinstance(config[key],list) or any(h not in permitted_harmonics(beam) for h in config[key])): raise ValueError('Invalid harmonic selection.')
    return config


def optimize_output(spectra,names,source,tunable,harmonics,vary_mp=True,**kwargs):
    if any(h not in permitted_harmonics(source) for h in harmonics): raise ValueError('Requested harmonic is not available on the selected output.')
    mp=active_mp(source,tunable)
    vary=bool(vary_mp and source==TUNABLE)
    if names:
        result=optimize(spectra,names,current_mp=mp,vary_mp=vary,harmonics=tuple(harmonics),**kwargs)
    else:
        result=harmonic_only(mp,harmonics,vary)
        if len(result['windows'])>kwargs.get('channel_count',4): raise ValueError('Enable enough channels for the requested harmonics.')
        result['allocate_fluorescence']=kwargs.get('allocate_fluorescence',True)
    result['laser_source']=source
    return result


def comparison(spectra,metadata,names,tunable,mode):
    """Independent molecular action or within-curve relative excitation, no power model."""
    rows=[]
    for n in names:
        if mode==MODES[3]:
            v=action_curve(spectra,metadata,n,[tunable,FIXED_NM])[0]
            units='GM'
        else:
            v=[scale(spectra,metadata,n,w,MODES[1]) for w in (tunable,FIXED_NM)]
            units='relative 2P'
        rows.append({'Fluorophore':n,f'Tunable {tunable} nm ({units})':v[0],f'Fixed 1045 nm ({units})':v[1]})
    return pd.DataFrame(rows)


def harmonic_comparison(tunable,windows):
    rows=[]
    for beam,mp in [(TUNABLE,tunable),(FIXED,FIXED_NM)]:
        for h,div in [('SHG',2),('THG',3)]:
            w=mp/div; band=harmonic_band(w)
            rows.append({'Output':beam,'Signal':h,'Wavelength (nm)':round(w,2),'Suggested band (nm)':f'{band[0]}–{band[1]}' if band else 'Outside range','Active channels':', '.join(ch for ch,lo,hi in windows if lo<=w<=hi) or 'None'})
    return pd.DataFrame(rows)


def alternate_marker(fig,source,tunable):
    other=FIXED_NM if source==TUNABLE else tunable
    # Both beams at the same wavelength: one marker is sufficient.
    if other==active_mp(source,tunable): return fig
    label='Fixed 1045' if source==TUNABLE else f'Tunable {tunable}'
    fig.add_vline(x=other,line_dash='dot',line_width=2,line_color='#64748b',annotation_text=label,annotation_position='top left')
    lo,hi=fig.layout.xaxis.range or (680,1300)
    fig.update_xaxes(range=[min(lo,other-15),max(hi,other+15)])
    return fig
