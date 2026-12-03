from __future__ import annotations

import json
import pandas as pd
import streamlit as st
from laser_v0351 import TUNABLE, FIXED, DUAL, FIXED_NM, FIXED_SHG, source_for, active_mp, permitted_harmonics, validate_lasers, optimize_output, comparison, harmonic_comparison, alternate_marker, dual_scale_status, dual_issues
from mpi_db import names as mpi_names, aliases as mpi_aliases, resolve as mpi_resolve, reference as mpi_reference, badge as mpi_badge, LEGACY
from harmonic_v034 import harmonic_only, harmonic_band
from brightness_v033 import MODES, scale, channel_metrics, scale_status, apply_emission_scale, reference_action_estimate, coverage, action_curve, action_coverage, absolute_rows
from curated_v032 import NAMES as CURATED_2P, key as curated_key, reference as curated_reference, merge_reference, GCAMP, QY
from experiment_report_v036 import report
from brightness_v033 import validate_shared_config
import numpy as np
from library_v029 import (INDICATOR_FALLBACKS, MEASURED, MODEL_NAMES, QUICK_NAMES, PRESETS, PRESET_GROUPS, configuration_issues, external_spectrum,
                     model_spectrum, numeric_pairs, preset_config, validate_config)
from temporal import render as render_temporal

from core import harmonic_wavelengths, overlap_table, classify_overlap
from fpbase_adapter import fetch_fluorophore, list_fluorophore_names
from plotting import make_excitation_figure
from emission_style_v036 import make_emission_harmonic_figure, channel_caption, channel_summary, relabel_figure
from live_spectra import live_payload, live_component, accept_event
from session_store_v032 import (init_store, read_fluorophores, read_spectra,
                   upsert_fluorophore, delete_fluorophore, import_custom_long_csv)

st.set_page_config(page_title='STELLARIS Spectral Planner', page_icon='🔬', layout='wide')
st.markdown('''<style>
.block-container {padding-top:0.45rem;padding-bottom:0.35rem;max-width:1550px;}
div[data-testid="stVerticalBlock"] {gap:0.18rem;}
h1 {margin-bottom:0.04rem;}
[data-testid="stCaptionContainer"] p {margin-bottom:0.05rem;}
.compact-note {font-size:0.78rem; color:rgba(49,51,63,0.75); line-height:1.18; margin-top:0.08rem; margin-bottom:0.04rem;}
.compact-note b {color:rgba(49,51,63,0.9);}
</style>''', unsafe_allow_html=True)
init_store()
st.title('STELLARIS DIVE Spectral Planner')
st.caption('Full 1P/2P spectra with SHG, THG and 4Tune detection bands. MPI and FPbase spectral references load automatically.')
mode_ui = st.sidebar.radio('User mode', ['Standard','Advanced'], horizontal=True, key='user_mode')
advanced = mode_ui == 'Advanced'
st.sidebar.caption('Standard: plan and optimize. Advanced: TauSense and custom spectra.')

@st.cache_data(ttl=86400, show_spinner=False)
def catalogue():
    return list_fluorophore_names()

@st.cache_data(ttl=86400, show_spinner=False)
def remote_spectra(name):
    return fetch_fluorophore(name)

NONE = '— None —'
FPBASE_SUFFIX = ' [FPbase]'


def compact_meta_html(labels, gm_text='', source_text=''):
    parts=[]
    if labels:
        parts.append('<b>'+' · '.join(labels)+'</b>')
    if gm_text:
        parts.append(gm_text)
    if source_text:
        parts.append(source_text)
    return '<div class="compact-note">' + ' | '.join(parts) + '</div>'

def ensure_local(name):
    aliases = st.session_state.setdefault('fp_aliases', {})
    if name.endswith(FPBASE_SUFFIX):
        requested=name[:-len(FPBASE_SUFFIX)]
        if name not in read_spectra()['name'].astype(str).values:
            meta, curves=remote_spectra(requested)
            if curves.empty: raise ValueError('No usable FPbase spectrum.')
            upsert_fluorophore({**meta,'name':name},curves)
        aliases[name]=name
        return name
    previous = name.endswith(LEGACY)
    requested = name[:-len(LEGACY)] if previous else name
    mpi = None if previous else mpi_resolve(requested)
    if mpi:
        if mpi not in read_spectra()['name'].astype(str).values:
            meta, curves = mpi_reference(mpi)
            upsert_fluorophore(meta, curves)
        aliases[name] = mpi
        return mpi
    curated = curated_key(requested)
    if curated:
        ref_meta, ref_curves = curated_reference(curated)
        canonical = ref_meta['name']
        local = read_spectra()
        entry = local[local.name == canonical]
        # Prefer the built-in reference for standard catalogue names, including
        # old estimated GCaMP selections. A separately named custom entry stays private.
        cached_ex = entry[entry.spectrum_type == 'EX_2P']
        valid_cache = not cached_ex.empty and (entry.spectrum_type == 'EX_2P_ABS').any()
        if curated in GCAMP:
            # Repair legacy or re-imported GCaMP data lacking action metadata.
            valid_cache = (valid_cache and {'quantity','units'} <= set(cached_ex.columns)
                           and (cached_ex.quantity == 'action_cross_section').all()
                           and (cached_ex.units == 'GM').all()
                           and (entry.spectrum_type == 'EM').any())
        if valid_cache:
            aliases[name] = canonical
            return canonical
        remote = None
        if curated not in GCAMP:
            lookup = next((n for n in st.session_state.get('fp_catalogue', []) if curated_key(n) == curated), curated)
            try:
                remote = remote_spectra(lookup)
            except Exception:
                # Retain previously cached relative/EM data during migration if possible.
                cached_meta=read_fluorophores()
                old_meta=cached_meta[cached_meta.name==canonical]
                if not entry.empty and not old_meta.empty:
                    remote=(old_meta.iloc[0].to_dict(),entry[entry.spectrum_type!='EX_2P_ABS'].copy())
        meta, curves = merge_reference(curated, remote)
        upsert_fluorophore(meta, curves)
        aliases[name] = meta['name']
        return meta['name']
    canonical = aliases.get(name, name)
    local = read_spectra()
    if canonical in local['name'].astype(str).values:
        return canonical
    if name in MEASURED:
        meta, curves = external_spectrum(name)
    elif name in MODEL_NAMES:
        meta, curves = model_spectrum(name)
    else:
        lookup = next((n for n in st.session_state.get('fp_catalogue', []) if n.casefold() == name.casefold()), name)
        fallback = INDICATOR_FALLBACKS.get(name.casefold())
        try:
            meta, curves = remote_spectra(lookup)
        except Exception as exc:
            msg = str(exc).casefold()
            if not fallback or not any(token in msg for token in ('not found', 'no spectral state', 'no usable spectral')):
                raise
            meta, curves = model_spectrum(fallback)
        if curves.empty and fallback:
            meta, curves = model_spectrum(fallback)
    if curves.empty:
        raise ValueError('FPbase returned no usable spectral curves.')
    upsert_fluorophore(meta, curves)
    aliases[name] = meta['name']
    return meta['name']

# Restore presets and configurations before any affected widgets exist.
config = st.session_state.pop('pending_config', None)
if config:
    st.session_state.pop('pending_plan', None)
    st.session_state.pop('last_plan', None)
    st.session_state['mp_nm'] = config.get('tunable_mp',config['mp'])
    st.session_state['laser_source'] = config.get('laser_source',TUNABLE)
    st.session_state['tunable_enabled'] = st.session_state['laser_source'] != FIXED
    st.session_state['fixed_enabled'] = st.session_state['laser_source'] != TUNABLE
    st.session_state['compare_lasers'] = config.get('compare_lasers',False)
    st.session_state['dual_harmonics_saved'] = config.get('dual_harmonics',config['harmonics'] if st.session_state['laser_source']==DUAL else ['SHG','THG'])
    st.session_state['tunable_harmonics_saved'] = config.get('tunable_harmonics',config['harmonics'] if st.session_state['laser_source']==TUNABLE else ['SHG','THG'])
    st.session_state['fixed_harmonics_saved'] = config.get('fixed_harmonics',config['harmonics'] if st.session_state['laser_source']==FIXED else ['SHG'])
    st.session_state['show_tune'] = config.get('show_tune',True)
    for i in range(1,5):
        st.session_state[f'fluor_slot_{i}'] = config['names'][i-1] if i<=len(config['names']) else NONE
        w = config['windows'][i-1]
        st.session_state[f'tune_center_{i}'] = (w['lo']+w['hi'])//2
        st.session_state[f'tune_width_{i}'] = w['hi']-w['lo']
        st.session_state[f'tune_visible_{i}'] = w['visible']
    st.session_state['config_note'] = config.get('note','').replace('GCaMP fallback is estimated EM only', 'GCaMP uses a calcium-bound, digitized reference')
    st.session_state['allow_models'] = False
    st.session_state['background_names'] = config.get('background', [])
    st.session_state['signal_mode_saved'] = config.get('signal_mode', MODES[0])
    st.session_state['signal_inputs'] = config.get('signal_inputs', {})
    st.session_state['signal_line_saved'] = config.get('signal_line', 488)
    st.session_state['optimization_basis'] = config.get('optimization_basis','Brightness-aware (GM where covered)')

region_col, preset_col, load_col, clear_col = st.columns([1.5,3,1,0.8], vertical_alignment='bottom')
region = region_col.selectbox('Tissue / application', list(PRESET_GROUPS), key='preset_region')
preset_options = ['Choose a preset…'] + PRESET_GROUPS[region]
if st.session_state.get('preset_choice') not in preset_options:
    st.session_state['preset_choice'] = preset_options[0]
preset = preset_col.selectbox('Experiment preset', preset_options, key='preset_choice')
if load_col.button('Load preset', disabled=preset not in PRESETS, use_container_width=True):
    st.session_state['pending_config'] = preset_config(preset)
    st.rerun()
if clear_col.button('Clear', use_container_width=True, help='Clear fluorophores and active channels.'):
    beam=st.session_state.get('laser_source',TUNABLE)
    stored_mp=int(st.session_state.get('mp_nm',1040))
    st.session_state['pending_config'] = {'mp':active_mp(beam,stored_mp),'laser_source':beam,'tunable_mp':stored_mp,'compare_lasers':bool(st.session_state.get('compare_lasers',False)), 'names':[], 'harmonics':[], 'tunable_harmonics':[], 'fixed_harmonics':[], 'dual_harmonics':[], 'windows':[{'lo':c-5,'hi':c+5,'visible':False} for c in [450,520,590,665]]}
    st.rerun()
if st.session_state.get('config_note'):
    st.caption(st.session_state['config_note'])

# Apply optimization results before creating widgets.
plan = st.session_state.pop('pending_plan', None)
if plan:
    if plan.get('laser_source',TUNABLE)!=FIXED:
        st.session_state['mp_nm'] = plan['mp']
    active = list(range(1,5)) if plan.get('allocate_fluorescence',False) else [i for i in range(1,5) if st.session_state.get(f'tune_visible_{i}',True)]
    for i, (_,lo,hi) in zip(active, plan['windows']):
        st.session_state[f'tune_center_{i}'] = (lo+hi)//2
        st.session_state[f'tune_width_{i}'] = hi-lo
        st.session_state[f'tune_visible_{i}'] = True
    if plan.get('allocate_fluorescence',False):
        for i in active[len(plan['windows']):]:
            st.session_state[f'tune_visible_{i}'] = False
    st.session_state['show_tune'] = True

# Canonical wavelength is separate from all widget keys. Presets and optimizer
# results invalidate old browser commits rather than being overwritten by them.
st.session_state.setdefault('mp_nm',1040)
if config or plan:
    st.session_state['live_epoch']=st.session_state.get('live_epoch',0)+1
    st.session_state.pop('live_token',None)
epoch=st.session_state.setdefault('live_epoch',0)
use_live = st.sidebar.checkbox('Live spectral dragging',True,key='use_live_spectra',help='Browser-side plot preview. Turn off to use native Streamlit controls if your browser blocks embedded components.')
if st.session_state.get('last_live_mode') != use_live:
    epoch+=1
    st.session_state['live_epoch']=epoch
    st.session_state['last_live_mode']=use_live
    st.session_state.pop('live_token',None)
if use_live:
    accepted=accept_event(st.session_state.get(f'live_spectra_{epoch}'),epoch,st.session_state.get('live_token'))
    if accepted:
        st.session_state['live_token'],st.session_state['mp_nm']=accepted
old_source=st.session_state.get('laser_source',TUNABLE)
st.session_state.setdefault('tunable_enabled',old_source!=FIXED)
st.session_state.setdefault('fixed_enabled',old_source!=TUNABLE)
def keep_one_output(other):
    if not (st.session_state['tunable_enabled'] or st.session_state['fixed_enabled']):
        st.session_state[other]=True
st.markdown('##### MP excitation')
a,b,c=st.columns([1.2,1.2,1.6])
tunable_on = a.checkbox('Tunable MP laser',key='tunable_enabled',on_change=keep_one_output,args=('fixed_enabled',))
fixed_on = b.checkbox('Fixed 1045 nm laser',key='fixed_enabled',on_change=keep_one_output,args=('tunable_enabled',))
compare_lasers = c.checkbox('Compare both outputs',key='compare_lasers',help='Show individual beam contributions, even if an output is disabled.')
laser_source=source_for(tunable_on,fixed_on)
st.session_state['laser_source']=laser_source
dual=laser_source==DUAL
native_wavelength=st.container()
if not use_live:
    def sync_wave(key):
        st.session_state['mp_nm']=int(st.session_state[key])
    # The canonical value is updated by callbacks before widgets are created.
    for key in ('mp_slider_native','mp_exact_native'):
        if st.session_state.get(key)!=st.session_state['mp_nm']:
            st.session_state[key]=int(st.session_state['mp_nm'])
    with native_wavelength:
        w,n=st.columns([5,1],vertical_alignment='bottom')
        w.slider('Tunable MP wavelength (nm)',680,1300,step=1,key='mp_slider_native',disabled=not tunable_on and not compare_lasers,on_change=sync_wave,args=('mp_slider_native',))
        n.number_input('Exact nm',680,1300,step=1,key='mp_exact_native',disabled=not tunable_on and not compare_lasers,on_change=sync_wave,args=('mp_exact_native',))
tunable_mp=int(st.session_state['mp_nm'])
mp_excitation=active_mp(laser_source,tunable_mp)
if dual: st.caption('Both outputs active · fixed SHG 522.5 nm · fixed THG outside 4Tune. Confirm useful tunable wavelengths near the beam-merger stopband in LAS X.')
if laser_source==FIXED: st.caption('Fixed 1045 nm active · THG 348.3 nm is outside 4Tune.')
shg_nm,thg_nm=harmonic_wavelengths(mp_excitation)
shg_round,thg_round=int(shg_nm+.5),int(thg_nm+.5)
st.sidebar.subheader('Optional 1P markers')
one_p_lines = st.sidebar.multiselect('Laser lines', [375,405,473,488,552,561,594,633,640], default=[405,488,561])
show_1p = st.sidebar.checkbox('Show 1P excitation', True)
show_2p = st.sidebar.checkbox('Show measured 2P excitation', True)
show_harmonic_bands = st.sidebar.checkbox('Show 10 nm SHG/THG bands', True)

# Compact centre slider plus width selector; callbacks clamp centre before rerun.
def width_changed(i):
    width = st.session_state[f'tune_width_{i}']
    key = f'tune_center_{i}'
    st.session_state[key] = max(380+width//2, min(800-(width-width//2), st.session_state[key]))

def reset_widths():
    for i in range(1,5):
        st.session_state[f'tune_width_{i}'] = 10
        width_changed(i)

st.sidebar.subheader('4Tune windows')
show_4tune = st.sidebar.checkbox('Show 4Tune bands on graph', True, key='show_tune')
tune_windows = []
active_windows = []
for i, default in enumerate([450,520,590,665],1):
    ck,wk = f'tune_center_{i}',f'tune_width_{i}'
    st.session_state.setdefault(ck,default)
    st.session_state.setdefault(wk,10)
    width_changed(i)
    with st.sidebar.container():
        a,b = st.columns([1,1])
        visible = a.checkbox(f'Ch {i}',True,key=f'tune_visible_{i}')
        width = b.selectbox(f'Ch {i} width (nm)',list(range(10,421)),key=wk,label_visibility='collapsed',on_change=width_changed,args=(i,))
        if width == 420:
            center = 590
            st.caption('Full detector range')
        else:
            center = st.slider(f'Ch {i} centre (nm)',380+width//2,800-(width-width//2),key=ck,label_visibility='collapsed')
        lo,hi = center-width//2,center+(width-width//2)
        st.markdown(channel_caption(i,lo,hi,visible),unsafe_allow_html=True)
        if visible:
            active_windows.append((f'Ch {i}',lo,hi))
            if show_4tune:
                tune_windows.append((f'Ch {i}',lo,hi))
st.sidebar.button('Reset all to 10 nm',on_click=reset_widths,use_container_width=True)

fc,rc = st.columns([4,1])
fc.markdown('#### Fluorophores')
if rc.button('Refresh catalogue'):
    catalogue.clear()
    remote_spectra.clear()
    cached_meta, cached_spec = read_fluorophores(), read_spectra()
    for n in cached_meta.name.astype(str):
        if curated_key(n) and not ((cached_spec.name == n) & (cached_spec.spectrum_type == 'EM')).any():
            delete_fluorophore(n)
try:
    st.session_state['fp_catalogue'] = catalogue()
except Exception as e:
    st.warning(f'FPbase catalogue unavailable: {e}. Local spectra remain available.')
fluor = read_fluorophores()
local_names = fluor['name'].dropna().astype(str).unique().tolist()
catalogue_names = set(st.session_state.get('fp_catalogue', []))
base_names = {n for n in (set(local_names) | catalogue_names | set(MEASURED) | set(MODEL_NAMES)) if not curated_key(n)} | set(CURATED_2P)
# Keep commonly requested names available for on-demand alias lookup.
known_lower = {n.casefold() for n in base_names}
base_names |= {n for n in QUICK_NAMES if n.casefold() not in known_lower}
base_names.update(mpi_names())
base_names.update(mpi_aliases())
base_names.update(n+FPBASE_SUFFIX for n in catalogue_names if mpi_resolve(n))
base_names.update(n+LEGACY for n in CURATED_2P if mpi_resolve(n))
# Preserve names from shared configurations even when not in the current catalogue.
if config:
    base_names.update(curated_key(n) or n for n in config['names'])
for i in range(1,5):
    old = st.session_state.get(f'fluor_slot_{i}', NONE)
    if old != NONE: base_names.add(curated_key(old) or old)
    if curated_key(old) and curated_key(old) != old: st.session_state[f'fluor_slot_{i}'] = curated_key(old)
options = [NONE] + sorted(base_names,key=str.lower)
deleted = st.session_state.pop('deleted_fluor', None)
if deleted:
    for i in range(1,5):
        key = f'fluor_slot_{i}'
        value = st.session_state.get(key)
        if value == deleted or st.session_state.get('fp_aliases', {}).get(value) == deleted:
            st.session_state[key] = NONE
pending = st.session_state.pop('pending_fluor', None)
if pending:
    for i in range(1,5):
        if st.session_state.get(f'fluor_slot_{i}', NONE) == NONE:
            st.session_state[f'fluor_slot_{i}'] = curated_key(pending) or pending
            break
selected = []
failed_imports = []
for i, col in enumerate(st.columns(4),1):
    key = f'fluor_slot_{i}'
    if st.session_state.get(key) not in options:
        st.session_state[key] = NONE
    with col:
        value = st.selectbox(f'Fluorophore {i}', options, key=key, format_func=lambda n: n + (mpi_badge(n) if mpi_resolve(n) else ' · GM' if curated_key(n) in GCAMP else ' · GM est.' if curated_key(n) in QY else ' · 2P ref.' if curated_key(n) else ''))
        if value == NONE:
            continue
        try:
            with st.spinner(f'Loading {value}…'):
                canonical = ensure_local(value)
            spectra = read_spectra()
            types = spectra.loc[spectra['name'] == canonical,'spectrum_type'].astype(str)
            labels = []
            if types.isin(['EX_1P','AB_1P']).any(): labels.append('1P')
            if (types == 'EX_2P').any(): labels.append('2P')
            if (types == 'EM').any(): labels.append('EM')
            ac = action_coverage(spectra, read_fluorophores(), canonical)
            gm_text = ''
            if ac:
                v,_ = action_curve(spectra, read_fluorophores(), canonical, [mp_excitation])
                gm_text = (f'{v[0]:.3g} GM @ {mp_excitation} nm' if np.isfinite(v[0]) else f'GM ? @ {mp_excitation} nm') + f' · {ac[0]:g}–{ac[1]:g} nm'
                if dual:
                    fv,_ = action_curve(spectra, read_fluorophores(), canonical, [FIXED_NM])
                    gm_text += (' · ' + (f'{fv[0]:.3g} GM @ 1045' if np.isfinite(fv[0]) else 'GM ? @ 1045'))
            source_text = ''
            if mpi_resolve(value):
                source_text = 'MPI'
            elif curated_key(value):
                source_text = 'Digitized +Ca' if curated_key(value) in GCAMP else '2P ref.'
                if not (types == 'EM').any():
                    st.warning('No emission spectrum available; retry after FPbase is available or import EM data.')
            elif canonical in MODEL_NAMES:
                source_text = 'Estimated EM only'
            elif canonical in MEASURED:
                source_text = 'PhotochemCAD'
            st.markdown(compact_meta_html(labels if labels else ['No spectra'], gm_text, source_text), unsafe_allow_html=True)
            if canonical not in selected: selected.append(canonical)
        except Exception as e:
            failed_imports.append(value)
            st.error(f'{value}: {e}')
spectra = read_spectra()
# Visual order differs from calculation order: background and optimizer inputs
# must be known before drawing the live beam map.
mode_area=st.container()
plot_area=st.container()
previous_background = [st.session_state.get('fp_aliases', {}).get(n, n) for n in st.session_state.get('background_names', [])]
previous_background = [next((sel for sel in selected if curated_key(n) and curated_key(sel)==curated_key(n)),n) for n in previous_background]
background = [n for n in selected if n in previous_background]
st.session_state['background_widget'] = background
# callback runs before widgets; persist user choice separately.
def background_changed():
    st.session_state['background_names'] = list(st.session_state['background_widget'])
targets = [n for n in selected if n not in background]
if not selected:
    st.caption('No fluorophores selected; harmonic-only planning is available.')
md_current=read_fluorophores()
model_selected = [n for n in selected if n in MODEL_NAMES or md_current.loc[md_current.name==n,'source'].astype(str).str.contains('estimated',case=False).any()]
if model_selected:
    st.warning('Estimated emission envelopes are illustrative only, not measured or digitized. No excitation or lifetime data are inferred.')
    allow_models = st.checkbox('Allow estimated curves in spectral optimization', key='allow_models')
else:
    allow_models = True
with st.expander('Spectral sources and coverage', expanded=False):
    metadata = read_fluorophores()
    rows = []
    for n in selected:
        md = metadata[metadata['name']==n]
        src = str(md.iloc[0]['source']) if not md.empty else 'Unknown'
        for kind,g in spectra[spectra['name']==n].groupby('spectrum_type'):
            rows.append({'Fluorophore':n,'Spectrum':kind,'Coverage (nm)':f'{g.wavelength_nm.min():g}–{g.wavelength_nm.max():g}','Quantity':str(g['quantity'].iloc[0]) if 'quantity' in g and pd.notna(g['quantity'].iloc[0]) else 'relative','Units':str(g['units'].iloc[0]) if 'units' in g and pd.notna(g['units'].iloc[0]) else 'relative','Source':str(g['source'].iloc[0]) if 'source' in g and pd.notna(g['source'].iloc[0]) else src})
    if rows: st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
    else: st.caption('Select a fluorophore to inspect its data source.')

# One display selector, also controls the optimizer basis.
# Map older saved modes to normalized or absolute; no manual scaling in either.
def save_signal_mode():
    st.session_state['signal_mode_saved'] = st.session_state['signal_mode_widget']
available_modes=[MODES[0],MODES[3]]
if st.session_state.get('signal_mode_saved') not in available_modes:
    st.session_state['signal_mode_saved']=MODES[0]
if config or st.session_state.get('signal_mode_widget') not in available_modes:
    st.session_state['signal_mode_widget']=st.session_state['signal_mode_saved']
signal_mode=mode_area.radio('Spectra',available_modes,format_func=lambda m:'Normalized' if m==MODES[0] else 'Absolute (GM, where available)',horizontal=True,key='signal_mode_widget',on_change=save_signal_mode)
brightness_aware=signal_mode==MODES[3]
optimization_basis='Brightness-aware (GM where covered)' if brightness_aware else 'Emission-first (normalized)'

# Optimization controls use current selections; apply next run before widgets.
with st.expander('Optimize detection', expanded=True):
    a,b,c = st.columns([2,2,1])
    harmonic_key = 'dual_harmonics_saved' if dual else 'fixed_harmonics_saved' if laser_source==FIXED else 'tunable_harmonics_saved'
    harmonic_widget = harmonic_key+'_widget'
    harmonic_options = permitted_harmonics(laser_source)
    if harmonic_key not in st.session_state:
        st.session_state[harmonic_key] = list(st.session_state.get('harmonic_targets',harmonic_options)) if laser_source==TUNABLE else ['SHG','THG'] if dual else list(harmonic_options)
    # Persist independent selections even when Streamlit removes inactive widget keys.
    if config or harmonic_widget not in st.session_state:
        st.session_state[harmonic_widget] = list(st.session_state[harmonic_key])
    def save_harmonics():
        st.session_state[harmonic_key] = list(st.session_state[harmonic_widget])
    harmonics = a.multiselect('Isolate harmonics',harmonic_options,key=harmonic_widget,on_change=save_harmonics,format_func=lambda h: 'Fixed SHG (522.5 nm)' if h==FIXED_SHG else f'Tunable {h}' if dual else h)
    vary_mp = b.checkbox('Optimize MP wavelength',True,disabled=not harmonics or laser_source==FIXED,help='Fixed output cannot be tuned. Fluorescence-only channel fitting uses the current wavelength.')
    vary_mp = bool(vary_mp and tunable_on)
    if dual: st.caption('Both beams active. Fixed SHG is always present as a potential signal; select it here to allocate a dedicated band. Absolute optimization uses an equal-weight independent 2P proxy.')
    if laser_source==FIXED: st.caption('Fixed 1045 nm: optimize detector bands only. THG is outside the detector range.')
    run = c.button('Optimize',type='primary',disabled=(not targets and not harmonics) or not allow_models or bool(failed_imports),use_container_width=True)
    allocate = st.checkbox('Fit fluorescence channels', value=True,disabled=not harmonics) if harmonics else True
    if advanced:
        cross = st.number_input('Fluorescence crosstalk target (%)', min_value=0, max_value=100, value=10, step=5, disabled=not allocate)
    else:
        cross = 10
        st.caption('Default fluorescence crosstalk target: 10%.')
    if failed_imports:
        st.caption('Resolve or clear unsuccessful fluorophore imports before optimizing.')
    st.caption('Absolute: use available GM data for optimization; fall back to normalized if incomplete.' if brightness_aware else 'Normalized: optimize spectral separation.')
    if not harmonics: st.caption('Fluorescence only: fit emission peaks at the current MP wavelength.')
    if run:
        try:
            result = optimize_output(spectra,selected,laser_source,tunable_mp,harmonics,vary_mp=vary_mp,channel_count=4 if allocate else sum(st.session_state.get(f'tune_visible_{i}',True) for i in range(1,5)),allocate_fluorescence=allocate,crosstalk_limit=cross/100,target_names=targets,metadata=md_current,brightness_aware=brightness_aware)
            result['basis'] = optimization_basis
            result['names'] = list(selected)
            result['targets'] = list(targets)
            result['harmonics'] = list(harmonics)
            result['crosstalk_limit'] = cross
            st.session_state['last_plan'] = result
            st.session_state['pending_plan'] = result
            st.rerun()
        except Exception as e:
            st.warning(str(e))
    result = st.session_state.get('last_plan')
    if result:
        st.write(f"Last optimization: **{result.get('laser_source',TUNABLE)} · {result['mp']} nm MP**")
        st.caption(' · '.join(f'{label}: {lo}–{hi} nm' for label,lo,hi in result['windows']))
        if (result.get('laser_source',TUNABLE)!=laser_source or result['names'] != selected or result.get('targets') != targets or result['mp'] != mp_excitation
                or result.get('harmonics') != list(harmonics)
                or result.get('basis') != optimization_basis
                or result.get('crosstalk_limit') != cross
                or result.get('allocate_fluorescence') != allocate
                or [(a,b) for _,a,b in active_windows] != [(a,b) for _,a,b in result['windows']]):
            st.caption('Previous optimization; current settings differ. Optimize again to refresh these predictions.')
        if result.get('notices'):
            with st.expander('Optimization notes',expanded=False):
                for notice in result['notices']: st.write(notice)
        if harmonics and result.get('quantitative'): st.caption(f"Worst total harmonic-band fluorescence: {result['gm_score']:.4g} GM proxy (equal mature chromophore abundance).")
        if result.get('estimated_emission', 0):
            st.caption('Harmonic ranking uses a low measured emission-edge estimate outside spectral coverage. Not measured fluorescence; verify experimentally.')
        if result.get('unknown_emission', 0):
            st.warning('Some harmonic bands lack full emission coverage; the ranking is uncertain. Missing data are not treated as zero.')
        elif harmonics and 'mean_emission' in result:
            st.caption(f"Worst harmonic-band emission{' (edge estimate)' if result.get('estimated_emission') else ''}: {result['score']:.2%} of peak · Mean: {result['mean_emission']:.2%}")
        if harmonics and result.get('alternatives') and st.checkbox('Show alternative MP wavelengths'):
            st.dataframe(pd.DataFrame(result['alternatives']).round(4), hide_index=True, use_container_width=True)
        if result['missing_2p']:
            st.warning('No measured 2P value used for: '+', '.join(result['missing_2p']))
        if result.get('quality'):
            st.dataframe(pd.DataFrame(result['quality']).round(3),hide_index=True,use_container_width=True)
            if any(not q['Within target'] for q in result['quality']):
                st.warning('Some fluorescence channels exceed the crosstalk target; shown as compromises.')
            st.caption('Capture is relative to known emission within 380–800 nm. Crosstalk uses equal chromophore abundance and action brightness.' if result.get('weighted_channels') else 'Capture is relative to known emission within 380–800 nm. Crosstalk assumes equal peak brightness.')
        if result['unassigned']:
            st.caption('No dedicated fluorescence channel: '+', '.join(result['unassigned']))
        if st.checkbox('Show predicted relative signals'):
            st.dataframe(pd.DataFrame(result['rows']).round(3),hide_index=True,use_container_width=True)
            st.caption('Blank = unknown spectral coverage. Relative normalized intensities, not absolute photon counts.')

# Check the actual active channels, independent of plot overlay visibility.
issues = (dual_issues if dual else configuration_issues)(mp_excitation, harmonics, active_windows, targets, allocate)
if issues:
    st.warning('Configuration check: ' + ' '.join(issues))

# Plot even with no selected fluorophore: harmonic and detector guides remain useful.
ex_fig = make_excitation_figure(spectra, selected, mp_excitation, one_p_lines, show_1p, show_2p)
em_fig = make_emission_harmonic_figure(spectra, selected, mp_excitation, tune_windows=tune_windows, show_harmonic_bands=show_harmonic_bands, fixed_on=dual)
em_fig.update_xaxes(range=[375,800])
import plotly.graph_objects as go
em_reference = go.Figure(em_fig)
metadata = read_fluorophores()
# Absolute uses published action curves only; no manual input or mixed units.
inputs={}
line=488
factors={}
scale_details={}
for n in selected:
    factors[n],scale_details[n]=(dual_scale_status if dual else scale_status)(spectra,metadata,n,mp_excitation,signal_mode)
if brightness_aware:
    apply_emission_scale(em_fig,spectra,selected,signal_mode,factors)
    relabel_figure(em_fig,tune_windows,mp_excitation,dual)
    if dual:
        em_fig.update_yaxes(title='Equal-weight 2P emission proxy (GM/nm)')
        for trace in em_fig.data: trace.hovertemplate='%{x:.0f} nm<br>%{y:.4g} GM/nm proxy<extra>%{fullData.name}</extra>'
    missing_absolute=[n for n in selected if not np.isfinite(factors[n]) or coverage(spectra,n,'EM') is None]
    if missing_absolute:
        st.info('Absolute emission unavailable here for: '+ '; '.join(f'{n}: {scale_details[n]}' for n in missing_absolute)+'. Use Normalized for relative shapes.')
    st.caption('GM = molecular action brightness; emission uses the area of the available reference. Not measured detector counts. Dashed excitation curves use literature quantum-yield estimates.')
metrics=channel_metrics(spectra,selected,active_windows,mp_excitation,factors,signal_mode)
if dual: st.caption('Both outputs: normalized emission shapes are unchanged. Absolute emission and channel signals are equal-weight sums of independent 2P contributions, not measured GM cross-sections or detector counts. Missing either contribution makes the sum unknown.')

if signal_mode == MODES[3]:
    import plotly.graph_objects as go
    relative_ex_fig = ex_fig
    ex_fig = go.Figure()
    missing_ex=[]
    for n in selected:
        d=absolute_rows(spectra,n).sort_values('wavelength_nm')
        x=d.wavelength_nm.to_numpy(float)
        y,origin=action_curve(spectra,metadata,n,x)
        color=next((t.line.color for t in relative_ex_fig.data if t.name.startswith(n+' ·')),None)
        if np.isfinite(y).any():
            ex_fig.add_scatter(x=x,y=y,name=n,mode='lines',line=dict(color=color,dash='dash' if 'estimate' in origin else 'solid'),hovertemplate='%{x:.0f} nm · %{y:.3g} GM<extra>%{fullData.name}</extra>')
        else: missing_ex.append(n)
    ex_fig.add_vline(x=mp_excitation,line_dash='dot',annotation_text=f'MP {mp_excitation}')
    ex_fig.update_layout(height=340,xaxis_title='MP excitation (nm)',margin=dict(l=48,r=15,t=20,b=60),legend=dict(orientation='h',y=-.2),yaxis_rangemode='tozero')
    ex_fig.update_xaxes(range=[680,1300])
    ex_fig.update_yaxes(title='2P action brightness (GM)')
    if not ex_fig.data: ex_fig.add_annotation(text='No verified GM excitation data',xref='paper',yref='paper',x=.5,y=.5,showarrow=False)
    if missing_ex: st.caption('No quantitative excitation curve: '+', '.join(missing_ex)+'.')
if dual or compare_lasers: alternate_marker(ex_fig,TUNABLE if dual else laser_source,tunable_mp)
with plot_area:
    if use_live:
        payload=live_payload(spectra,metadata,selected,targets,ex_fig,em_reference,active_windows,tune_windows,tunable_mp,tunable_on,fixed_on,compare_lasers,brightness_aware,show_harmonic_bands,harmonics,allocate)
        event=live_component(payload,epoch)
        accepted=accept_event(event,epoch,st.session_state.get('live_token'))
        if accepted:
            st.session_state['live_token'],st.session_state['mp_nm']=accepted
            if accepted[1]!=tunable_mp: st.rerun()
    else:
        left,right=st.columns(2,gap='small')
        with left:
            st.markdown('##### Excitation')
            st.plotly_chart(ex_fig,use_container_width=True)
        with right:
            st.markdown(f'##### Emission + SHG / THG · {laser_source}')
            st.plotly_chart(em_fig,use_container_width=True)
        if selected:
            st.caption('Laser → signal comparison (relative to each fluorophore’s 2P peak or GM in Absolute mode; not calibrated counts).')
            st.dataframe(comparison(spectra,metadata,targets,tunable_mp,signal_mode).round(4),hide_index=True,use_container_width=True)
        st.dataframe(harmonic_comparison(tunable_mp,active_windows),hide_index=True,use_container_width=True)
    # Only show optimizer-assigned targets while the plan matches the current
    # committed configuration. The browser map recalculates while dragging.
    assignments={}
    last=st.session_state.get('last_plan')
    if (last and last.get('laser_source',TUNABLE)==laser_source and last.get('names')==selected and last.get('targets')==targets
            and last.get('mp')==mp_excitation and last.get('harmonics')==list(harmonics)
            and last.get('basis')==optimization_basis and last.get('allocate_fluorescence')==allocate
            and last.get('crosstalk_limit')==cross
            and [(lo,hi) for _,lo,hi in active_windows]==[(lo,hi) for _,lo,hi in last['windows']]):
        assignments={ch:label for (ch,_,_),(label,_,_) in zip(active_windows,last['windows'])}
    if tune_windows:
        st.markdown(channel_summary(tune_windows,assignments),unsafe_allow_html=True)

with st.container():
    if selected:
        background = st.multiselect('Background only (include in contamination, do not allocate a channel)', selected, key='background_widget', on_change=background_changed, help='Include these in contamination calculations but do not assign them a detector channel.')
        targets = [n for n in selected if n not in background]
compare_tables=[]
compare_figures=[]
if compare_lasers or dual:
    with st.expander('Individual laser contributions',expanded=compare_lasers):
        st.caption('Individual output estimates use the same detector windows. The two-beam main plot is an equal-weight proxy, not a calibrated simultaneous signal model.' if dual else 'The main optimizer and TauSense apply only to the enabled output. Comparison uses the same detector windows for each beam.')
        harmonic_table=harmonic_comparison(tunable_mp,active_windows)
        st.dataframe(harmonic_table,hide_index=True,use_container_width=True)
        compare_tables.append(('Harmonics by output',harmonic_table))
        if selected:
            excitation_table=comparison(spectra,metadata,selected,tunable_mp,signal_mode)
            st.dataframe(excitation_table.round(4),hide_index=True,use_container_width=True)
            compare_tables.append(('Excitation by output',excitation_table))
            st.caption('Normalized values compare each fluorophore with its own 2P peak. GM values compare molecular action brightness, not detected photons. Blank means unknown.')
        if dual:
            tun_fig=make_emission_harmonic_figure(spectra,selected,tunable_mp,tune_windows=tune_windows,show_harmonic_bands=show_harmonic_bands)
            if brightness_aware: apply_emission_scale(tun_fig,spectra,selected,signal_mode,{n:scale_status(spectra,metadata,n,tunable_mp,signal_mode)[0] for n in selected})
            if brightness_aware: relabel_figure(tun_fig,tune_windows,tunable_mp)
            tun_fig.update_layout(title=f'Tunable · {tunable_mp} nm')
            st.plotly_chart(tun_fig,use_container_width=True)
            compare_figures.append(tun_fig)
        other_source=FIXED if laser_source!=FIXED else TUNABLE
        other_mp=active_mp(other_source,tunable_mp)
        other_fig=make_emission_harmonic_figure(spectra,selected,other_mp,tune_windows=tune_windows,show_harmonic_bands=show_harmonic_bands)
        other_factors={n:scale_status(spectra,metadata,n,other_mp,signal_mode)[0] for n in selected}
        if brightness_aware: apply_emission_scale(other_fig,spectra,selected,signal_mode,other_factors)
        if brightness_aware: relabel_figure(other_fig,tune_windows,other_mp)
        other_fig.update_layout(title=f'{other_source} · {other_mp} nm')
        st.plotly_chart(other_fig,use_container_width=True)
        compare_figures.append(other_fig)
        if selected and brightness_aware:
            other_metrics=channel_metrics(spectra,selected,active_windows,other_mp,other_factors,signal_mode)
            if not other_metrics.empty:
                st.dataframe(other_metrics.round(4),hide_index=True,use_container_width=True)
                compare_tables.append((f'{other_source} channel estimates',other_metrics))
if selected:
    with st.expander('Normalized spectral overlap (tunable output only)' if dual else 'Normalized spectral overlap (reference only)',expanded=not brightness_aware):
        ov = overlap_table(spectra,selected,mp_excitation)
        if not ov.empty:
            ov['SHG overlap'] = ov['Emission @ SHG'].apply(classify_overlap)
            ov['THG overlap'] = ov['Emission @ THG'].apply(classify_overlap)
            ov['SHG nm'],ov['THG nm'] = round(shg_nm,2),round(thg_nm,2)
            for label,w in [('SHG',shg_nm),('THG',thg_nm)]:
                band=harmonic_band(w)
                ov.insert(ov.columns.get_loc(f'{label} nm')+1,f'{label} 10 nm band',f'{band[0]}–{band[1]}' if band else 'Outside range')
            for col in ['Emission @ SHG','Emission @ THG']:
                ov[col] = ov[col].apply(lambda x: '' if pd.isna(x) else f'{float(x):.2f}')
            st.dataframe(ov,use_container_width=True,hide_index=True)
        st.caption('Normalized emission at the harmonic wavelength indicates spectral collision, not absolute fluorescence versus harmonic brightness.')
    missing = [n for n in selected if spectra[(spectra['name']==n)&(spectra['spectrum_type']=='EX_2P')].empty]
    if missing:
        st.info('No measured 2P spectrum stored for: '+', '.join(missing)+'. No 2P curve is estimated from the 1P spectrum.')
    out_of_range = [n for n in selected if n not in missing and not np.isfinite(scale(spectra,metadata,n,mp_excitation,MODES[1]))]
    if out_of_range: st.info('Current MP wavelength outside measured 2P coverage for: '+', '.join(out_of_range)+'. Excitation is unknown, not zero.')

if not metrics.empty:
    with st.expander('Live channel signal estimates',expanded=signal_mode!=MODES[0]):
        import plotly.graph_objects as go
        matrix=metrics.pivot(index='Fluorophore',columns='Channel',values='Scaled signal').reindex(index=selected,columns=[ch for ch,_,_ in active_windows])
        z=matrix.to_numpy(float)
        labels=[f'{ch} · {lo}–{hi}' for ch,lo,hi in active_windows]
        text=np.array([[f'{v:.3g}' if np.isfinite(v) else 'Unknown' for v in row] for row in z])
        heat=go.Figure(go.Heatmap(z=z,x=labels,y=matrix.index.tolist(),text=text,texttemplate='%{text}',colorscale='Viridis',zmin=0,hoverongaps=False,colorbar=dict(title='Signal')))
        for i,j in zip(*np.where(~np.isfinite(z))):
            heat.add_annotation(x=labels[j],y=matrix.index[i],text='Unknown',showarrow=False,font=dict(size=10))
        heat.update_layout(height=max(190,100+45*len(selected)),margin=dict(l=20,r=15,t=15,b=45),yaxis_autorange='reversed')
        st.plotly_chart(heat,use_container_width=True)
        st.caption('Brighter cells indicate more predicted fluorescence in that detector, not necessarily desirable signal. Unknown cells are not zero. Units follow the selected signal mode.')
        st.dataframe(metrics.round(4),hide_index=True,use_container_width=True)
        st.caption('Dual signal = equal-weight independent 2P brightness proxy in Absolute mode; normalized spectral shape otherwise. Unknown is not zero.' if dual else 'Signal = mean normalized emission or integrated molecular brightness (GM), depending on the selected view. Unknown is not zero.')
if advanced:
    if dual: st.info('TauSense prediction is single-output only. Disable either beam to model temporal gating; simultaneous timing has not been calibrated.')
    else: render_temporal(spectra, selected, read_fluorophores(), mp_excitation, active_windows)


with st.expander('Save / share experiment settings', expanded=False):
    config_out = {'laser_source':laser_source,'tunable_mp':int(tunable_mp),'compare_lasers':bool(compare_lasers),'tunable_harmonics':list(st.session_state.get('tunable_harmonics_saved',['SHG','THG'])),'fixed_harmonics':list(st.session_state.get('fixed_harmonics_saved',['SHG'])),'dual_harmonics':list(st.session_state.get('dual_harmonics_saved',['SHG','THG'])),'mp':int(mp_excitation),'names':[st.session_state[f'fluor_slot_{i}'] for i in range(1,5) if st.session_state.get(f'fluor_slot_{i}',NONE)!=NONE],'harmonics':list(harmonics),'show_tune':bool(show_4tune),'windows':[], 'background':list(background), 'signal_mode':signal_mode,'signal_inputs':{n:inputs[n] for n in selected if n in inputs},'signal_line':int(line),'optimization_basis':optimization_basis}
    for i in range(1,5):
        center=int(st.session_state.get(f'tune_center_{i}',590)); width=int(st.session_state[f'tune_width_{i}'])
        config_out['windows'].append({'lo':center-width//2,'hi':center+width-width//2,'visible':bool(st.session_state.get(f'tune_visible_{i}',True))})
    a,b = st.columns(2)
    a.download_button('Download settings (JSON)',json.dumps(config_out,indent=2),'dive-settings.json','application/json',use_container_width=True)
    channel_rows = [{'Laser output':laser_source,'Fixed 1045 enabled':fixed_on,'Tunable enabled':tunable_on,'MP (nm)':mp_excitation,'Stored tunable MP (nm)':tunable_mp,'Channel':i,'Enabled':w['visible'],'Show on plot':bool(show_4tune and w['visible']),'Lower (nm)':w['lo'],'Upper (nm)':w['hi'],'Bandwidth (nm)':w['hi']-w['lo'],'Fluorophores':'; '.join(selected),'Harmonics':'; '.join(harmonics)} for i,w in enumerate(config_out['windows'],1)]
    b.download_button('Download LAS X setup (CSV)',pd.DataFrame(channel_rows).to_csv(index=False),'dive-setup.csv','text/csv',use_container_width=True)
    report_signature=json.dumps(['v0.36.4',config_out,one_p_lines,show_1p,show_2p,show_harmonic_bands,issues,failed_imports,metadata.to_json(),metrics.to_json()],sort_keys=True)
    if st.button('Prepare printable experiment report',use_container_width=True):
        st.session_state['prepared_report'] = report(config_out,selected,targets,metadata,issues,[ex_fig,em_fig]+compare_figures,metrics,signal_mode,failed_imports,comparison_tables=compare_tables,extra='Optimization priority: '+optimization_basis+'. Harmonic ranking can use a constant low measured emission-edge proxy outside recorded coverage; never a measured tail. GM estimates assume equal chromophore abundance. Dual mode assumes equal independent 2P excitation weights; real power, pulse overlap and mixed-frequency signals are not modeled. Temporal gating results are not included in this spectral report. '+ ('Scale status: '+ '; '.join(f'{n}: {v}' for n,v in scale_details.items()) if signal_mode!=MODES[0] else ''))
        st.session_state['report_config'] = report_signature
    if st.session_state.get('report_config') == report_signature:
        st.download_button('Download experiment report (HTML)',st.session_state['prepared_report'],'dive-report.html','text/html',use_container_width=True)
    elif 'prepared_report' in st.session_state:
        st.caption('Settings changed; prepare a new report.')
    saved = st.file_uploader('Load settings JSON',type=['json'],key='settings_upload')
    if saved is not None and st.button('Apply saved settings'):
        try:
            st.session_state['pending_config'] = validate_lasers(json.loads(saved.getvalue()))
            st.rerun()
        except Exception as e: st.error(f'Cannot load settings: {e}')
    exportable=spectra[spectra.name.isin(selected)].copy()
    if not exportable.empty:
        exportable=exportable.rename(columns={'value_raw':'intensity'}).merge(metadata[['name','lifetime_ns','quantum_yield','ext_coeff','ex_peak_nm','em_peak_nm']],on='name',how='left')
        st.download_button('Download selected spectra (re-importable CSV)',exportable.to_csv(index=False),'dive-spectra.csv','text/csv',use_container_width=True)
    st.caption('Settings only; custom spectra must also be imported on the receiving app (Advanced mode). CSV is a manual setup guide, not a LAS X import file.')

if advanced:
    st.divider()
    tab1,tab2,tab3 = st.tabs(['Import from FPbase','Add custom spectrum','Local library'])
    with tab1:
        st.caption('The four dropdowns above automatically import FPbase spectra. Use this field for a name not listed.')
        fp_name = st.text_input('Type FPbase name',placeholder='e.g. mCherry, EGFP, TagRFP')
        if st.button('Import + add'):
            if not fp_name.strip(): st.error('Enter a fluorophore name.')
            else:
                try:
                    canonical = ensure_local(fp_name.strip())
                    if canonical in selected or all(st.session_state.get(f'fluor_slot_{i}',NONE)!=NONE for i in range(1,5)):
                        st.success(f'Imported {canonical}. Available in the local library and dropdowns.')
                        # Rerun to refresh dropdown options without replacing existing selections.
                        st.rerun()
                    else:
                        st.session_state['pending_fluor'] = canonical
                        st.rerun()
                except Exception as e: st.error(f'FPbase import failed: {e}')
    with tab2:
        st.caption('Add fluorophores/dyes missing from FPbase or replace/add a measured 2P curve.')
        with st.expander('Import external two-column spectra', expanded=False):
            st.caption('Export wavelength/intensity pairs from a vendor, paper, or your DIVE. Import any combination of absorption, emission or measured 2P data at once.')
            custom_name = st.text_input('New fluorophore name',key='external_name')
            custom_source = st.text_input('Source / DOI / measurement conditions',key='external_source')
            spec_files = {kind:st.file_uploader(label,type=['csv','txt','tsv'],key=f'pair_{kind}') for kind,label in [('AB_1P','1P absorption or excitation'),('EM','Emission'),('EX_2P','Measured 2P excitation')]}
            if st.button('Import external curves'):
                try:
                    if not custom_name.strip() or not custom_source.strip(): raise ValueError('Enter a unique name and source.')
                    if custom_name.strip() in read_fluorophores()['name'].astype(str).values: raise ValueError('Name already exists; choose a different name to preserve existing spectra.')
                    if custom_name.strip() in MEASURED or custom_name.strip() in MODEL_NAMES or curated_key(custom_name): raise ValueError('Choose a name distinct from curated reference entries.')
                    parts=[]
                    for kind,file in spec_files.items():
                        if file is not None:
                            d=numeric_pairs(file.getvalue().decode('utf-8-sig')); d['spectrum_type']=kind; parts.append(d)
                    if not parts: raise ValueError('Upload at least one spectrum.')
                    upsert_fluorophore({'name':custom_name.strip(),'source':'User supplied: '+custom_source.strip()},pd.concat(parts,ignore_index=True))
                    st.session_state['pending_fluor']=custom_name.strip(); st.rerun()
                except Exception as e: st.error(str(e))
    
        st.markdown('**Required columns:** `name, spectrum_type, wavelength_nm, intensity`  \n`spectrum_type`: `EX_1P`, `AB_1P`, `EM`, or `EX_2P`, or `EX_2P_ABS` (GM with explicit quantity: action_cross_section or absorption_cross_section).')
        template = pd.DataFrame([('Example','EX_1P',400,.05),('Example','EX_1P',401,.06),('Example','EM',500,.10),('Example','EM',501,.12)],columns=['name','spectrum_type','wavelength_nm','intensity'])
        st.download_button('Download custom CSV template',template.to_csv(index=False).encode(),'custom_spectrum_template.csv','text/csv')
        upload = st.file_uploader('Upload custom long-format CSV',type=['csv'])
        if upload is not None:
            custom = pd.read_csv(upload)
            st.dataframe(custom.head(20),use_container_width=True)
            if st.button('Add custom spectrum(s)'):
                try:
                    import_custom_long_csv(custom)
                    st.rerun()
                except Exception as e: st.error(str(e))
    with tab3:
        st.caption('Private session library. Deleting here does not affect other users or the reference catalogue.')
        fluor,spectra = read_fluorophores(),read_spectra()
        st.dataframe(fluor,use_container_width=True,hide_index=True)
        if not fluor.empty:
            delete_name = st.selectbox('Remove local entry',['']+fluor['name'].astype(str).tolist())
            if delete_name and st.button(f'Delete {delete_name}'):
                local_id = fluor.loc[fluor['name'].astype(str)==delete_name,'local_id'].iloc[0]
                delete_fluorophore(str(local_id))
                # Clear selected entries before widgets are instantiated again.
                st.session_state['deleted_fluor'] = delete_name
                st.rerun()
            a,b = st.columns(2)
            a.download_button('Export fluorophore metadata',fluor.to_csv(index=False).encode(),'fluorophores.csv','text/csv',use_container_width=True)
            b.download_button('Export full spectra',spectra.to_csv(index=False).encode(),'spectra.csv','text/csv',use_container_width=True)
st.caption('v0.36.4 · Live spectra · Independent 1045 nm output · MPI + FPbase library · private session imports · signal scaling · experiment report')
st.caption('Many thanks to Stephan Junek and the Imaging Facility at the Max Planck Institute for Brain Research for generously sharing the SpectraViewer database. [SpectraViewer](https://public.brain.mpg.de/SpectraViewer/).')
st.caption('Imports are private to this browser session; export spectra before closing or rebooting. Reference catalogues remain available on demand.')
with st.expander('About / limitations', expanded=False):
    st.caption('Both beams may be enabled together. The dual model adds independent 2P molecular contributions with equal weights, not actual signal. Mixed-frequency nonlinear signals, relative power, pulse overlap and 3P excitation are not modeled. Planning estimates only. Confirm excitation, detector response, laser power, sample signal and temporal gate settings in LAS X. Missing 2P data do not imply zero excitation; 3P excitation is not modeled. Estimated emission shapes and TauGating are not measured instrument data. Presets are editable starting points, not validated imaging protocols.')
