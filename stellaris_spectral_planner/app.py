from __future__ import annotations

import json
import pandas as pd
import streamlit as st
from optimizer_v027 import optimize
from library_v029 import (INDICATOR_FALLBACKS, MEASURED, MODEL_NAMES, QUICK_NAMES, PRESETS, PRESET_GROUPS, configuration_issues, external_spectrum,
                     model_spectrum, numeric_pairs, preset_config, validate_config, harmonic_only)
from temporal import render as render_temporal

from core import harmonic_wavelengths, overlap_table, classify_overlap
from fpbase_adapter import fetch_fluorophore, list_fluorophore_names
from plotting import make_excitation_figure, make_emission_harmonic_figure
from store import (init_store, read_fluorophores, read_spectra,
                   upsert_fluorophore, delete_fluorophore, import_custom_long_csv)

st.set_page_config(page_title='STELLARIS Spectral Planner', page_icon='🔬', layout='wide')
st.markdown('''<style>
.block-container {padding-top:0.65rem;padding-bottom:0.5rem;max-width:1550px;}
div[data-testid="stVerticalBlock"] {gap:0.28rem;}
h1 {margin-bottom:0.1rem;}
</style>''', unsafe_allow_html=True)
init_store()
st.title('STELLARIS DIVE Spectral Planner')
st.caption('Full 1P/2P spectra with SHG, THG and 4Tune detection bands.')

@st.cache_data(ttl=86400, show_spinner=False)
def catalogue():
    return list_fluorophore_names()

@st.cache_data(ttl=86400, show_spinner=False)
def remote_spectra(name):
    return fetch_fluorophore(name)

NONE = '— None —'

def ensure_local(name):
    aliases = st.session_state.setdefault('fp_aliases', {})
    canonical = aliases.get(name, name)
    local = read_spectra()
    if canonical in local['name'].astype(str).values:
        return canonical
    if name in MEASURED:
        meta, curves = external_spectrum(name)
    elif name in MODEL_NAMES:
        meta, curves = model_spectrum(name)
    else:
        # Prefer actual data, including exact catalogue spelling where available.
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
    st.session_state['mp_nm'] = config['mp']
    st.session_state['harmonic_targets'] = config['harmonics']
    st.session_state['show_tune'] = config.get('show_tune',True)
    for i in range(1,5):
        st.session_state[f'fluor_slot_{i}'] = config['names'][i-1] if i<=len(config['names']) else NONE
        w = config['windows'][i-1]
        st.session_state[f'tune_center_{i}'] = (w['lo']+w['hi'])//2
        st.session_state[f'tune_width_{i}'] = w['hi']-w['lo']
        st.session_state[f'tune_visible_{i}'] = w['visible']
    st.session_state['config_note'] = config.get('note','')
    st.session_state['allow_models'] = False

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
    st.session_state['pending_config'] = {'mp':int(st.session_state.get('mp_nm',1040)), 'names':[], 'harmonics':[], 'windows':[{'lo':c-5,'hi':c+5,'visible':False} for c in [450,520,590,665]]}
    st.rerun()
if st.session_state.get('config_note'):
    st.caption(st.session_state['config_note'])

# Apply optimization results before creating widgets.
plan = st.session_state.pop('pending_plan', None)
if plan:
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

st.sidebar.header('Excitation')
mp_excitation = st.sidebar.slider('Multiphoton excitation (nm)', 680, 1300, 1040, 1, key='mp_nm')
shg_nm, thg_nm = harmonic_wavelengths(mp_excitation)
shg_round, thg_round = int(shg_nm + .5), int(thg_nm + .5)
c1, c2 = st.sidebar.columns(2)
c1.metric('SHG', f'{shg_round} nm')
c2.metric('THG', f'{thg_round} nm')
st.sidebar.caption(f'10 nm guide bands: SHG {shg_round-5}–{shg_round+5} nm · THG {thg_round-5}–{thg_round+5} nm')
outside = [f'{label} {int(w+.5)} nm' for label,w in [('SHG',shg_nm),('THG',thg_nm)] if not 380 <= w <= 800]
if outside:
    st.sidebar.caption('Outside nominal detector range (380–800 nm): ' + ', '.join(outside))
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
        st.caption(f'{lo}–{hi} nm · {width} nm band')
        if visible:
            active_windows.append((f'Ch {i}',lo,hi))
            if show_4tune:
                tune_windows.append((f'Ch {i}',lo,hi))
st.sidebar.button('Reset all to 10 nm',on_click=reset_widths,use_container_width=True)

fc,rc = st.columns([4,1])
fc.markdown('#### Fluorophores')
if rc.button('Refresh catalogue'):
    catalogue.clear()
try:
    st.session_state['fp_catalogue'] = catalogue()
except Exception as e:
    st.warning(f'FPbase catalogue unavailable: {e}. Local spectra remain available.')
fluor = read_fluorophores()
local_names = fluor['name'].dropna().astype(str).unique().tolist()
catalogue_names = set(st.session_state.get('fp_catalogue', []))
base_names = set(local_names) | catalogue_names | set(MEASURED) | set(MODEL_NAMES)
# Keep commonly requested names available for on-demand alias lookup.
known_lower = {n.casefold() for n in base_names}
base_names |= {n for n in QUICK_NAMES if n.casefold() not in known_lower}
# Preserve names from shared configurations even when not in the current catalogue.
if config:
    base_names.update(config['names'])
for i in range(1,5):
    old = st.session_state.get(f'fluor_slot_{i}', NONE)
    if old != NONE: base_names.add(old)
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
            st.session_state[f'fluor_slot_{i}'] = pending
            break
selected = []
failed_imports = []
for i, col in enumerate(st.columns(4),1):
    key = f'fluor_slot_{i}'
    if st.session_state.get(key) not in options:
        st.session_state[key] = NONE
    with col:
        value = st.selectbox(f'Fluorophore {i}', options, key=key)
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
            st.caption(' · '.join(labels) if labels else 'No spectra')
            if canonical in MODEL_NAMES: st.caption('Estimated EM only · no measured excitation')
            elif canonical in MEASURED: st.caption('PhotochemCAD · solution')
            if canonical not in selected: selected.append(canonical)
        except Exception as e:
            failed_imports.append(value)
            st.error(f'{value}: {e}')
spectra = read_spectra()
if not selected:
    st.caption('No fluorophores selected; harmonic-only planning is available.')
model_selected = [n for n in selected if n in MODEL_NAMES]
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
            rows.append({'Fluorophore':n,'Spectrum':kind,'Coverage (nm)':f'{g.wavelength_nm.min():g}–{g.wavelength_nm.max():g}','Source':src})
    if rows: st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
    else: st.caption('Select a fluorophore to inspect its data source.')

# Optimization controls use current selections; apply next run before widgets.
with st.expander('Optimize detection', expanded=True):
    a,b,c = st.columns([2,2,1])
    harmonics = a.multiselect('Isolate harmonics', ['SHG','THG'],default=['SHG','THG'],key='harmonic_targets')
    vary_mp = b.checkbox('Optimize MP wavelength',True)
    run = c.button('Optimize',type='primary',disabled=(not selected and not harmonics) or not allow_models or bool(failed_imports),use_container_width=True)
    allocate = st.checkbox('Also optimize remaining fluorescence channels', value=True)
    cross = st.number_input('Fluorescence crosstalk target (%)', min_value=0, max_value=100, value=10, step=5, disabled=not allocate)
    if failed_imports:
        st.caption('Resolve or clear unsuccessful fluorophore imports before optimizing.')
    st.caption('Emission first: minimize worst and mean fluorescence within 10 nm harmonic bands. Measured 2P excitation breaks near-ties (0.5% of normalized peak intensity). Fluorescence bands maximize collection within the crosstalk target where feasible. With no harmonics selected, MP stays fixed.')
    if run:
        try:
            if not selected:
                result = harmonic_only(mp_excitation,harmonics,vary_mp)
            else:
                result = optimize(spectra,selected,current_mp=mp_excitation,vary_mp=vary_mp,harmonics=tuple(harmonics),channel_count=4 if allocate else sum(st.session_state.get(f'tune_visible_{i}',True) for i in range(1,5)),allocate_fluorescence=allocate,crosstalk_limit=cross/100)
            result['names'] = list(selected)
            result['harmonics'] = list(harmonics)
            result['crosstalk_limit'] = cross
            st.session_state['last_plan'] = result
            st.session_state['pending_plan'] = result
            st.rerun()
        except Exception as e:
            st.warning(str(e))
    result = st.session_state.get('last_plan')
    if result:
        st.write(f"Last optimization: **{result['mp']} nm MP**")
        st.caption(' · '.join(f'{label}: {lo}–{hi} nm' for label,lo,hi in result['windows']))
        if (result['names'] != selected or result['mp'] != mp_excitation
                or result.get('harmonics') != list(harmonics)
                or result.get('crosstalk_limit') != cross
                or result.get('allocate_fluorescence') != allocate
                or [(a,b) for _,a,b in active_windows] != [(a,b) for _,a,b in result['windows']]):
            st.caption('Previous optimization; current settings differ. Optimize again to refresh these predictions.')
        if result.get('unknown_emission', 0):
            st.warning('Some harmonic bands lack full emission coverage; the ranking is uncertain. Missing data are not treated as zero.')
        elif 'mean_emission' in result:
            st.caption(f"Worst harmonic-band emission: {result['score']:.2%} of peak · Mean: {result['mean_emission']:.2%}")
        if result.get('alternatives') and st.checkbox('Show alternative MP wavelengths'):
            st.dataframe(pd.DataFrame(result['alternatives']).round(4), hide_index=True, use_container_width=True)
        if result['missing_2p']:
            st.warning('No measured 2P value used for: '+', '.join(result['missing_2p']))
        if result.get('quality'):
            st.dataframe(pd.DataFrame(result['quality']).round(3),hide_index=True,use_container_width=True)
            if any(not q['Within target'] for q in result['quality']):
                st.warning('Some fluorescence channels exceed the crosstalk target; shown as compromises.')
            st.caption('Capture is relative to known emission within 380–800 nm. Crosstalk assumes equal peak brightness; not a measured signal ratio.')
        if result['unassigned']:
            st.caption('No dedicated fluorescence channel: '+', '.join(result['unassigned']))
        if st.checkbox('Show predicted relative signals'):
            st.dataframe(pd.DataFrame(result['rows']).round(3),hide_index=True,use_container_width=True)
            st.caption('Blank = unknown spectral coverage. Relative normalized intensities, not absolute photon counts.')

# Check the actual active channels, independent of plot overlay visibility.
issues = configuration_issues(mp_excitation, harmonics, active_windows, selected, allocate)
if issues:
    st.warning('Configuration check: ' + ' '.join(issues))

# Plot even with no selected fluorophore: harmonic and detector guides remain useful.
ex_fig = make_excitation_figure(spectra, selected, mp_excitation, one_p_lines, show_1p, show_2p)
em_fig = make_emission_harmonic_figure(spectra, selected, mp_excitation, tune_windows=tune_windows, show_harmonic_bands=show_harmonic_bands)
em_fig.update_xaxes(range=[375,800])
left,right = st.columns(2,gap='small')
with left:
    st.markdown('##### Excitation')
    st.plotly_chart(ex_fig,use_container_width=True)
with right:
    st.markdown('##### Emission + SHG / THG')
    st.plotly_chart(em_fig,use_container_width=True)
if selected:
    with st.expander('Spectral overlap results',expanded=True):
        ov = overlap_table(spectra,selected,mp_excitation)
        if not ov.empty:
            ov['SHG overlap'] = ov['Emission @ SHG'].apply(classify_overlap)
            ov['THG overlap'] = ov['Emission @ THG'].apply(classify_overlap)
            ov['SHG nm'],ov['THG nm'] = shg_round,thg_round
            for label,w in [('SHG',shg_round),('THG',thg_round)]:
                ov.insert(ov.columns.get_loc(f'{label} nm')+1,f'{label} 10 nm band',f'{w-5}–{w+5}')
            for col in ['Emission @ SHG','Emission @ THG']:
                ov[col] = ov[col].apply(lambda x: '' if pd.isna(x) else f'{float(x):.2f}')
            st.dataframe(ov,use_container_width=True,hide_index=True)
        st.caption('Normalized emission at the harmonic wavelength indicates spectral collision, not absolute fluorescence versus harmonic brightness.')
    missing = [n for n in selected if spectra[(spectra['name']==n)&(spectra['spectrum_type']=='EX_2P')].empty]
    if missing:
        st.info('No measured 2P spectrum stored for: '+', '.join(missing)+'. No 2P curve is estimated from the 1P spectrum.')

render_temporal(spectra, selected, read_fluorophores(), mp_excitation, active_windows)

with st.expander('Save / share experiment settings', expanded=False):
    config_out = {'mp':int(mp_excitation),'names':[st.session_state[f'fluor_slot_{i}'] for i in range(1,5) if st.session_state.get(f'fluor_slot_{i}',NONE)!=NONE],'harmonics':list(harmonics),'show_tune':bool(show_4tune),'windows':[]}
    for i in range(1,5):
        center=int(st.session_state.get(f'tune_center_{i}',590)); width=int(st.session_state[f'tune_width_{i}'])
        config_out['windows'].append({'lo':center-width//2,'hi':center+width-width//2,'visible':bool(st.session_state.get(f'tune_visible_{i}',True))})
    a,b = st.columns(2)
    a.download_button('Download settings (JSON)',json.dumps(config_out,indent=2),'dive-settings.json','application/json',use_container_width=True)
    channel_rows = [{'MP (nm)':mp_excitation,'Channel':i,'Enabled':w['visible'],'Show on plot':bool(show_4tune and w['visible']),'Lower (nm)':w['lo'],'Upper (nm)':w['hi'],'Bandwidth (nm)':w['hi']-w['lo'],'Fluorophores':'; '.join(selected),'Harmonics':'; '.join(harmonics)} for i,w in enumerate(config_out['windows'],1)]
    b.download_button('Download LAS X setup (CSV)',pd.DataFrame(channel_rows).to_csv(index=False),'dive-setup.csv','text/csv',use_container_width=True)
    saved = st.file_uploader('Load settings JSON',type=['json'],key='settings_upload')
    if saved is not None and st.button('Apply saved settings'):
        try:
            st.session_state['pending_config'] = validate_config(json.loads(saved.getvalue()))
            st.rerun()
        except Exception as e: st.error(f'Cannot load settings: {e}')
    st.caption('Settings only; custom spectra must also be imported on the receiving app. CSV is a manual setup guide, not a LAS X import file.')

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
                if custom_name.strip() in MEASURED or custom_name.strip() in MODEL_NAMES: raise ValueError('Choose a name distinct from curated reference entries.')
                parts=[]
                for kind,file in spec_files.items():
                    if file is not None:
                        d=numeric_pairs(file.getvalue().decode('utf-8-sig')); d['spectrum_type']=kind; parts.append(d)
                if not parts: raise ValueError('Upload at least one spectrum.')
                upsert_fluorophore({'name':custom_name.strip(),'source':'User supplied: '+custom_source.strip()},pd.concat(parts,ignore_index=True))
                st.session_state['pending_fluor']=custom_name.strip(); st.rerun()
            except Exception as e: st.error(str(e))

    st.markdown('**Required columns:** `name, spectrum_type, wavelength_nm, intensity`  \n`spectrum_type`: `EX_1P`, `AB_1P`, `EM`, or `EX_2P`.')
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
st.caption('v0.29 · tissue presets · configuration checks · simulated TauGating')
with st.expander('About / limitations', expanded=False):
    st.caption('Planning estimates only. Confirm excitation, detector response, laser power, sample signal and temporal gate settings in LAS X. Missing 2P data do not imply zero excitation; 3P excitation is not modeled. Estimated emission shapes and TauGating are not measured instrument data. Presets are editable starting points, not validated imaging protocols.')
