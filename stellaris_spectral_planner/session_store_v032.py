"""Private in-memory library per Streamlit browser session. No shared CSV writes."""
from datetime import datetime, timezone
import pandas as pd
import streamlit as st
from core import clean_spectrum_df

META = ['local_id','name','fpbase_id','state','ex_peak_nm','em_peak_nm','lifetime_ns','quantum_yield','ext_coeff','source','imported_at']
SPEC = ['local_id','name','state','spectrum_type','fpbase_subtype','spectrum_id','wavelength_nm','value_raw','value_norm','source','quantity','units']

def init_store():
    st.session_state.setdefault('_private_meta', pd.DataFrame(columns=META))
    st.session_state.setdefault('_private_spectra', pd.DataFrame(columns=SPEC))

def read_fluorophores():
    init_store(); return st.session_state['_private_meta'].copy(deep=True)

def read_spectra():
    init_store(); return st.session_state['_private_spectra'].copy(deep=True)

def upsert_fluorophore(meta, spectra):
    init_store()
    name = str(meta['name']).strip()
    if not name or spectra.empty: raise ValueError('Name and usable spectra are required.')
    # One unambiguous entry per display name, private to this session.
    uid = name
    row = {k:meta.get(k,None) for k in META}
    row.update(local_id=uid,name=name,source=meta.get('source','custom'),imported_at=datetime.now(timezone.utc).isoformat())
    d = spectra.copy(); d['local_id']=uid; d['name']=name; d['state']=meta.get('state','')
    if 'source' not in d: d['source']=row['source']
    else: d['source']=d['source'].fillna(row['source'])
    for k in SPEC:
        if k not in d: d[k]=''
    f,s=read_fluorophores(),read_spectra()
    st.session_state['_private_meta']=pd.concat([f[f.local_id!=uid],pd.DataFrame([row])],ignore_index=True)
    st.session_state['_private_spectra']=pd.concat([s[s.local_id!=uid],d[SPEC]],ignore_index=True)
    return uid

def delete_fluorophore(local_id):
    f,s=read_fluorophores(),read_spectra()
    st.session_state['_private_meta']=f[f.local_id!=local_id].copy()
    st.session_state['_private_spectra']=s[s.local_id!=local_id].copy()

def import_custom_long_csv(df):
    required={'name','spectrum_type','wavelength_nm','intensity'}
    if not required<=set(df): raise ValueError(f'Missing columns: {sorted(required-set(df))}')
    if df.empty or df.name.isna().any(): raise ValueError('Missing fluorophore name or data.')
    prepared=[]
    for name,g in df.groupby('name',sort=False):
        parts=[]
        for kind,s in g.groupby('spectrum_type',sort=False):
            if kind not in ('EX_1P','AB_1P','EM','EX_2P','EX_2P_ABS'): raise ValueError(f'Unsupported spectrum type: {kind}')
            d=clean_spectrum_df(s[['wavelength_nm','intensity']].rename(columns={'intensity':'value_raw'}))
            if len(d)<2: raise ValueError(f'{name}: at least two valid points needed for {kind}.')
            d['spectrum_type']=kind
            if 'source' in s: d['source']='User supplied: '+str(s['source'].iloc[0])
            if 'units' in s and s['units'].nunique()==1: d['units']=str(s['units'].iloc[0])
            if 'quantity' in s and s['quantity'].nunique()==1 and str(s['quantity'].iloc[0]) in ('action_cross_section','absorption_cross_section') and 'units' in s and (s['units']=='GM').all():
                d['quantity']=str(s['quantity'].iloc[0])
            parts.append(d)
        if not parts: raise ValueError(f'{name}: no spectra.')
        meta={k:g[k].iloc[0] for k in META if k in g and pd.notna(g[k].iloc[0])}
        meta.update(name=str(name),source='User supplied: '+str(meta.get('source','CSV')))
        prepared.append((meta,pd.concat(parts,ignore_index=True)))
    return [upsert_fluorophore(m,d) for m,d in prepared]
