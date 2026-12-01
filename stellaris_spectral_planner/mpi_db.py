"""Local MPI 2022 export; original spectral values retained in compressed archive.
No database server or network dependency. Do not publish the archive without permission.
"""
from pathlib import Path
from functools import lru_cache
import gzip,json
import numpy as np
import pandas as pd
FILE=Path(__file__).with_name('mpi_data.json.gz')
LEGACY=' [previous reference]'

@lru_cache(maxsize=1)
def bundle():
    if not FILE.exists(): return {'entries':{},'aliases':{}}
    with gzip.open(FILE,'rt',encoding='utf-8') as f: return json.load(f)

def names(): return list(bundle()['entries'])

def aliases(): return list(bundle()['aliases'])
def resolve(name):
    data=bundle(); n=str(name)
    if n in data['entries']: return n
    # Migrate prior calcium-saturated names and known exact aliases.
    if n.endswith(' (+Ca, digitized)'): n=n[:-len(' (+Ca, digitized)')]
    return next((v for k,v in data['aliases'].items() if k.casefold()==n.casefold()),None)

def badge(name):
    key=resolve(name)
    if not key:return ''
    e=bundle()['entries'][key]
    c=next((x for x in e['curves'] if x['kind']=='EX_2P'),None)
    if not c:return ' · MPI'
    if c['quantity']=='action_cross_section':return ' · GM'
    if c['quantity']=='absorption_cross_section' and e['meta'].get('quantum_yield',0)>0:return ' · GM est.'
    return ' · 2P ref.'

def reference(name):
    key=resolve(name)
    if key is None: raise KeyError(name)
    e=bundle()['entries'][key]; parts=[]
    for c in e['curves']:
        # 3P retained in the archive, not used in the existing 2P app.
        if c['kind']=='EX_3P':continue
        y=np.maximum(np.asarray(c['y'],float),0)
        if not len(y) or y.max()<=0:continue
        d=pd.DataFrame({'wavelength_nm':c['x'],'value_raw':y,'value_norm':y/y.max(),'spectrum_type':c['kind'],'quantity':c['quantity'],'units':c['units'],'source':c['source'],'spectrum_id':f'MPI-{c["id"]}'})
        if c['kind']=='EX_2P' and c['quantity'] in ('action_cross_section','absorption_cross_section') and c['units']=='GM':
            a=d.copy();a['spectrum_type']='EX_2P_ABS';parts.append(a)
        parts.append(d)
    if not parts:raise ValueError('MPI entry has no supported spectra.')
    return dict(e['meta']),pd.concat(parts,ignore_index=True)
