"""Curated spectral sources and editable starting configurations, not measured instrument settings."""
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse
from urllib.request import urlopen
import re
import numpy as np
import pandas as pd

# Source names retain chemistry and solvent, rather than silently equating derivatives.
BASE = 'https://omlc.org/spectra/PhotochemCAD/html/'
MEASURED = {
    'Fluorescein (ethanol; PhotochemCAD)': ('010.html','ethanol'),
    'Riboflavin (ethanol; PhotochemCAD)': ('riboflavin.html','ethanol'),
    'Sulforhodamine 101 (ethanol; PhotochemCAD)': ('012.html','ethanol'),
    'Rhodamine B (ethanol; PhotochemCAD)': ('009.html','ethanol'),
    'Rhodamine 6G (ethanol; PhotochemCAD)': ('083.html','ethanol'),
    'Protoporphyrin IX dimethyl ester (chloroform; PhotochemCAD)': ('149.html','chloroform'),
}
# Illustrative asymmetric Gaussian emission envelopes. Parameters are chosen
# for broad literature-described regions; these are not digitized or measured.
# tuple: (peak, blue-side sigma, red-side sigma, relative peak amplitude)
MODELS = {
    'NAD(P)H': ([(455,24,40,1)],'https://pmc.ncbi.nlm.nih.gov/articles/PMC6352511/'),
    'FAD': ([(535,25,48,1)],'https://pmc.ncbi.nlm.nih.gov/articles/PMC11657876/'),
    'Elastin': ([(430,30,65,1)],'https://pmc.ncbi.nlm.nih.gov/articles/PMC8920500/'),
    'Collagen autofluorescence': ([(410,24,55,1)],'https://pmc.ncbi.nlm.nih.gov/articles/PMC8920500/'),
    'Lipofuscin': ([(570,65,80,1)],'https://pmc.ncbi.nlm.nih.gov/articles/PMC4350994/'),
    'Protoporphyrin IX': ([(635,15,19,1),(700,16,19,.35)],'https://doi.org/10.1002/adma.202403761'),
    'Keratin': ([(470,55,75,1)],'https://pmc.ncbi.nlm.nih.gov/articles/PMC9534927/'),
}
# Peak-anchored planning envelopes only; widths are illustrative, not measured.
_G6 = 'https://pmc.ncbi.nlm.nih.gov/articles/PMC7996158/'
_G8 = 'https://www.nature.com/articles/s41586-023-05828-9'
_DX = 'https://www.thermofisher.com/us/en/home/life-science/cell-analysis/cell-tracing-tracking-and-morphology/dextran-conjugates.html'
_BONE = 'https://pmc.ncbi.nlm.nih.gov/articles/PMC1571153/'
MODELS.update({
    'GCaMP6s': ([(515,16,30,1)],_G6),
    'GCaMP6f': ([(515,16,30,1)],_G6),
    'jGCaMP7f': ([(515,16,30,1)],_G6),
    'jGCaMP8s': ([(515,16,30,1)],_G8),
    'jGCaMP8m': ([(515,16,30,1)],_G8),
    'jGCaMP8f': ([(512,16,30,1)],'https://www.frontiersin.org/journals/cellular-neuroscience/articles/10.3389/fncel.2023.1155406/full'),
    'FITC-dextran': ([(518,18,33,1)],_DX),
    'TMR-dextran': ([(580,17,30,1)],_DX),
    'Texas Red-dextran': ([(615,17,30,1)],_DX),
    'Calcein (bone-bound reference)': ([(540,24,40,1)],_BONE),
    'Alizarin complexone (bone-bound reference)': ([(625,25,40,1)],_BONE),
})
# Only indicator names receive a fallback; explicit dye models stay distinct.
INDICATOR_FALLBACKS = {n.casefold(): f'{n} [estimated EM]' for n in ('GCaMP6s','GCaMP6f','jGCaMP7f','jGCaMP8s','jGCaMP8m','jGCaMP8f')}
MODEL_NAMES = {f'{name} [estimated EM]': name for name in MODELS}
QUICK_NAMES = ['NADH','FAD','FMN','EGFP','mNeonGreen','EYFP','tdTomato','mCherry','mKate2','mTagBFP2','GCaMP6s','GCaMP6f','jGCaMP8s','jRGECO1a','DAPI','Hoechst 33342','Alexa Fluor 488','Alexa Fluor 555','Alexa Fluor 568','Alexa Fluor 594','Alexa Fluor 647','FITC','TRITC','DiI','DiD','DiO','Nile Red','Texas Red','Rhodamine 123','SiR']
# (MP, labels, harmonics, windows, note). Windows are illustrative, editable.
PRESETS = {
 'Label-free SHG': (900, [], ['SHG'], [(445,455)], 'Collagen SHG; optimize power on sample.'),
 'Label-free THG': (1200, [], ['THG'], [(395,405)], 'THG near tissue interfaces; check collection efficiency.'),
 'Label-free SHG + THG': (1250, [], ['SHG','THG'], [(412,422),(620,630)], 'Both harmonics share one MP wavelength.'),
 'Collagen + GFP': (920, ['EGFP'], ['SHG'], [(455,465),(500,550)], 'Starting point for GFP and collagen.'),
 'Collagen + red fluorescence': (1050, ['tdTomato'], ['SHG'], [(520,530),(565,620)], 'Check red-label 2P excitation.'),
 'Collagen + vasculature': (920, ['Fluorescein (ethanol; PhotochemCAD)'], ['SHG'], [(455,465),(500,550)], 'Free dye reference; conjugated dextran and pH may shift spectra.'),
 'Dual-colour fluorescence': (1000, ['EGFP','tdTomato'], [], [(500,550),(570,630)], 'Sequential excitation may be preferable.'),
 'Calcium + structural red': (920, ['GCaMP6s [estimated EM]','tdTomato'], [], [(500,550),(570,630)], 'Check calcium state and red excitation; sequential acquisition may help.'),
 'Metabolic imaging (estimated)': (750, ['NAD(P)H [estimated EM]','FAD [estimated EM]'], [], [(420,480),(510,600)], 'Illustrative envelopes; excitation and lifetimes are not measured here.'),
 'Endogenous tissue (estimated)': (800, ['NAD(P)H [estimated EM]','FAD [estimated EM]','Elastin [estimated EM]'], ['SHG'], [(395,405),(430,480),(510,600)], 'Strong fluorescence overlap expected; no dedicated elastin channel by default.'),
}

# Organ-specific starting points. Use explicit offline models where no measured
# arrays are bundled; users may replace with measured CSVs under distinct names.
def est(name): return f'{name} [estimated EM]'
PRESETS.update({
 'Kidney · Renal filtration': (850,[est('FITC-dextran'),est('TMR-dextran')],[],[(495,550),(565,620)],'Dextran molecular weight determines filtration; estimated emission only. Check both labels at selected MP.'),
 'Kidney · Renal fibrosis': (920,['EGFP'],['SHG'],[(455,465),(490,550)],'Collagen matrix plus green reporter; SHG is not specific to fibrosis.'),
 'Kidney · Tubular autofluorescence': (750,[est('NAD(P)H'),est('FAD')],[],[(420,480),(510,600)],'Illustrative metabolic envelopes; tubular lysosomal autofluorescence can contribute; FAD may need a second wavelength.'),
 'Kidney · Vasculature + matrix': (1040,[est('Texas Red-dextran')],['SHG'],[(515,525),(595,660)],'Check dye excitation and conjugate-specific spectra.'),
 'Kidney · Label-free morphology': (1250,[],['SHG','THG'],[(412,422),(620,630)],'THG at refractive-index interfaces; SHG from ordered matrix. Not cell-type specific.'),
 'Bone · Matrix': (900,[],['SHG'],[(445,455)],'Collagen SHG; mineral itself is not a specific SHG label.'),
 'Bone · Osteoblast / osteocyte reporter': (920,['EGFP'],['SHG'],[(455,465),(490,550)],'Reporter identifies labelled cells; SHG highlights matrix.'),
 'Bone · Marrow vasculature': (920,['EGFP',est('Texas Red-dextran')],['SHG'],[(455,465),(490,550),(595,660)],'Red tracer may need sequential excitation; estimated dextran EM.'),
 'Bone · Mineralization labels': (800,[est('Calcein (bone-bound reference)'),est('Alizarin complexone (bone-bound reference)')],[],[(505,575),(595,675)],'Bone-bound emission estimates; use actual label spectra and check excitation separately.'),
 'Bone · Osteocyte calcium': (920,[est('GCaMP6f')],['SHG'],[(455,465),(490,550)],'Emission-only GCaMP reference; calcium state changes excitation and brightness.'),
 'Muscle · Sarcomere organization': (900,[],['SHG'],[(445,455)],'Myosin and collagen can both generate SHG; morphology and polarization aid separation.'),
 'Muscle · Metabolism + structure': (780,[est('NAD(P)H'),est('FAD')],['SHG'],[(385,395),(420,480),(510,600)],'Estimated EM; separate excitation may be needed for FAD; SHG near detector edge.'),
 'Muscle · Regeneration': (920,['EGFP','tdTomato'],['SHG'],[(455,465),(490,550),(565,635)],'Reporter-labelled populations; sequential red excitation may be needed.'),
 'Muscle · Calcium dynamics': (920,[est('GCaMP6f')],['SHG'],[(455,465),(490,550)],'GCaMP reference emission only; consider motion and contraction artifacts.'),
 'Muscle · Label-free architecture': (1250,[],['SHG','THG'],[(412,422),(620,630)],'Myosin/collagen SHG and interface THG; check epi collection.'),
})

class Links(HTMLParser):
    def __init__(self):
        super().__init__(); self.href=None; self.label=[]; self.links={}
    def handle_starttag(self,tag,attrs):
        if tag=='a': self.href=dict(attrs).get('href'); self.label=[]
    def handle_data(self,data):
        if self.href: self.label.append(data)
    def handle_endtag(self,tag):
        if tag=='a' and self.href:
            self.links[' '.join(''.join(self.label).lower().split())]=self.href
            self.href=None

def fetch_text(url):
    with urlopen(url,timeout=12) as response:
        return response.read(2_000_000).decode('utf-8',errors='replace')

def numeric_pairs(text):
    pairs=[]
    for line in text.splitlines():
        fields=re.split(r'[,;\s]+',line.strip())
        if len(fields)!=2: continue
        try: x,y=map(float,fields)
        except ValueError: continue
        if np.isfinite(x) and np.isfinite(y) and 100<=x<=2000: pairs.append((x,max(0.,y)))
    d=pd.DataFrame(pairs,columns=['wavelength_nm','value_raw']).groupby('wavelength_nm',as_index=False).mean()
    if len(d)<5 or d.value_raw.max()<=0: raise ValueError('No usable two-column spectrum found (need at least five distinct wavelength points).')
    d['value_norm']=d.value_raw/d.value_raw.max()
    return d

def external_spectrum(name):
    page,solvent=MEASURED[name]; url=BASE+page
    parser=Links(); parser.feed(fetch_text(url))
    out=[]
    for label,kind in [('extinction data','AB_1P'),('emission data','EM')]:
        if label not in parser.links: raise ValueError(f'{label} link unavailable at {url}')
        target=urljoin(url,parser.links[label]); parsed=urlparse(target)
        if parsed.scheme!='https' or parsed.hostname not in ('omlc.org','www.omlc.org') or not parsed.path.startswith('/spectra/PhotochemCAD/'):
            raise ValueError('Unexpected spectral source URL.')
        d=numeric_pairs(fetch_text(target)); d['spectrum_type']=kind; d['spectrum_id']=target; out.append(d)
    return {'name':name,'state':solvent,'source':f'PhotochemCAD 2.1a / OMLC; {solvent}; {url}'},pd.concat(out,ignore_index=True)

def model_spectrum(name):
    parts,ref=MODELS[MODEL_NAMES[name]]
    x=np.arange(300,901,dtype=float); y=np.zeros_like(x)
    for peak,left,right,amp in parts:
        y+=amp*np.exp(-.5*((x-peak)/np.where(x<peak,left,right))**2)
    d=pd.DataFrame({'wavelength_nm':x,'value_raw':y,'value_norm':y/y.max(),'spectrum_type':'EM'})
    return {'name':name,'source':f'ESTIMATED illustrative emission envelope; not digitized or measured; literature context: {ref}'},d

def preset_config(name):
    mp,names,harmonics,windows,note=PRESETS[name]
    return {'mp':mp,'names':list(names),'harmonics':list(harmonics),'windows':[{'lo':a,'hi':b,'visible':True} for a,b in windows]+[{'lo':a-5,'hi':a+5,'visible':False} for a in [450,520,590,665][len(windows):]],'note':note}

def validate_config(cfg):
    if not isinstance(cfg,dict): raise ValueError('Expected JSON object.')
    mp=cfg['mp']; names=cfg['names']; harmonics=cfg['harmonics']; windows=cfg['windows']
    if type(mp)!=int or not 680<=mp<=1300: raise ValueError('MP must be an integer from 680–1300.')
    if not isinstance(names,list) or len(names)>4 or any(not isinstance(n,str) or not n.strip() or len(n)>300 for n in names): raise ValueError('Expected up to four fluorophore names.')
    if not isinstance(harmonics,list) or len(set(harmonics))!=len(harmonics) or any(h not in ('SHG','THG') for h in harmonics): raise ValueError('Invalid harmonics.')
    if not isinstance(windows,list) or len(windows)!=4: raise ValueError('Expected four channels.')
    for w in windows:
        a,b,v=w['lo'],w['hi'],w['visible']
        if type(a)!=int or type(b)!=int or not 380<=a<=b<=800 or not 10<=b-a<=420 or type(v)!=bool: raise ValueError('Invalid 4Tune window.')
    if 'show_tune' in cfg and type(cfg['show_tune'])!=bool: raise ValueError('Invalid visibility setting.')
    return cfg

def harmonic_only(mp,harmonics,vary=True):
    if not harmonics: raise ValueError('Choose a harmonic or fluorophore.')
    possible=[x for x in (range(680,1301) if vary else [mp]) if all(385<=int(x/(2 if h=='SHG' else 3)+.5)<=795 for h in harmonics)]
    if not possible: raise ValueError('Harmonic band outside detector limits.')
    x=min(possible,key=lambda w:abs(w-mp))
    windows=[]
    for h in harmonics:
        c=int(x/(2 if h=='SHG' else 3)+.5); windows.append((h,c-5,c+5))
    return {'mp':x,'windows':sorted(windows,key=lambda w:w[1]),'allocate_fluorescence':True,'missing_2p':[],'unassigned':[],'rows':[],'names':[]}
