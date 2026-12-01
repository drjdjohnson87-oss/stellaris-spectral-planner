def harmonic_band(w):
    if not 380 <= w <= 800: return None
    c=max(385,min(795,int(w+.5)))
    return c-5,c+5

def harmonic_only(mp,harmonics,vary=True):
    if not harmonics: raise ValueError('Choose a harmonic or fluorophore.')
    possible=[x for x in (range(680,1301) if vary else [mp]) if all(harmonic_band(x/(2 if h=='SHG' else 3)) for h in harmonics)]
    if not possible: raise ValueError('Harmonic outside nominal 380–800 nm detector range.')
    x=min(possible,key=lambda w:abs(w-mp))
    windows=[(h,*harmonic_band(x/(2 if h=='SHG' else 3))) for h in harmonics]
    return {'mp':x,'windows':sorted(windows,key=lambda w:w[1]),'allocate_fluorescence':True,'missing_2p':[],'unassigned':[],'rows':[],'names':[]}
