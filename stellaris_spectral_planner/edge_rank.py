"""Conservative emission-edge proxy for harmonic ranking only."""
import numpy as np


def edge_emission(spectra, names, grid, measured, limit=.10):
    out=measured.copy()
    for i,n in enumerate(names):
        d=spectra[(spectra.name==n)&(spectra.spectrum_type=='EM')]
        d=d[['wavelength_nm','value_norm']].dropna().groupby('wavelength_nm').mean().sort_index()
        x=d.index.to_numpy(float); y=d.value_norm.to_numpy(float)
        if len(y)<3 or not np.isfinite(y).all(): continue
        peak=y.max()
        if peak<=0: continue
        # Require a weak edge with a local trend towards the interior peak.
        for xx,yy,mask in [(x,y,grid<x[0]),(x[::-1],y[::-1],grid>x[-1])]:
            if yy[0]<0 or yy[0]>limit*peak: continue
            # Use an interior interval of at least 3 nm, when available.
            k=min(len(yy)-1,max(2,int(np.searchsorted(np.abs(xx-xx[0]),3))))
            if yy[k]<=yy[0] or np.any(np.diff(yy[:k+1]) < -.005*peak): continue
            out[i,mask]=yy[0]
    return out


def target_utility(exc, action, quantitative, target_idx, harmonic_measured, em, weights):
    """Weakest target's relative excitation times measured emission remaining outside harmonic bands."""
    if not len(target_idx): return None
    a=action if quantitative else exc
    # Normalize per fluorophore over the scanned wavelengths, not across fluorophores.
    utilities=[]
    total=np.nansum((em[:,:-1]+em[:,1:])/2,axis=1)
    for i in target_idx:
        finite=np.isfinite(a[i]); peak=np.max(a[i,finite]) if finite.any() else np.nan
        # No excitation curve: cannot compare this target's excitation.
        if not finite.any() or peak<=0: continue
        loss=np.sum(np.nan_to_num(harmonic_measured[:,i,:],nan=0.),axis=0)*10 if len(harmonic_measured) else np.zeros(a.shape[1])
        retained=np.clip(1-loss/max(total[i],1e-12),0,1)
        utilities.append(np.where(finite,a[i]/peak*retained,0.))
    return np.min(utilities,axis=0) if utilities else None
