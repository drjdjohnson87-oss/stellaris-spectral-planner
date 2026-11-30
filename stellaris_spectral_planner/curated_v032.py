"""Read-only spectral reference library. No network needed for the 2P curves.

Drobizhev and Zipfel data: numerical CSV samples distributed by SWC Advanced
Microscopy (https://github.com/SWC-Advanced-Microscopy/2p_crosssection_viewer).
Drobizhev samples retained about every 10 nm, rounded to five significant
figures. Zipfel Alexa data retain the original 20 nm sample grid.
GCaMP spectra: coarse manual readings of Dana et al. 2019 supplementary plots;
not raw author arrays. No extension beyond the digitized coverage.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

SWC = 'https://github.com/SWC-Advanced-Microscopy/2p_crosssection_viewer/blob/main/data/'
DANA = 'Dana et al. 2019, doi:10.1038/s41592-019-0435-6, Supplementary Figs 1 and 3b; manual plot digitization (approximate), +Ca reference'
DROB = {
'EBFP2': ('EBFP2_0_w.csv', '550:15.284 560:11.655 570:6.3089 580:6.8554 592:7.0517 602:5.366 612:4.8549 622:4.9822 632:4.6006 642:4.203 652:3.7116 662:2.8948 672:2.4106 682:2.9282 692:3.5601 702:5.3382 712:6.3882 722:8.1904 732:11.519 742:12.765 752:13.69 762:12.442 772:12.636 782:10.434 792:8.3589 802:6.9388 812:4.7211 822:3.3844 832:1.565 842:0.87483 852:0.29824 862:0.10204 872:0.048608 882:0.029446 892:0.016606 902:0.0087021 912:0.0047363 922:0.0034137 932:0.0020355 942:0.00196 952:0.0021775 958:0.0018333'),
'ECFP': ('ECFP_w.csv','550:15.246 560:9.3209 570:7.6108 580:6.4136 590:6.8502 600:6.6154 610:7.1447 620:7.759 630:10.14 640:9.8452 650:10.981 660:8.909 670:7.8321 680:6.7988 690:5.1505 700:4.2535 710:3.5186 720:3.5846 730:3.3144 740:3.4135 750:3.8847 760:4.0644 770:4.2559 780:5.6648 790:10.274 800:13.633 810:17.013 820:19.213 830:19.84 840:22.082 850:21.952 860:24.024 870:22.62 880:19.707 890:18.957 900:16.57 910:11.107 920:8.6981 930:5.0292 940:2.1665 950:0.7821 960:0.29148 970:0.12118 980:0.039116 990:0.015735 1000:0.0086071 1008:0.0065616'),
'EGFP': ('EGFP_average_w.csv','730:4.8178 740:6.3545 750:7.6633 760:10.96 770:11.402 780:14.608 790:17.721 800:18.262 810:20.272 820:26.518 830:28.928 840:30.163 850:36.773 860:41.648 870:45.691 880:47.279 890:49.165 900:53.805 910:52.349 920:54.921 930:55.925 940:51.032 950:44.702 960:35.307 970:32.47 980:27.228 990:21.475 1000:14.099 1010:7.8407 1020:4.3022 1030:2.1081 1040:0.95978 1050:0.33594 1060:0.11131 1070:0.094278'),
'Citrine': ('citrine_w.csv','590:34.127 600:19.518 610:11.219 620:8.9818 630:7.7093 640:6.6995 650:6.5152 660:7.3198 670:7.1354 680:7.8058 690:6.9204 700:6.7131 710:5.0957 720:5.9104 730:4.4345 740:3.2979 750:1.5971 760:1.1448 770:0.89933 780:1.2659 790:0.39374 800:0.24766 810:0.41817 820:0.56227 830:0.87363 840:1.1466 850:1.3528 860:2.1205 870:2.9957 880:3.401 890:4.5299 900:5.386 910:5.2254 920:5.4753 930:5.8521 940:6.4664 950:7.476 960:9.0469 970:9.5349 980:8.4053 990:6.7821 1000:4.4564 1010:3.3417 1020:4.3261 1030:4.8622 1040:4.3674 1050:3.0341 1060:1.5928 1070:0.7696 1080:0.33319 1090:0.23349 1100:0.26727 1106:0.16793'),
'mCherry': ('mCherry_w.csv','740:101.72 750:85.888 760:71.376 770:57.182 780:42.418 790:36.793 800:22.294 810:10.59 820:4.7002 830:2.1091 840:1.0379 850:0.61191 860:0.47777 870:0.52206 880:0.54795 890:0.65288 900:0.84683 910:1.1013 920:1.4375 930:1.753 940:2.0929 950:2.5688 960:2.9727 970:3.6383 980:4.2256 990:5.1951 1000:6.1568 1010:7.6015 1020:9.3076 1030:11.204 1040:13.259 1050:17.242 1060:20.949 1070:24.747 1080:26.575 1090:26.936 1100:24.456 1110:22.317 1120:20.682 1130:19.214 1140:19.107 1150:18.783 1160:18.918 1170:17.171 1180:14.764 1190:11.625 1200:8.3666 1210:5.4057 1220:3.1314 1230:1.7855 1240:1.0382 1250:0.56804 1260:0.31026 1270:0.16718 1280:0.088217 1290:0.051158 1300:0.029025 1310:0.016424 1320:0.0076144 1330:0.0049004 1340:0.0025633 1350:0.0021971 1360:0.0010075 1370:0.0011093 1380:0.00043296 1390:0.00071996 1400:0.00067478'),
 'tdTomato': ('tdTomato_w.csv','680:153.02 690:139.61 700:108.78 710:81.587 720:69.366 730:67.894 740:61.678 750:53.638 760:40.812 770:24.657 780:11.319 790:9.0881 800:7.8043 810:4.5277 820:4.1389 830:5.3084 840:7.0402 850:8.137 860:10.699 870:13.955 880:15.395 890:18.704 900:22.548 910:27.263 920:32.417 930:39.253 940:44.979 950:46.092 960:49.665 970:54.968 980:59.903 990:66.941 1000:72.439 1010:87.503 1020:108.56 1030:121.82 1040:135.92 1050:137.92 1060:133.87 1070:126.95 1080:122.01 1090:116.43 1100:104.27 1110:88.37 1120:69.836 1130:42.478 1140:22.434 1150:14.592 1160:9.723 1170:4.6534 1180:2.2298 1190:1.1601 1200:0.65528 1210:0.33433 1220:0.16562 1230:0.090624 1240:0.053575 1250:0.031224 1260:0.019702 1270:0.012178 1280:0.009002 1290:0.0070087 1300:0.024704 1310:0.0059413 1320:0.0044881 1330:0.004964 1340:0.0066486 1350:0.005607 1360:0.0048482 1370:0.0035236 1380:0.0033436 1390:0.0010429 1400:0.0041023')}
ZIPFEL = {
'Alexa Fluor 488': ('Alexa488.csv','700:91.69 720:97.94 740:90.78 760:95.62 780:77.71 800:29.84 820:10.72 840:8.92 860:9.98 880:13.56 900:26.22 920:34.98 940:33.47 960:36.45 980:36.51 1000:21.42'),
'Alexa Fluor 568': ('Alexa568.csv','740:117.62 760:156.84 780:173.33 800:83.34 820:47.67 840:25.2 860:8.61 880:3.82 900:2.08 920:1.54 940:2.35 960:6.33 980:10.71 1000:9.29'),
'Alexa Fluor 594': ('Alexa594.csv','760:72.58 780:99.8 800:85.08 820:69.64 840:32.79 860:9.45 880:3.63 900:1.52 920:0.71 940:0.81 960:1.76 980:2.93 1000:3.47'),
'YFP': ('YFP.csv','700:46.315 720:20.255 740:13.432 760:3.544 780:2.314 800:2.536 820:6.02 840:13.729 860:18.541 880:32.737 900:59.904 920:71.106 940:115.42 960:228.37 980:180.43 1000:109.13'),
'DsRed': ('dsRed.csv','810:2.71 830:4.32 840:4.92 850:6.48 860:5.86 870:8.01 880:11.56 890:14.5 900:15.56 910:23.48 920:28.3 930:33.61 940:44.06 950:60.47 960:70.94 970:96.43 980:99.39 990:107.87')}
# Plot readings at 20 nm intervals; low-signal tails are especially uncertain.
# Re-read from Supplementary Fig 3b rather than extrapolate the earlier CSV.
GCAMP = {
'GCaMP6s': [0.7,0.6,0.9,1.3,2.1,4.7,7.0,10.5,15.2,18.3,25.5,28.5,26.8,24.8,14,6.8,1.1,0.2,0.1],
'GCaMP6f': [0.6,0.5,0.8,1.2,2.0,4.0,6.0,9.5,14,17,23,25.5,24.3,22,12,5.5,1.0,0.2,0.1],
'jGCaMP7b': [0.7,0.6,0.8,1.1,2.0,4.1,5.5,8,11.8,14,20,23,22,20.5,10,5,0.9,0.2,0.1],
'jGCaMP7f': [0.5,0.5,0.8,1.1,1.9,3.8,5.4,8,11,13.2,18.8,22,20.4,19,10,4.5,0.8,0.2,0.1],
'jGCaMP7s': [0.5,0.5,0.8,1.1,1.8,3.6,5.3,7.9,10.8,13,19,21,20,18.5,9.5,4.5,0.8,0.2,0.1],
'jGCaMP7c': [0.6,0.7,1.0,1.4,2.0,3.1,4.3,6.2,8.5,10.7,14,16,15,14,7,3.8,0.8,0.2,0.1]}
# Solid green emission curves in Fig 1. Only plotted red side/peak is read;
# no emission baseline is invented below the excitation rejection region.
GCAMP_EM = {
'GCaMP6s': [0.42,0.96,0.78,0.47,0.34,0.28,0.18,0.11,0.065,0.04,0.025,0.015,0.009,0.005,0.003,0.002,0.001],
'GCaMP6f': [0.42,1.0,0.76,0.49,0.35,0.28,0.19,0.10,0.06,0.04,0.025,0.015,0.009,0.005,0.003,0.002,0.001],
'jGCaMP7b': [0.40,1.0,0.78,0.48,0.34,0.27,0.16,0.09,0.05,0.03,0.02,0.01,0.006,0.004,0.002,0.001,0.0],
'jGCaMP7f': [0.43,1.0,0.79,0.49,0.35,0.28,0.18,0.10,0.06,0.035,0.02,0.01,0.007,0.004,0.002,0.001,0.0],
'jGCaMP7s': [0.43,1.0,0.75,0.48,0.34,0.27,0.17,0.10,0.06,0.035,0.02,0.01,0.006,0.004,0.002,0.001,0.0],
'jGCaMP7c': [0.40,1.0,0.78,0.48,0.34,0.27,0.17,0.10,0.06,0.03,0.02,0.01,0.006,0.003,0.002,0.001,0.0]}

NAMES = tuple(GCAMP) + tuple(DROB) + tuple(ZIPFEL)

def key(name):
    n = str(name).strip().casefold()
    for suffix in (' [estimated em]', ' (+ca, digitized)', ' (+ca)'):
        if n.endswith(suffix): n=n[:-len(suffix)]
    n = ''.join(c for c in n if c.isalnum())
    aliases={'ebfp20':'ebfp2', 'alexa488':'alexafluor488', 'alexa568':'alexafluor568', 'alexa594':'alexafluor594'}
    n=aliases.get(n,n)
    return next((k for k in NAMES if ''.join(c for c in k.casefold() if c.isalnum())==n),None)

def frame(points, kind, source, quantity, units):
    d=pd.DataFrame(points, columns=['wavelength_nm','value_raw']).sort_values('wavelength_nm')
    if len(d)<2 or d.wavelength_nm.duplicated().any() or not np.isfinite(d[['wavelength_nm','value_raw']]).all().all() or (d.value_raw<0).any() or d.value_raw.max()<=0:
        raise ValueError('Invalid reference spectrum')
    d['value_norm']=d.value_raw/d.value_raw.max()
    d['spectrum_type']=kind; d['source']=source; d['quantity']=quantity; d['units']=units
    return d

def reference(name):
    n=key(name)
    if not n: raise KeyError(name)
    if n in GCAMP:
        ex=frame(zip(range(720,1081,20),GCAMP[n]),'EX_2P',DANA,'action_cross_section','GM')
        em=frame(zip(range(500,661,10),GCAMP_EM[n]),'EM',DANA,'relative_emission','relative a.u.')
        return {'name':n+' (+Ca, digitized)','state':'calcium-bound','source':DANA},pd.concat([ex,em],ignore_index=True)
    source_dir='drobizhev' if n in DROB else 'zipfel'
    filename, values=(DROB if n in DROB else ZIPFEL)[n]
    source=(('Drobizhev numerical 2P absorption dataset; ~10 nm retained samples, 5 significant figures; ' if n in DROB else 'Zipfel numerical 2P cross-section dataset; GM convention not independently verified for this archived file; ')+SWC+source_dir+'/'+filename)
    quantity='absorption_cross_section' if n in DROB else 'cross_section_unspecified'
    ex=frame([tuple(map(float,p.split(':'))) for p in values.split()], 'EX_2P',source,quantity,'GM')
    return {'name':n,'source':source},ex

# QY ratios from Drobizhev et al., Nature Methods 2011 Table 1.
# Approximate, independent of the FPbase lookup and explicitly not matched
# to every individual measurement in the archive.
QY = {'EBFP2':0.70, 'ECFP':0.52, 'EGFP':0.77, 'Citrine':0.67,
      'mCherry':0.24, 'tdTomato':0.72}
QY_SOURCE = 'Drobizhev et al. 2011, Table 1, doi:10.1038/nmeth.1596'


def merge_reference(name, remote=None):
    """Keep the quantitative curve independently of the relative curve."""
    meta,d=reference(name)
    n=key(name)
    if n in QY:
        meta['quantum_yield']=QY[n]
    absolute=d[d.spectrum_type=='EX_2P'].copy()
    absolute['spectrum_type']='EX_2P_ABS'
    if remote is None or n in GCAMP:
        return meta,pd.concat([d,absolute],ignore_index=True)
    m,s=remote
    if key(m.get('name','')) != n:
        return meta,pd.concat([d,absolute],ignore_index=True)
    old=s[s.spectrum_type=='EX_2P']
    def width(t):
        x=pd.to_numeric(t.wavelength_nm,errors='coerce').dropna()
        return max(0.,min(1300.,x.max())-max(680.,x.min())) if len(x)>=2 else 0.
    prefer_remote = width(old)>width(d)
    s=s.copy() if prefer_remote else s[s.spectrum_type!='EX_2P'].copy()
    s['source']=m.get('source','FPbase'); s['quantity']='relative_spectrum'; s['units']='relative a.u.'
    merged={**m,**meta,'source':meta['source']+' | 1P/emission: '+str(m.get('source','FPbase'))}
    return merged,pd.concat([s,absolute] if prefer_remote else [s,d,absolute],ignore_index=True)
