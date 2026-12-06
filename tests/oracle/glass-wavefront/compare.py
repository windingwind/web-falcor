"""Compare complete public readbacks from independently built engines on the same adapter."""
import base64, json, sys
from pathlib import Path
import numpy as np
def load(path):
    data={}
    for line in Path(path).read_text().splitlines():
        if 'A196_PUBLIC ' not in line: continue
        name,offset,length,chunk=json.loads(line.split('A196_PUBLIC ',1)[1])
        buf=data.setdefault(name,bytearray())
        if len(buf)!=offset: raise ValueError(f'{name} out-of-order byte {offset}')
        buf.extend(base64.b64decode(chunk,validate=True))
        if len(buf)>length: raise ValueError(name)
    return data
left,right=map(load,sys.argv[1:3])
observed=set()
worst={}
def compare(label,a,b):
    if not(np.isfinite(a).all() and np.isfinite(b).all()): raise ValueError(label+' nonfinite')
    delta=np.abs(a.astype(np.float64)-b)
    bound=2e-6+2e-5*np.maximum(np.abs(a),np.abs(b))
    if (delta>bound).any(): raise ValueError(f'{label} failed at {np.unravel_index((delta-bound).argmax(),delta.shape)}; max delta {delta.max()}')
    worst[label]=max(worst.get(label,0),float(delta.max(initial=0)))
for case in ['open','dark','emissive','stacked','mapped-clip']:
    for port,ch in [('dst',4),('transmission',1),('refractedPixel',2),('receiver',56)]:
        key=case+'/'+port; observed.add(key)
        a,b=[np.frombuffer(d[key],dtype='<u4').reshape((1024,ch)) for d in (left,right)]
        if port!='receiver':
            compare(key,a.view('<f4'),b.view('<f4')); continue
        if not np.array_equal(a[:,0],b[:,0]) or a[:,0].sum()==0: raise ValueError(key+' receiver mask')
        compare(key+'/diffuse',a[:,4:7].view('<f4'),b[:,4:7].view('<f4'))
        for lobe in range(2):
            k=8+24*lobe; name=key+f'/lobe{lobe}'
            if not np.array_equal(a[:,k:k+8],b[:,k:k+8]): raise ValueError(name+' triangle, barycentrics, direction or mask')
            if case in ('dark','emissive') and not a[:,k+7].any(): raise ValueError(name+' did not exercise a hit')
            for n,term in enumerate(('broad','distant','local','hitRGB')):
                i=k+8+4*n
                compare(name+'/'+term,a[:,i:i+3].view('<f4'),b[:,i:i+3].view('<f4'))
for case in ['slab','body','blur','offscreen']:
    shape=(128*128,)
    opaque=np.frombuffer(left[case+'/transmission'],dtype='<f4').reshape(shape)==0
    for port,ch in [('dst',4),('transmission',1),('refractedPixel',2)]:
        key=case+'/'+port; observed.add(key)
        a,b=[np.frombuffer(d[key],dtype='<u4').reshape((128*128,ch)) for d in (left,right)]
        compare(key,a.view('<f4'),b.view('<f4'))
        if not np.array_equal(a[opaque],b[opaque]): raise ValueError(key+' opaque passthrough')
if observed!=left.keys() or observed!=right.keys(): raise ValueError('missing or additional readback')
print(json.dumps(worst,indent=2))
