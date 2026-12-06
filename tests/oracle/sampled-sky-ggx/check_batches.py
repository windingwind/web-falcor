"""Independent BRDF integration. Integrate the uniform floor and +Z bilinear tent separately."""
import math
from pathlib import Path
import numpy as np
from adaptive import reference
from scipy.special import roots_legendre
from scipy.stats import norm, t
import json
import sys

# With independent approximately normal batch means, the chi-square cut has
# nominal 0.1% false failures. Across 16 pixels the t cuts add at most 0.6%
# per suite by union bound, or about 1.4% total across the two suites.
# These probabilities describe random batches. The seeded observations replay.
root = Path(sys.argv[1])
batches = np.loadtxt(root/'batches.txt').reshape(16,32,3,9)
rows = []
for k in range(16):
    angle = k*math.pi/8
    th = (k//4%2)*math.pi/4
    wall = np.array([math.cos(angle),math.sin(angle)])
    v = np.array([-math.sin(th)*wall[1],math.sin(th)*wall[0],math.cos(th)])
    p = .3 + (k%4)*.1
    a2 = p**4
    def brdf(x,y,z):
        vl = v[0]*x + v[1]*y + v[2]*z
        h2 = 2*(1+vl)
        nh2 = (z+v[2])**2/h2
        vh = np.sqrt((1+vl)/2)
        d = a2/(np.pi*(1+(a2-1)*nh2)**2)
        smith = .5/(z*np.sqrt(v[2]**2*(1-a2)+a2)+v[2]*np.sqrt(z*z*(1-a2)+a2))
        return z*d*smith*(.04+.96*(1-vh)**5)
    def integrate(order,swap):
        # (mu,phi) for the sky floor. The wall bisects this integral exactly.
        q,w = roots_legendre(order)
        def nodes(lo,hi): return (hi+lo)/2+(hi-lo)*q/2,(hi-lo)*w/2
        floor=0
        for ml,mh in [(0,math.cos(th)),(math.cos(th),1)]:
            if ml==mh:continue
            mu,wm=nodes(ml,mh)
            # Peak is on azimuth angle-pi/2 and on the wall for this view.
            for quadrant in range(4):
                phi,wp=nodes(angle+(quadrant-1)*math.pi/2,angle+quadrant*math.pi/2)
                z=mu[:,None]; r=np.sqrt(1-z*z)
                floor+=wm@brdf(r*np.cos(phi),r*np.sin(phi),z)@wp
        # The +Z cube bright texel centred at (u,v)=(7/16,3/16), width 1/8
        # to each zero boundary in face coordinates. Split both linear tapers
        # and the wall intersection. swap interchanges both integration axes.
        center=[7/16,3/16][::(-1 if swap else 1)]
        m,n=(wall[::-1] if swap else wall)
        cx,cy=center
        width=1/8
        xbreak={cx-width,cx,cx+width}
        ybreak=[cy-width,cy,cy+width]
        if abs(m)>1e-14:
            xbreak.update(-n*y/m for y in ybreak if cx-width < -n*y/m < cx+width)
        bx=sorted(xbreak)
        extra=visible=0.
        for xl,xh in zip(bx,bx[1:]):
            xs,xw=nodes(xl,xh)
            for x,wx in zip(xs,xw):
                by=ybreak.copy()
                if abs(n)>1e-14 and by[0]<-m*x/n<by[-1]: by=sorted([*by,-m*x/n])
                for yl,yh in zip(by,by[1:]):
                    y,yw=nodes(yl,yh)
                    z=1/np.sqrt(1+x*x+y*y)
                    rx,ry=(y,x) if swap else (x,y)
                    value=wx*(yw@(256*(1-abs(x-cx)/width)*(1-abs(y-cy)/width)*z**3*brdf(rx*z,ry*z,z)))
                    extra+=value
                    if m*x+n*(yl+yh)/2>0:visible+=value
        return np.array([floor/2+visible,floor+extra])
    a,b=integrate(96,False)
    ar,br,ea,eb=reference(k)
    bound_a=abs(a-ar)+ea; bound_b=abs(b-br)+eb
    assert b > bound_b
    ref=a/b; delta=(bound_a+ref*bound_b)/(b-bound_b)
    for c,r in [(0,.5),(1,ref)]:
        batch=batches[k,:,c,:]
        residual=batch[:,3]-r*batch[:,4]; se=residual.std(ddof=1)/math.sqrt(32)
        assert c == 0 or (delta <= 1e-5 and delta*batch[:,4].mean() <= se/10)
        ts=residual.mean()/se
        rows.append(dict(pixel=k,channel=c,r=r,t=ts,z=norm.ppf(t.cdf(ts,31)),ratioBias=batch[:,5].mean()-r,
                         crossCheckBound=delta if c else 0,se=se,meanB=batch[:,4].mean()))
(root/'statistics.json').write_text(json.dumps(rows,indent=2)+'\n')
for c in (0,1):
    cases=[row for row in rows if row['channel']==c]
    print(c,'chisq',sum(row['z']**2 for row in cases),'max |t|',max(abs(row['t']) for row in cases))
print('sparse zero count',batches[:,:,2,6].sum(),'clamps/nonfinite',batches[:,:,:,7:].max())

assert np.isfinite(batches).all() and (batches[:,:,:,7:]==0).all()
assert batches[:,:,2,6].sum()>0
for c in [0,1]:
    selected=[r for r in rows if r['channel']==c]
    assert sum(r['z']**2 for r in selected)<=39.2524 and max(abs(r['t']) for r in selected)<=4
