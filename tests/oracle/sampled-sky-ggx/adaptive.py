"""Independent theta/azimuth floor and (y,x) cube integrals with adaptive error estimates."""
from math import sin, cos, sqrt, pi
from scipy.integrate import quad

def reference(pixel):
    rot=pixel*pi/8
    theta=(pixel//4%2)*pi/4
    vx,vy,vz=-sin(theta)*sin(rot),sin(theta)*cos(rot),cos(theta)
    a2=(.3+.1*(pixel%4))**4
    def transport(x,y,z):
        vl=vx*x+vy*y+vz*z
        nh2=(z+vz)**2/(2*(1+vl))
        vh=sqrt((1+vl)/2)
        d=a2/(pi*(1+(a2-1)*nh2)**2)
        smith=.5/(z*sqrt(vz**2*(1-a2)+a2)+vz*sqrt(z*z*(1-a2)+a2))
        return z*d*smith*(.04+.96*(1-vh)**5)
    def nested(xbreak,ybreak,fn):
        total=error=0.
        for lo,hi in zip(xbreak,xbreak[1:]):
            max_inner_error=0.
            def inner(x):
                nonlocal max_inner_error
                edges=ybreak(x)
                s=e=0.
                for l,h in zip(edges,edges[1:]):
                    if h-l < 1e-12:
                        e += (h-l)*256/(2*vz*pi*a2)
                        continue
                    value,err=quad(lambda y:fn(x,y),l,h,epsabs=2e-12,epsrel=2e-12,limit=150)
                    s+=value
                    e+=err
                max_inner_error=max(e,max_inner_error)
                return s
            if hi-lo < 1e-12:
                error += (hi-lo)*2*pi*256/(2*vz*pi*a2)
                continue
            value,outer_error=quad(inner,lo,hi,epsabs=2e-12,epsrel=2e-12,limit=150)
            total+=value
            error+=outer_error+(hi-lo)*max_inner_error
        return total,error
    # Integrate each half of the sky separately; peak lies on a split boundary.
    def floor(phi,th):
        return sin(th)*transport(cos(phi)*sin(th),sin(phi)*sin(th),cos(th))
    split=sorted({0.,theta,pi/2})
    visible,e1=nested([rot-pi/2,rot,rot+pi/2],lambda _:split,floor)
    hidden,e2=nested([rot+pi/2,rot+pi,rot+3*pi/2],lambda _:split,floor)
    assert abs(visible/(visible+hidden)-.5)<1e-10
    # x,y are coordinates of +Z. One bilinearly filtered texel has a triangular
    # footprint on both axes. Split at every change of slope and wall crossing.
    cx,cy=7/16,3/16
    radius=1/8
    xs=[cx-radius,cx,cx+radius]
    ys=[cy-radius,cy,cy+radius]
    m,n=cos(rot),sin(rot)
    if abs(n)>1e-14:
        ys+= [-x*m/n for x in xs if cy-radius < -x*m/n < cy+radius]
    def xbreak(y):
        cut=-n*y/m if abs(m)>1e-14 else float('inf')
        return sorted([*xs,cut]) if xs[0]<cut<xs[-1] else xs
    def cap(y,x):
        z=1/sqrt(1+x*x+y*y)
        li=256*(1-abs(x-cx)/radius)*(1-abs(y-cy)/radius)
        return li*z**3*transport(x*z,y*z,z)
    bump,eb=nested(sorted(set(ys)),xbreak,cap)
    open_bump,eo=nested(sorted(set(ys)),xbreak,lambda y,x:cap(y,x) if m*x+n*y>0 else 0.)
    return visible+open_bump, visible+hidden+bump, e1+eo,e1+e2+eb
