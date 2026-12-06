"""Integrate the red GGX lobe of the tilted coat fixture in solid angle."""
import math
import numpy as np
from scipy.special import roots_legendre


def open_fraction(p, theta, order):
    # The tangent is world X, N=(0,1,2)/sqrt(5). In local coordinates the
    # geometric horizon is 2*mu = sqrt(1-mu^2)*sin(phi).
    q, weights = roots_legendre(order)
    ax, ay = 2*p*p, p*p/2
    vy, vz = math.sin(theta), math.cos(theta)
    smith_v = math.hypot(ay*vy, vz)
    total = visible = 0.
    for quadrant in range(4):
        phi = (quadrant + (q+1)/2) * math.pi/2
        for azimuth, wp in zip(phi, weights*math.pi/4):
            cp, sp = math.cos(azimuth), math.sin(azimuth)
            horizon = max(0., sp/math.sqrt(4+sp*sp))
            for lo, hi in [(0., horizon), (horizon, 1.)]:
                mu = lo+(hi-lo)*(1+q)/2
                radius = np.sqrt(1-mu*mu)
                x, y = radius*cp, radius*sp
                vl = vy*y+vz*mu
                norm2 = 2*(1+vl)
                ndf = norm2**2/(math.pi*ax*ay*((x/ax)**2+((y+vy)/ay)**2+(mu+vz)**2)**2)
                smith_l = np.sqrt((ax*x)**2+(ay*y)**2+mu*mu)
                fresnel = .04+.96*(1-np.sqrt((1+vl)/2))**5
                value = wp*(hi-lo)/2 * (weights @ (mu*ndf*fresnel*.5/(mu*smith_v+vz*smith_l)))
                total += value
                if lo == horizon:
                    visible += value
    return visible/total


if __name__ == '__main__':
    for theta in [0., math.pi/4]:
        for p in [.3,.4,.5,.6]:
            value = open_fraction(p,theta,128)
            assert abs(value-open_fraction(p,theta,256)) < 1e-6
            print(f'{value:.9f}')
