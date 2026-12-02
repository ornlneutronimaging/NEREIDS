"""Independent single-level Breit-Wigner, free-gas velocity integral, Debye compound-Poisson and IC CDF oracle.
No NEREIDS functions generate the expected counts. Only the ENDF parameters are shared.
"""
import json
from pathlib import Path
import numpy as np
from scipy.special import roots_hermite, gammainc
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
P=Path(__file__).parent
iso=json.loads((P/'isotope.json').read_text()); ran=iso['ranges'][0]; group=ran['l_groups'][0]; res=group['resonances'][0]
A=iso['awr']; AG=group['awr']; ER=res['energy']; GN=res['gn']; GG=res['gg']; AP=ran['scattering_radius']
KB=8.617333262e-5; MN=1.67492749804e-27; EV=1.602176634e-19; HBAR=6.62607015e-34/(2*np.pi)
CLOCK=1e6*25*np.sqrt(MN/(2*EV)); DENSITY=0.0005

def sigma0(e):
    # k in 1/m; 1 barn = 1e-28 m^2. Single s-wave S-matrix with hard-sphere phase.
    k=np.sqrt(2*MN*EV*e)/HBAR*AG/(AG+1); phi=k*AP*1e-15
    gn=GN*np.sqrt(e/ER); width=gn+GG; d=e-ER
    g=(2*res['j']+1)/(2*(2*ran['target_spin']+1))
    return np.pi/k**2/1e-28*(4*np.sin(phi)**2+g*gn*(width*np.cos(2*phi)+2*d*np.sin(2*phi))/(d*d+width*width/4))

def gas(e,t,order=1024):
    x,w=roots_hermite(order); out=[]; u=np.sqrt(KB*t/A)
    for block in np.array_split(np.asarray(e),max(1,len(e)//1024)):
        v=np.sqrt(block[:,None])+u*x; q=v*v
        out.extend(np.sum(w*q*sigma0(q)*np.sign(v),axis=1)/(np.sqrt(np.pi)*block))
    return np.array(out)

def teff(t,theta):
    return 1.5*theta*quad(lambda x:x**3/np.tanh(theta*x/(2*t)),0,1,epsabs=1e-12)[0]

def lattice(e,t,theta=225.,h=0.0000625):
    # Exact compound-Poisson representation of Lamb's harmonic incoherent law.
    # Quadrature integrates the positive/negative one-phonon measures into h-spaced bins.
    n=1<<int(np.ceil(np.log2(2.048/h))); omd=KB*theta
    q=np.zeros(n); nodes,weights=np.polynomial.legendre.leggauss(16)
    for j in range(int(np.ceil(omd/h))+1):
        lo=max(0,(j-.5)*h); hi=min(omd,(j+.5)*h)
        if hi<=lo:continue
        om=(hi+lo)/2+(hi-lo)/2*nodes; w=(hi-lo)/2*weights
        rho_over_om=3*om/omd**3; occ=1/np.expm1(om/(KB*t))
        q[j]+=np.sum(w*rho_over_om*(occ+1));q[-j % n]+=np.sum(w*rho_over_om*occ)
    exponent=np.fft.fft(q)-q.sum(); eps=np.fft.fftfreq(n)*n*h
    ans=[]
    for en in e:
        r=en/A; mass=np.fft.ifft(np.exp(r*exponent)).real
        ans.append(np.dot(mass,sigma0(en+r-eps)))
    return np.array(ans)

def cdf(s,a,b,r):
    s=np.maximum(s,0.)
    # Gamma(shape=3,rate=a), plus a fraction followed by Exp(rate=b).
    f=gammainc(3,a*s)
    return f-r*np.exp(-b*s)*(a/(a-b))**3*gammainc(3,(a-b)*s)

def counts(fn,a,b,r,du=.025,level=1e6):
    edges=np.arange(810.,941.,1.)
    u=np.arange(600.+du/2,941.,du); e=(CLOCK/u)**2
    # Numerical integrate in flight time; beam is constant per microsecond.
    transmission=np.exp(-DENSITY*fn(e)); sample=[]; opened=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        w=(cdf(hi-u,a,b,r)-cdf(lo-u,a,b,r))*du
        sample.append(float(level*np.dot(w,transmission)));opened.append(float(level*w.sum()))
    return edges.tolist(),opened,sample

def main():
    cases=[]
    for theta in [None,225.]:
        for t in [100.,300.,600.,1200.]:
            grid=np.linspace(3.,9.5,13001 if theta is None else 6501)
            sigma=gas(grid,t) if theta is None else lattice(grid,t,theta,h=.00003125)
            edges,op,sa=counts(CubicSpline(grid,sigma),.7,.25,.15,du=.0125)
            model='gas' if theta is None else 'lattice'
            cases.append(dict(label=f'refined-{model}-{t:g}',true=t,theta=theta,
                edges=edges,open=[round(v) for v in op],sample=[round(v) for v in sa],
                alpha=.7,beta=.25,r=.15))
    (P/'counts.json').write_text('[\n'+',\n'.join(json.dumps(c,separators=(',', ':')) for c in cases)+'\n]\n')

if __name__=='__main__':main()
