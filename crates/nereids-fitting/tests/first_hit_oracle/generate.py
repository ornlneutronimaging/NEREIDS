"""Decimal oracle for conditional-binomial first-hit counts; no NEREIDS code."""
from decimal import Decimal, localcontext
import json
from pathlib import Path

cases=[]
with localcontext() as ctx:
    ctx.prec=450
    specifications=[(100,100,c,mu) for c in (0,1,50,99,100)
                    for mu in ('0.000000000001','0.01','69.31471805599453','100','5000','70000','100000')]
    specifications += [(100,20,10,'69.31471805599453'),(100,0,0,'100'),
                       (2**53,2**53,50,'50'),(100,100,0,'0')]
    specifications += [(n,n,c,str(Decimal.from_float(float(Decimal(lam)*n))))
                       for n in (100,2**53) for c in (n,n-1,n//2)
                       for lam in ('700','708','709','745','745.1','746')]
    for n,r,c,text in specifications:
        mu=Decimal(text);N,R,C=map(Decimal,(n,r,c))
        lam=mu/N;q=(-lam).exp();p=1-q
        dev=Decimal(0)
        if C: dev += C*((C/R).ln()-p.ln())
        if R-C: dev += (R-C)*(((R-C)/R).ln()+lam)
        score=(R-C-C*q/p)/N if C else R/N
        information=R*q/(N*N*p) if R and p else (Decimal('Infinity') if R else Decimal(0))
        root_information=information.sqrt()
        residual=score/root_information if root_information and root_information.is_finite() else Decimal(0)
        cases.append({'triggers':n,'risk':r,'count':c,'arrivals':text,
                      'half_deviance':format(dev,'.40g'),'score':format(score,'.40g'),'information':format(information,'.40g'),
                      'variance':format(R*p*q,'.40g'), 'root_information':format(root_information,'.40g'),
                      'residual':format(residual,'.40g')})
Path(__file__).with_name('cases.json').write_text(json.dumps(cases,indent=2)+'\n')

mixed=[]
with localcontext() as ctx:
    ctx.prec=100
    for prior_sd in (None,10):
        lo,hi=Decimal(1),Decimal(200)
        for _ in range(400):
            mu=(lo+hi)/2
            q=(-mu/100).exp();p=1-q
            gradient=2-Decimal(25)/mu-Decimal('0.5')/p
            if prior_sd is not None: gradient+=(mu-70)/Decimal(prior_sd)**2
            if gradient>0: hi=mu
            else: lo=mu
        mu=(lo+hi)/2;q=(-mu/100).exp();p=1-q
        information=1/mu+q/(100*p)
        if prior_sd is not None: information+=1/Decimal(prior_sd)**2
        mixed.append({'prior_sd':prior_sd,'arrivals':format(mu,'.40g'),'variance':format(1/information,'.40g')})
Path(__file__).with_name('mixed.json').write_text(json.dumps(mixed,indent=2)+'\n')

# Independent changes in the conditional likelihood, in arrivals per trigger.
import math
changes=[]
with localcontext() as ctx:
    ctx.prec=450
    specs=[(100000000,99999999,27.,28.),(100000000,99999999,28.,29.),
           (2**53,2**53,746.,747.),(2**53,2**53-1,746.,747.),
           (2**53,2**53,709.,709.5),(100,1,1e-320,1.),
           (100,0,0.,1.),(100,10,.1,.100000001),
           (100,50,math.log(2),math.log(2)+1e-7),
           (2**53,2**52,math.log(2),math.log(2)+1e-7),
           (100,30,.2,.5),(100,30,.2,.2000000001),(100,99,4.,5.),
           (100,1,1e-320,2e-320),(100,100,1e-320,2e-320),
           (100,1,1.,1.),(0,0,0.,1.)]
    for r,c,a,b in specs:
        A,B=Decimal(a),Decimal(b)
        delta=Decimal(r-c)*(B-A)
        if c: delta-=Decimal(c)*(((1-(-B).exp())/(1-(-A).exp())).ln())
        changes.append(dict(r=r,c=c,a=a,b=b,nll_change=format(delta,'.40g')))
Path(__file__).with_name('changes.json').write_text(json.dumps(changes,indent=2)+'\n')
