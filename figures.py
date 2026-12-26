"""Run locally with Python 3, NumPy and Matplotlib. All grids are periodic."""
import os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['MPLCONFIGDIR'] = os.environ['XDG_CACHE_HOME'] = str(Path.cwd()/'.figcache')
os.environ['SOURCE_DATE_EPOCH'] = '1796083200'
import numpy as np
import matplotlib as mpl
mpl.use('pdf')
import matplotlib.pyplot as plt
mpl.rcParams.update({'font.family':'DejaVu Serif','mathtext.fontset':'dejavuserif','font.size':9, 'axes.spines.top':False,'axes.spines.right':False,
                     'axes.axisbelow':True, 'pdf.fonttype':42, 'lines.linewidth':1.5,
                     'axes.labelcolor':'black','xtick.color':'black','ytick.color':'black'})
blue, red, gray = 'steelblue','firebrick','darkslategray'

def check(name, value, limit):
    print(f'{name}: {value:.12g} (tolerance {limit:g})')
    if not np.isfinite(value) or value > limit:
        raise ArithmeticError(name)
def save(name, cols, rows, fig):
    np.savetxt(name+'.csv',rows,delimiter=',',header=cols,comments='',fmt='%.15g')
    for ax in fig.axes:
        ax.grid(axis='y',lw=.4,color='.85')
    fig.tight_layout(pad=.45,w_pad=1.4)
    fig.savefig(name+'.pdf')
    plt.close(fig)

def sphere(d,N,t):
    k = 2*np.pi*np.arange(N)/N
    c = np.meshgrid(*([np.cos(k)]*d),indexing='ij')
    s = np.meshgrid(*([np.sin(k)]*d),indexing='ij')
    m = d-sum(c)-t*t
    r = np.sqrt(m*m+t*t*sum(x*x for x in s))
    # det [h, d1 h,...,dd h], expanded without dividing by cosines
    det = m*np.prod(c,axis=0)
    for i in range(d):
        det -= s[i]**2*np.prod(c[:i]+c[i+1:],axis=0)
    area = {2:4*np.pi,3:2*np.pi**2}[d]
    deg = (2*np.pi)**d/area*np.mean(t**d*det/r**(d+1))
    return deg, [m/r]+[t*x/r for x in s]

def degrees():
    fig,axs=plt.subplots(1,2,figsize=(6,2.1))
    rows=[]
    for ax,d in zip(axs,(2,3)):
        for t,col,pt in [(1,blue,'o'),(.55,red,'s')]:
            ns=[6,8,10,12,16,20,24,28,32]
            vals=[sphere(d,N,t)[0] for N in ns]
            rows.extend((d,t,N,y) for N,y in zip(ns,vals))
            ax.semilogy(ns,np.maximum(np.abs(np.array(vals)+1),1e-15),pt+'-',ms=3,c=col,label=f't = {t}')
            check(f'degree error d={d}, t={t}', abs(vals[-1]+1), 5e-9)
        ax.set(xlabel='mesh side N',ylabel=r'$|\mathrm{degree}_N+1|$', title=f'd = {d}')
        ax.legend(frameon=False,fontsize=8)
    save('degrees','dimension,t,N,degree',rows,fig)

def tails():
    # Tr(U_q^* U_q) = 2 sum_{j=0}^3 |v_{j,q}|^2 by Pauli orthogonality.
    N=32
    v=sphere(3,N,1)[1]
    w=2*sum(abs(np.fft.fftn(x,norm='forward'))**2 for x in v)
    q=np.fft.fftfreq(N)*N
    r=np.sqrt(sum(x*x for x in np.meshgrid(q,q,q,indexing='ij')))
    assert abs(w.sum()-2)<1e-12
    fig,(a,b)=plt.subplots(1,2,figsize=(6.1,2.15))
    rows=[]
    Ls=2**np.arange(7)
    for p,c in [(2,red),(3,blue)]:
        m=[]
        for L in Ls:
            weighted=w*(r*L)**p/L**3
            m.append(weighted.sum())
            tails_at_L = [weighted[r*L>R].sum() for R in range(129)]
            assert np.all(np.diff(tails_at_L) <= 1e-13)
            rows.extend((p,L,R,m[-1],tail) for R,tail in enumerate(tails_at_L))
        print('base moment',p,m[0])
        check(f'scaling p={p}',np.max(abs(m*Ls.astype(float)**(3-p)-m[0])),1e-12)
        a.loglog(Ls,m,'o-',color=c,ms=3,label=f'p = {p}',base=2)
    for L,c,style in zip([64,16,4,1],['indigo',blue,red,gray],[':', '-.', '--','-']):
        data=[x for x in rows if x[0]==3 and x[1]==L]
        b.step([x[2] for x in data],[x[4]/x[3] for x in data],where='post',
               c=c,ls=style,label=f'L = {L}')
    a.set(xlabel='spacing L',ylabel='averaged moment',xticks=Ls,xticklabels=Ls)
    b.set(xlabel='integer cutoff R',ylabel='fraction beyond R',ylim=(-.04,1.05),
          xscale='symlog',xlim=(0,128),xticks=[0,1,4,16,64,128],xticklabels=[0,1,4,16,64,128])
    for ax in (a,b): ax.legend(frameon=False,fontsize=8)
    save('tails','p,L,R,moment,tail',rows,fig)

X=np.array([[0,1],[1,0]],complex)
Y=np.array([[0,-1j],[1j,0]])
Z=np.diag([1.,-1.])
I=np.eye(2)
T=[(-Z-1j*j)/2 for j in (X,Y)]
def chain(length,beta):
    A=np.eye(length+1,k=1)
    d=np.eye(length+1)-beta*(A+A.T)
    g=np.linalg.inv(d)[0,-1]
    assert g>=beta**length*(1-1e-13)
    return d,g

def transfer():
    # Actual distance two. Two banks on each of two directed coarse bonds.
    # Endpoints at the positive cell boundary live in the next physical cell.
    lam=2.e-6
    def bank(beta):
        d,g=chain(2,beta)
        return np.kron(np.eye(2),np.kron(d,I)),np.sqrt(lam/g)
    old,new=bank(1/32),bank(1/64)
    D=np.kron(np.diag([1,0]),old[0])+np.kron(np.diag([0,1]),new[0])
    inv=np.linalg.inv(D)
    def matrix(k,theta,wrong=False):
        B=np.zeros((2,24),complex)
        corr=np.zeros((2,2),complex)
        for i,scale in enumerate((np.cos(theta)*old[1],np.sin(theta)*new[1])):
            for j in range(2):
                u=i*12+j*6
                for off,F in [(0,I),(4,-np.exp(-1j*k[j])*(T[j] if wrong else T[j].conj().T))]:
                    v=u+off
                    B[:,v:v+2]=scale*F
                    corr+=scale**2*inv[v,v]*F@F.conj().T
        A=lam*Z+corr
        H=np.block([[A,B],[B.conj().T,D]])
        h=Z*(1-sum(np.cos(k)))+X*np.sin(k[0])+Y*np.sin(k[1])
        return H,np.linalg.norm((A-B@inv@B.conj().T)/lam-h,2)
    assert matrix([1,2],.3,True)[1]>1
    fig,(a,b)=plt.subplots(1,2,figsize=(6.1,2.12))
    rows=[]
    for N in (8,14):
        for t in np.linspace(0,1,11):
            psi=np.zeros((N,N,26),complex)
            err=0
            for ix in np.ndindex(N,N):
                H,e=matrix(2*np.pi*np.array(ix)/N,t*np.pi/2)
                err=max(e,err)
                en,V=np.linalg.eigh(H)
                assert en[0]<0<en[1]
                psi[ix]=V[:,0]
            def link(j):
                z=np.sum(psi.conj()*np.roll(psi,-1,axis=j),axis=-1)
                assert abs(z).min()>.5
                return z/abs(z), abs(z).min()
            (u,min_x),(v,min_y)=link(0),link(1)
            flux=np.angle(u*np.roll(v,-1,axis=0)*np.conj(v*np.roll(u,-1,axis=1)))
            ch=-flux.sum()/(2*np.pi)
            weights=np.mean(abs(psi)**2,axis=(0,1))
            rows.append([N,t,ch,err,weights[2:14].sum(),weights[14:].sum(),
                         abs(flux).max(),min(min_x,min_y)])
    r=np.array(rows)
    check('scaled Schur operator norm',r[:,3].max(),1e-11)
    check('Chern error',abs(r[:,2]+1).max(),3e-15)
    check('maximum absolute phase',r[:,6].max(),.324)
    print('minimum overlap',r[:,7].min())
    r=r[r[:,0]==14]
    for j,c,m,name in [(4,blue,'o','old'),(5,red,'s','new')]:
        a.plot(r[:,1],r[:,j],m+'-',color=c,label=name,ms=3)
    a.set(xlabel=r'$2\theta/\pi$',ylabel='mean auxiliary weight')
    a.legend(frameon=False)
    b.plot(r[:,1],r[:,7],'o-',ms=3,c=blue)
    b.set(xlabel=r'$2\theta/\pi$',ylabel='minimum link modulus')
    b.ticklabel_format(axis='y',useOffset=False)
    save('transfer','N,angle_fraction,chern,operator_norm_S_over_lambda_minus_h,old_weight,new_weight,max_phase,min_overlap',rows,fig)
    # Compare the occupied spectral projection derivative with a direct
    # centered difference. Vary the energy scale, keeping the routes fixed.
    rows=[]
    k=np.array([.7,-1.1])
    for lam in [2e-6,2e-7,2e-8]:
        old,new=bank(1/32),bank(1/64)
        for angle in [0,np.pi/4,np.pi/2]:
            H,_=matrix(k,angle)
            en,V=np.linalg.eigh(H)
            assert en[0]<0<en[1]
            u=V[:,0]
            for e in np.eye(2):
                # The only k-dependence is through first harmonics.
                hp=(matrix(k+e*np.pi/2,angle)[0]-matrix(k-e*np.pi/2,angle)[0])/2
                coupling=np.einsum('ij,ik,k->j',V[:,1:].conj(),hp,u)
                du=np.einsum('ij,j->i',V[:,1:],coupling/(en[0]-en[1:]))
                dp=np.outer(du,u.conj())+np.outer(u,du.conj())
                def projection(q):
                    v=np.linalg.eigh(matrix(q,angle)[0])[1][:,0]
                    return np.outer(v,v.conj())
                step=.001
                err=np.linalg.norm(dp-(projection(k+step*e)-projection(k-step*e))/(2*step))
                assert np.linalg.matrix_rank(dp,tol=1e-9)<=2
                rows.append([lam,angle,np.argmax(e),np.linalg.norm(dp),err])
    np.savetxt('derivatives.csv',rows,delimiter=',',comments='',
               header='lambda,angle,axis,HS_norm,HS_difference')
    check('maximum derivative norm',np.max(rows,axis=0)[3],.62)
    check('projection difference error',np.max(rows,axis=0)[4],5.5e-6)

def chiral_test():
    # Dense unitary on a 3^3 torus at the start of stage zero.
    N=3
    v=sphere(3,N,1)[1]
    symbol=sum(w[...,None,None]*s for w,s in zip(v,[I,1j*X,1j*Y,1j*Z]))
    kernel=np.fft.fftn(symbol,axes=(0,1,2),norm='forward')
    sites=np.array(list(np.ndindex(N,N,N)))
    qr=(sites[None,:,:]-sites[:,None,:])%N
    n=2*N**3
    U=kernel[tuple(qr.transpose(2,0,1))].transpose(0,2,1,3).reshape(n,n)
    assert np.linalg.norm(np.einsum('ji,jk->ik',U.conj(),U)-np.eye(n))<1e-12
    rng=np.random.default_rng(71)
    # Restrict a dyadic assignment with G1 = 2Z^3, G2 = (2,2,2)+4Z^3.
    m=(sites%2==0).all(axis=1).astype(int)+(sites==2).all(axis=1).astype(int)
    D=np.exp(-1)/8*(1+(.5+rng.random(n)/4)*2.**(-np.repeat(m,2)))
    UD=U*D
    O=np.zeros_like(U)
    H=-np.block([[O,UD.conj().T],[UD,O]])
    E,W=np.linalg.eigh(H)
    assert np.max(abs(E-np.sort(np.r_[-D,D])))<1e-13
    rows=[]
    for name,f in [('negative',lambda x:(x<0).astype(float)),
                   ('oscillatory',lambda x:np.exp(112j*x)),
                   ('interval',lambda x:((x>.05)&(x<.07)).astype(float))]:
        a,b=(f(-D)+f(D))/2,(f(-D)-f(D))/2
        bottom=np.einsum('ij,j,kj->ik',U,a,U.conj())
        calc=np.block([[np.diag(a),b[:,None]*U.conj().T],[U*b,bottom]])
        err=np.linalg.norm(calc-np.einsum('ij,j,kj->ik',W,f(E),W.conj()))
        check(f'chiral {name}',err,2e-13)
        rows.append([name,err])
    np.savetxt('functional_calculus.csv',rows,fmt='%s',delimiter=',',comments='',
               header='function,HS_difference')
    print('dense chiral residuals',rows)

def ordering():
    fig,(a,b)=plt.subplots(1,2,figsize=(6,2.1))
    rng=np.random.default_rng(31)
    rows=[]
    for m,c in zip(range(4),(gray,blue,red,'indigo')):
        for j,u in enumerate(rng.random(4)):
            start=1+2.**(-m)*(.5+u/4)
            end=start if m==0 else np.exp(-1)/8*(1+2.**(1-m)*(.5+u/4))
            a.plot([0,1],[start,end],c=c,lw=1,label=f'm = {m}' if j==0 else None)
            b.plot([0,1],[start,end],c=c,lw=1)
            rows.append([m,u,start,end])
    a.set(xlabel='shrink fraction',ylabel=r'$D_j/\lambda_0$',xlim=(0,1))
    a.legend(frameon=False,fontsize=7,loc='lower left')
    ordered=np.array(sorted(rows,key=lambda row:row[2]))
    gap=np.diff(ordered[:,2:],axis=0).min()
    print('minimum adjacent endpoint gap',gap)
    assert gap>0
    b.set(xlabel='shrink fraction',ylabel=r'$D_j/\lambda_0$',xlim=(.985,1),ylim=(.045,.1))
    b.ticklabel_format(style='plain',useOffset=False)
    save('ordering','retirement,mark,start,end',rows,fig)
if __name__=='__main__':
    degrees()
    tails()
    transfer()
    ordering()
    chiral_test()
