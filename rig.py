from load import *
import struct,copy
# landmarks read off the front renders (left side): cx, shoulder, elbow, wrist, tip, hip, knee, ankle, neck_y, head_y, pelvis_y
LM={'kelly':(154,(183,101),(219,152),(256,200),(269,238),(173,225),(184,320),(192,418),92,76,210),
'leon':(462,(495,115),(538,165),(575,212),(595,242),(480,245),(495,340),(506,420),103,85,232),
'itachi':(771,(808,100),(848,160),(889,222),(910,245),(790,235),(800,335),(810,428),86,70,218),
'skyler':(1078,(1118,103),(1152,160),(1197,208),(1219,240),(1096,232),(1106,330),(1121,425),88,72,215)}
NAMES=['hips','spine','chest','neck','head']+[b+s for s in('.L','.R') for b in('shoulder','upperarm','forearm','hand','thigh','shin','foot')]
ix={n:i for i,n in enumerate(NAMES)}
PAR={'spine':'hips','chest':'spine','neck':'chest','head':'neck'}
for s in('.L','.R'):PAR.update({'shoulder'+s:'chest','upperarm'+s:'shoulder'+s,'forearm'+s:'upperarm'+s,'hand'+s:'forearm'+s,'thigh'+s:'hips','shin'+s:'thigh'+s,'foot'+s:'shin'+s})
def fit(k,i,P):
    V=np.concatenate([p['v'] for p in P]);mn,mx=V.min(0),V.max(0);h=mx[1]-mn[1];mid=(mn+mx)/2;s=560*.9/h
    cx,sh,el,wr,tip,hip,kn,an,ny,hy,py=LM[k]
    X=lambda px:(px/.8556-180-360*i)/s+mid[0];Y=lambda p:mid[1]-(p/.8556-280)/s
    x0=X(cx);sc=1.75/h;off=np.array([x0,mn[1],mid[2]])
    for p in P:p['v']=(p['v']-off)*sc
    V=(V-off)*sc
    def pt(px,p,r=.07):
        x,y=(X(px)-x0)*sc,(Y(p)-mn[1])*sc;m=np.hypot(V[:,0]-x,V[:,1]-y)<r
        z=(V[m,2].min()+V[m,2].max())/2 if m.any() else 0
        return np.array([x,y,z])
    J={'hips':pt(cx,py,.12),'spine':None,'chest':None,'neck':pt(cx,ny),'head':pt(cx,hy)}
    J['spine']=J['hips']*.65+J['neck']*.35;J['chest']=J['hips']*.35+J['neck']*.65
    E_={'hips':J['spine'],'spine':J['chest'],'chest':J['neck'],'neck':J['head'],'head':J['head']+[0,.2,0]}
    for sd,m in(('.L',1),('.R',-1)):
        f=np.array([m,1,1])
        a=dict(upperarm=pt(*sh),forearm=pt(*el),hand=pt(*wr),thigh=pt(*hip),shin=pt(*kn),foot=pt(*an,.05))
        a={n:v*f for n,v in a.items()};t=pt(*tip,.05)*f
        a['shoulder']=a['upperarm']*[.25,1,1]
        for n,v in a.items():J[n+sd]=v
        for b,c in(('shoulder','upperarm'),('upperarm','forearm'),('forearm','hand'),('thigh','shin'),('shin','foot')):E_[b+sd]=a[c]
        E_['hand'+sd]=t;E_['foot'+sd]=a['foot']*[1,0,1]+[0,.02,.14]
    return J,E_
def skin(k,P,J,E_):
    V=np.concatenate([p['v'] for p in P]);key,inv=np.unique(np.round(V,4),axis=0,return_inverse=True);inv=inv.ravel();Q=key;n=len(Q)
    R={'hips':.14,'spine':.14,'chest':.16,'neck':.06,'head':.11,'shoulder':.07,'upperarm':.07,'forearm':.06,'hand':.05,'thigh':.09,'shin':.07,'foot':.07}
    if k=='itachi':R.update(upperarm=.1,forearm=.12)
    x,y=Q[:,0],Q[:,1];D=np.zeros((n,len(NAMES)));allow=np.ones((n,len(NAMES)),bool)
    sx=abs(J['upperarm.L'][0])
    for i,b in enumerate(NAMES):
        a,c=J[b],E_[b];ab=c-a;t=np.clip((Q-a)@ab/(ab@ab),0,1);base=b.split('.')[0]
        D[:,i]=np.linalg.norm(Q-a-t[:,None]*ab,axis=1)-R[base]
        if '.' in b:
            m=1 if b.endswith('L') else -1
            if base in('upperarm','forearm','hand'):allow[:,i]=(m*x>sx*(.9 if base=='upperarm' else 1.25))&(y>E_['hand'+b[-2:]][1]-.12)
            elif base=='shoulder':allow[:,i]=(m*x>.03)&(y>J['chest'][1])
            else:allow[:,i]=(m*x>0)&(y<J['hips'][1]+.04)
        elif base in('hips','spine','chest'):allow[:,i]=y<J['head'][1]
    D[~allow]=9
    W=np.zeros_like(D);W[np.arange(n),D.argmin(1)]=1
    head=(y>J['head'][1]+.02)&(np.abs(x)<.25);W[head]=0;W[head,ix['head']]=1
    F=[];o=0
    for p in P:F.append(inv[p['f']+o]);o+=len(p['v'])
    F=np.concatenate(F);from scipy.sparse import coo_matrix
    e=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);A=coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),(n,n)).tocsr();A=((A+A.T)>0).astype(float)
    deg=np.maximum(np.asarray(A.sum(1)).ravel(),1)[:,None]
    for it in range(5):W=.5*W+.5*(A@W)/deg;W[~allow]=0;W[head]=0;W[head,ix['head']]=1
    if k=='itachi':  # long coat: follows the hips, leaning on the near-side leg, so it cannot split down the middle
        o=0
        for p in P:
            ids=np.unique(inv[o:o+len(p['v'])]);o+=len(p['v'])
            if np.ptp(Q[ids,1])>.8:
                c=ids[Q[ids,1]<J['hips'][1]];side=np.clip((np.abs(x[c])-.03)/.2,0,.6);W[c]=0;W[c,ix['hips']]=1-side
                for m,sd in((1,'.L'),(-1,'.R')):
                    j=(x[c]*m)>0;low=np.clip((J['shin'+sd][1]-y[c][j])/.3,0,.5);W[c[j],ix['thigh'+sd]]=side[j]*(1-low);W[c[j],ix['shin'+sd]]=side[j]*low
    bad=W.sum(1)<1e-6;W[bad,ix['hips']]=1
    top=np.argsort(-W,axis=1)[:,:4];w=np.take_along_axis(W,top,1);w/=w.sum(1)[:,None];top[w==0]=0
    return top[inv],w[inv]
# ---------- animation
def rx(a):c,s=np.cos(a),np.sin(a);return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def ry(a):c,s=np.cos(a),np.sin(a);return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def rz(a):c,s=np.cos(a),np.sin(a);return np.array([[c,-s,0],[s,c,0],[0,0,1]])
unit=lambda v:v/(np.linalg.norm(v)+1e-12)
def frame(d,p):d=unit(d);p=unit(p-d*(p@d));return np.stack([d,p,np.cross(d,p)],1)
class Pose:
    def __init__(s,J):s.J=J;s.L={n:np.eye(3) for n in NAMES};s.hip=np.zeros(3)
    def world(s,n):
        if n=='hips':return s.L[n],s.J[n]+s.hip
        R,p=s.world(PAR[n]);return R@s.L[n],p+R@(s.J[n]-s.J[PAR[n]])
    def ik(s,a,b,c,T,pole,rest):
        J=s.J;Rp=s.world(PAR[a])[0];P=s.world(a)[1];l1=np.linalg.norm(J[b]-J[a]);l2=np.linalg.norm(J[c]-J[b])
        d=T-P;L=np.clip(np.linalg.norm(d),abs(l1-l2)+.01,(l1+l2)*.999);u=unit(d);x=(l1*l1-l2*l2+L*L)/(2*L);q=unit(pole-u*(pole@u))
        E=P+u*x+q*np.sqrt(max(l1*l1-x*x,0));T=P+u*L
        Ra=frame(E-P,pole)@frame(J[b]-J[a],rest).T;Rb=frame(T-E,pole)@frame(J[c]-J[b],rest).T
        s.L[a]=Rp.T@Ra;s.L[b]=Ra.T@Rb;s.L[c]=Rb.T
CLIPS={'idle':(2,1),'walk':(1,1),'run':(.65,1),'sprint':(.55,1),'crouch_idle':(2,1),'crouch_walk':(1.2,1),'jump':(.8,0),'fall':(1,1),'aim':(2,1),'shoot':(.27,0),'reload':(2,0),'death':(1.4,0),'gun_run':(.65,1),'crawl':(1.1,1)}
def bump(u,a,b):return float(np.sin(np.pi*np.clip((u-a)/(b-a),0,1)))
def ease(u):u=np.clip(u,0,1);return u*u*(3-2*u)
def stride(J,name,u):
    from scipy.interpolate import PchipInterpolator as PI
    sp=name=='sprint';duty=.32 if sp else .36;z0,z1=(.13,-.40) if sp else (.11,-.34)
    lean=np.radians(15 if sp else 8);arm=np.radians(52 if sp else 38);pel=np.radians(9 if sp else 7);bob=.03 if sp else .035
    p=Pose(J);w=2*np.pi*u;L=p.L;p.hip=np.array([0,-(.075 if sp else .065)-bob*np.cos(2*(w-np.pi*duty)),0])
    L['hips']=ry(-pel*np.cos(w));L['spine']=rx(lean*.6);L['chest']=rx(lean*.4)@ry(1.9*pel*np.cos(w));L['head']=ry(-.9*pel*np.cos(w))@rx(-lean*.9)
    T=[0,.22,.48,.72,.9,1];Z=PI(T,[z1,z1-.07,.02,.36 if sp else .30,.24 if sp else .2,z0]);Y=PI(T,[.09,.42 if sp else .32,.46 if sp else .34,.47 if sp else .32,.16,0]);F=PI(T,[.85,1.1,.55,0,-.12,0])
    for sd,off,m in(('.L',0,1),('.R',.5,-1)):
        t=(u+off)%1
        if t<duty:
            k=t/duty;pitch=.85*max(0,(k-.55)/.45)**2;z=z0+(z1-z0)*k;y=.135*np.sin(pitch)
        else:
            k=(t-duty)/(1-duty);pitch=float(F(k));z=float(Z(k));y=float(Y(k))
        tgt=J['foot'+sd]+[0,y,z]
        p.ik('thigh'+sd,'shin'+sd,'foot'+sd,tgt,np.array([0,0,1.]),np.array([0,0,1.]));L['foot'+sd]=L['foot'+sd]@rx(pitch)
        a=rz(-m*.52);L['upperarm'+sd]=rx(m*arm*np.cos(w)+.05)@a;L['forearm'+sd]=a.T@rx(-np.radians(90))@a
    return p
GAIT={'run':dict(duty=.36,z0=.12,z1=-.36,lift=.36,knee=.30,fz=.30,bob=.035,lean=8,arm=.75,pelvis=.12,drop=.06),
      'sprint':dict(duty=.32,z0=.14,z1=-.42,lift=.46,knee=.50,fz=.36,bob=.03,lean=15,arm=1.1,pelvis=.16,drop=.07)}
def stride(J,name,u):
    from scipy.interpolate import PchipInterpolator as C
    g=GAIT[name];p=Pose(J);L=p.L;d=g['duty'];a=np.cos(2*np.pi*u);lean=np.radians(g['lean'])
    p.hip=np.array([0,-g['drop']-g['bob']*np.cos(4*np.pi*(u-d/2)),0])
    L['hips']=ry(-g['pelvis']*a);L['spine']=rx(lean*.6);L['chest']=rx(lean*.4)@ry(2*g['pelvis']*a)
    L['neck']=ry(-g['pelvis']*a);L['head']=rx(-lean)
    for m,sd,ph in((1,'.L',0),(-1,'.R',.5)):
        v=(u+ph)%1
        if v<d:  # stance: constant backward speed
            k=v/d;z=g['z0']+(g['z1']-g['z0'])*k;pitch=.75*ease((k-.6)/.4);y=.13*np.sin(pitch)
        else:
            t=[0,.22,.48,.72,.9,1];k=(v-d)/(1-d);toe=.13*np.sin(.75)
            z=float(C(t,[g['z1'],g['z1']-.04,-.04,g['fz'],g['z0']+.1,g['z0']])(k))
            y=float(C(t,[toe,g['lift'],g['lift']+.06,g['knee'],.08,0])(k))
            pitch=float(C(t,[.75,.9,.5,.05,-.05,0])(k))
        T=J['foot'+sd]+[0,y,z]
        p.ik('thigh'+sd,'shin'+sd,'foot'+sd,T,np.array([0,0,1.]),np.array([0,0,1.]))
        L['foot'+sd]=L['foot'+sd]@rx(pitch)
        out=-m*.5;L['upperarm'+sd]=rx(m*g['arm']*a-.05)@rz(out);L['forearm'+sd]=rz(-out)@rx(-1.57)@rz(out)
    return p
def pose(J,name,u):
    if name=='gun_run':
        p=stride(J,'run',u);p.L['spine']=rx(.17);p.L['chest']=rx(.12)@ry(.1*np.cos(2*np.pi*u));p.L['head']=rx(-.25)
        cy=p.world('chest')[1][1];b=.02*np.cos(4*np.pi*u)
        for sd,T,m in(('.L',(.07,cy-.04+b,.36),1),('.R',(-.14,cy-.2+b,.16),-1)):p.ik('upperarm'+sd,'forearm'+sd,'hand'+sd,np.array(T),np.array([m*.8,-1,-.3]),np.array([0,0,-1.]))
        return p
    if name=='crawl':
        p=Pose(J);w=2*np.pi*u;p.hip=np.array([0,.52-J['hips'][1],-.2]);p.L['hips']=rx(1.2);p.L['head']=rx(-1.0)
        for sd,m,ph in(('.L',1,0),('.R',-1,np.pi)):
            h=p.world('upperarm'+sd)[1]
            p.ik('upperarm'+sd,'forearm'+sd,'hand'+sd,np.array([m*.22,.07+.08*max(0,np.sin(w+ph)),h[2]+.12*np.cos(w+ph)]),np.array([m,0,-1.]),np.array([0,0,-1.]))
            p.ik('thigh'+sd,'shin'+sd,'foot'+sd,np.array([m*.13,.12,-.62-.12*np.cos(w+ph)]),np.array([0,-1,.4]),np.array([0,0,1.]))
        return p
    if name in GAIT:return stride(J,name,u)
    if name in('run','sprint'):return stride(J,name,u)
    p=Pose(J);w=2*np.pi*u;L=p.L;gun=name in('aim','shoot','reload')
    hipy=0;lean=0;feet={sd:J['foot'+sd].copy() for sd in('.L','.R')};arms={}
    loco={'walk':(.24,.09,.02,.05,.4,.25),'run':(.36,.2,.05,.18,.8,1.3),'sprint':(.46,.28,.06,.32,1.2,1.5),'crouch_walk':(.2,.08,.3,.35,.25,.7)}
    if name in loco:
        st,lift,drop,lean,swing,elbow=loco[name];hipy=-drop-.02+.025*np.cos(2*w)
        for sd,ph in(('.L',0),('.R',np.pi)):
            feet[sd]+=[0,lift*max(0,np.sin(w+ph)),st*np.cos(w+ph)];m=1 if sd=='.L' else -1
            arms[sd]=(swing*np.cos(w+ph),-elbow,-m*.4)
        L['chest']=ry(.09*np.sin(w))
    else:
        for m,sd in((1,'.L'),(-1,'.R')):arms[sd]=(0,-.15,-m*(.38+.02*np.sin(w)))
    if name=='idle':hipy=-.015+.008*np.sin(w);lean=.015*np.sin(w)
    if name=='crouch_idle':
        hipy=-.34+.008*np.sin(w);lean=.35;feet['.L'][2]+=.14;feet['.R'][2]-=.14
        for m,sd in((1,'.L'),(-1,'.R')):arms[sd]=(-.55,-.8,-m*.35)
    if name in('jump','fall'):
        t=1 if name=='fall' else bump(u,0,1);pre=bump(u,0,.3) if name=='jump' else 0
        hipy=-.18*pre;lean=.2*pre+.05
        for m,sd in((1,'.L'),(-1,'.R')):
            feet[sd]+=[0,(.28 if m>0 else .16)*t*(1-pre),(.12 if m>0 else -.1)*t]
            arms[sd]=(-.5*t,-.5,-m*(.38-(.45+.1*np.sin(w+m))*t))
    if gun:hipy=-.05;lean=.08;feet['.L'][2]+=.12;feet['.R'][2]-=.1
    if name=='death':
        buck=bump(u,0,.45);f=ease((u-.15)/.75);lean=.3*buck-.1*f
        hipy=-.2*buck*(1-f)-f*(J['hips'][1]-.16)
        L['hips']=rx(-1.52*f);L['neck']=rx(.25*f)
        for m,sd in((1,'.L'),(-1,'.R')):
            L['upperarm'+sd]=rz(m*.55*f-m*.38*(1-f))@rx(-.3*buck);L['forearm'+sd]=rx(-.3)
            L['thigh'+sd]=rx(-.5*buck*(1-f));L['shin'+sd]=rx(.9*buck*(1-f)+.12*f*(m>0))
        L['chest']=rx(lean);p.hip=np.array([0,hipy,0]);return p
    p.hip=np.array([0,hipy,0]);L['spine']=rx(lean*.6);L['chest']=rx(lean*.4)@L['chest'];L['head']=rx(-lean*.7)
    for sd in('.L','.R'):p.ik('thigh'+sd,'shin'+sd,'foot'+sd,feet[sd],np.array([0,0,1.]),np.array([0,0,1.]))
    if gun:
        cy=p.world('chest')[1][1];kick=bump(u,0,.6) if name=='shoot' else 0;r=ease(u/.15)*ease((1-u)/.15) if name=='reload' else 0
        R=np.array([-.09,cy-.02,.27-.05*kick]);Lh=np.array([.03,cy+.02,.44-.06*kick])
        if r:
            mag=np.array([-.02,cy-.2,.3]);belt=np.array([.2,J['hips'][1],.12]);pull=bump(u,.25,.75)
            Lh=Lh*(1-r)+(mag*(1-pull)+belt*pull)*r;R+=[0,-.06*r,-.02*r];L['head']=rx(.25*r)
        L['chest']=L['chest']@rx(-.06*kick)
        for sd,T,m in(('.L',Lh,1),('.R',R,-1)):p.ik('upperarm'+sd,'forearm'+sd,'hand'+sd,T,np.array([m*.6,-1,-.2]),np.array([0,0,-1.]))
    else:
        for sd,(sw,el,z) in arms.items():L['upperarm'+sd]=rx(sw)@rz(z);L['forearm'+sd]=rx(el)
    return p
def q(R):
    w=np.sqrt(max(0,1+np.trace(R)))/2
    if w>1e-3:v=np.array([R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]])/(4*w);r=np.r_[v,w]
    else:
        vals,vecs=np.linalg.eigh((R+np.eye(3))/2);r=np.r_[vecs[:,-1],0]
    return unit(r)
# ---------- export
def export(k,P,J,JI,WE,path):
    blob=bytearray();G=dict(asset={'version':'2.0'},scene=0,scenes=[{'nodes':[0,len(NAMES)]}],nodes=[],meshes=[{'name':k,'primitives':[]}],materials=[],textures=[],images=[],samplers=[{}],accessors=[],bufferViews=[],animations=[])
    def view(b,target=None):
        while len(blob)%4:blob.append(0)
        v={'buffer':0,'byteOffset':len(blob),'byteLength':len(b)}
        if target:v['target']=target
        blob.extend(b);G['bufferViews'].append(v);return len(G['bufferViews'])-1
    def acc(a,ct,ty,target=None,mm=False):
        d={5126:'<f4',5121:'u1',5125:'<u4'}[ct];a=np.ascontiguousarray(a,d);o={'bufferView':view(a.tobytes(),target),'componentType':ct,'count':len(a),'type':ty}
        if mm:o.update(min=np.atleast_1d(a.min(0)).tolist(),max=np.atleast_1d(a.max(0)).tolist())
        G['accessors'].append(o);return len(G['accessors'])-1
    for n in NAMES:
        t=J[n]-(J[PAR[n]] if n in PAR else 0);node={'name':n,'translation':t.tolist()};c=[ix[m] for m in NAMES if PAR.get(m)==n]
        if c:node['children']=c
        G['nodes'].append(node)
    G['nodes'].append({'name':k+'_mesh','mesh':0,'skin':0})
    ib=np.tile(np.eye(4),(len(NAMES),1,1))
    for i,n in enumerate(NAMES):ib[i,:3,3]=-J[n]
    G['skins']=[{'joints':list(range(len(NAMES))),'inverseBindMatrices':acc(ib.transpose(0,2,1).reshape(-1,16),5126,'MAT4'),'skeleton':0}]
    imgs={}
    def texture(path_):
        if path_ not in imgs:
            im=Image.open(path_).convert('RGBA');im.thumbnail((256,256));al=im.getextrema()[3][0]<250;o_=io.BytesIO();(im if al else im.convert('RGB')).save(o_,'PNG' if al else 'JPEG',quality=82);G['images'].append({'bufferView':view(o_.getvalue()),'mimeType':'image/png' if al else 'image/jpeg'});G['textures'].append({'source':len(G['images'])-1,'sampler':0});imgs[path_]=len(G['textures'])-1
        return imgs[path_]
    o=0
    for p in P:
        nv=len(p['v'])
        if 'mat' in p:
            m=copy.deepcopy(p['mat']);m.pop('extensions',None)
            def fix(d):
                for key,val in d.items():
                    if isinstance(val,dict):
                        if key.endswith('Texture'):
                            val['index']=texture(p['dir']+'/'+p['J']['images'][p['J']['textures'][val['index']]['source']]['uri']);val.pop('extensions',None)
                        else:fix(val)
            fix(m)
        else:m={'name':p['name'],'doubleSided':True,'pbrMetallicRoughness':{'baseColorTexture':{'index':texture(p['tex'])},'metallicFactor':0,'roughnessFactor':.9}}
        nr=p.get('n')
        if nr is None:
            _,inv=np.unique(np.round(p['v'],5),axis=0,return_inverse=True);inv=inv.ravel();a,b,c=(p['v'][p['f'][:,i]] for i in range(3));fn=np.cross(b-a,c-a);acc_=np.zeros((inv.max()+1,3))
            for i in range(3):np.add.at(acc_,inv[p['f'][:,i]],fn)
            nr=acc_[inv];nr/=np.linalg.norm(nr,axis=1)[:,None]+1e-12;nr[np.linalg.norm(nr,axis=1)<.5]=[0,1,0]
        G['materials'].append(m)
        G['meshes'][0]['primitives'].append({'material':len(G['materials'])-1,'indices':acc(p['f'].ravel(),5125,'SCALAR',34963),'attributes':{'POSITION':acc(p['v'],5126,'VEC3',34962,True),'NORMAL':acc(nr,5126,'VEC3',34962),'TEXCOORD_0':acc(p['uv'],5126,'VEC2',34962),'JOINTS_0':acc(JI[o:o+nv],5121,'VEC4',34962),'WEIGHTS_0':acc(WE[o:o+nv],5126,'VEC4',34962)}})
        o+=nv
    for name,(dur,loop) in CLIPS.items():
        N=int(round(dur*30))+1;t=np.linspace(0,dur,N);ps=[pose(J,name,u/dur) for u in t];ti=acc(t,5126,'SCALAR',mm=True);an={'name':name,'samplers':[],'channels':[],'extras':{'loop':bool(loop)}}
        def add(node,path_,data,ty):
            an['channels'].append({'sampler':len(an['samplers']),'target':{'node':node,'path':path_}});an['samplers'].append({'input':ti,'output':acc(data,5126,ty),'interpolation':'LINEAR'})
        for i,n in enumerate(NAMES):
            Q=np.array([q(p.L[n]) for p in ps])
            for f in range(1,N):
                if Q[f]@Q[f-1]<0:Q[f]*=-1
            add(i,'rotation',Q,'VEC4')
        add(0,'translation',np.array([J['hips']+p.hip for p in ps]),'VEC3');G['animations'].append(an)
    for key in('textures','images'):
        if not G[key]:del G[key]
    G['buffers']=[{'byteLength':len(blob)}];js=json.dumps(G).encode();js+=b' '*(-len(js)%4);blob+=b'\0'*(-len(blob)%4)
    open(path,'wb').write(struct.pack('<III',0x46546C67,2,28+len(js)+len(blob))+struct.pack('<II',len(js),0x4E4F534A)+js+struct.pack('<II',len(blob),0x004E4942)+bytes(blob))
if __name__=='__main__':
    import os;os.makedirs('out',exist_ok=True)
    for i,k in enumerate(MODELS):
        P=load(k)[0];J,E_=fit(k,i,P);JI,WE=skin(k,P,J,E_);export(k,P,J,JI,WE,f'out/player_rigged_{k}.glb');print('ok',k)
