import sys,json,time,numpy as np,torch,gzip
sys.path.insert(0,'ORIGINAL_CODE_DIR')
import data
def rd(p): 
    b=gzip.open(p).read(); return np.frombuffer(b,np.uint8,offset=16).reshape(-1,28,28)
d='MNIST_IDX_DIR/'
np.savez('ORIGINAL_CODE_DIR/data_cache/mnist.npz',x_train=rd(d+'train-images-idx3-ubyte.gz'),x_test=rd(d+'t10k-images-idx3-ubyte.gz'))
import train as T, eval as E
from model import *
tr,te,src=data.load_all(); print(src)
pool=np.concatenate([tr[k] for k in tr])
torch.manual_seed(42); rng=np.random.default_rng(42)
nc=DriftCalUnroll(48,6,16,False)
params=list(nc.prox.parameters())+[nc.log_step_x]
opt=torch.optim.Adam(params,lr=2e-3); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,600)
for i in range(600):
    x,th=T.sample_batch(pool,rng,'cpu'); y=conv_fft(x,build_psf(th,nc.base_kernel,48,nc.second_kernel))
    y=y+float(rng.uniform(.005,.03))*torch.randn_like(x)
    l=((nc(y)-x)**2).mean(); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(params,1.); opt.step(); sch.step()
nc.eval()
m=DriftCalUnroll(48,6,16,True); sd=torch.load('ORIGINAL_CODE_DIR/driftcal.pt'); m.load_state_dict(sd); m.eval()
sh=DriftCalUnroll(48,6,16,False); sh.load_state_dict(sd,strict=False); sh.eval()
for name,n in [('shared-weights NoCal (paper)',sh),('independently trained NoCal',nc)]:
    r,_=E.evaluate(m,n,te,np.random.default_rng(42))
    for reg in ['none','mild','strong']:
        o=np.mean([r['main'][k][reg]['DriftCal-Unroll']['psnr'] for k in te]); b=np.mean([r['main'][k][reg]['DriftCal-NoCal']['psnr'] for k in te])
        print('##',name,reg,'ours %.2f nocal %.2f gain %.2f'%(o,b,o-b))
