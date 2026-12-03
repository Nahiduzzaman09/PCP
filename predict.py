import argparse
import numpy as np
import torch
from PIL import Image
from PCP import PCP
from PH2Dataloader import make_transforms

a=argparse.ArgumentParser(); a.add_argument('--checkpoint',required=True); a.add_argument('--image',required=True); a.add_argument('--prior',help='Optional .npy vector of 8 probabilities'); args=a.parse_args()
ck=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
m=PCP(8,ck['args']['hidden_dim'],ck['args']['beta'],False); m.load_state_dict(ck['model']); m.eval()
x=make_transforms(224,False)(Image.open(args.image).convert('RGB')).unsqueeze(0)
p=None if args.prior is None else torch.tensor(np.load(args.prior),dtype=torch.float32)
if p is not None and (p.shape!=(8,) or not ((p>=0)&(p<=1)).all()): raise ValueError('Expected prior vector [8] in [0,1]')
with torch.no_grad(): print(m(x,p,sample=False)['probabilities'][0].tolist())
