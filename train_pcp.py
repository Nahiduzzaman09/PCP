import argparse, random, json
import numpy as np
import torch
from sklearn.metrics import f1_score
from PCP import PCP
from losses import pcp_loss
from PH2Dataloader import build_dataloaders

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    pred, true = [], []
    for x,c,y in loader:
        pred.append((model(x.to(device))['probabilities'] >= .5).cpu().numpy())
        true.append(c.numpy())
    p,c = np.concatenate(pred), np.concatenate(true)
    if not np.isin(c,[0,1]).all():
        raise ValueError('Evaluation concepts must be binary')
    return {'accuracy':float((p==c).mean()), 'macro_f1':float(f1_score(c,p,average='macro',zero_division=0))}

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--fold-json',required=True); a.add_argument('--prior',required=True)
    a.add_argument('--groups',help='JSON list of concept-index groups for published Eq. 8')
    a.add_argument('--fold',default='0'); a.add_argument('--seed',type=int,default=0)
    a.add_argument('--epochs',type=int,default=200); a.add_argument('--batch-size',type=int,default=32)
    a.add_argument('--workers',type=int,default=4); a.add_argument('--lr',type=float,default=5e-4)
    a.add_argument('--beta',type=float,default=1.); a.add_argument('--margin',type=float,default=1.)
    a.add_argument('--hidden-dim',type=int,default=512); a.add_argument('--kl-weight',type=float,default=.3)
    a.add_argument('--entropy-weight',type=float,default=0.); a.add_argument('--output',default='pcp.pt')
    a.add_argument('--no-pretrained',action='store_true')
    args=a.parse_args(); random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train,val,test=build_dataloaders(args.fold_json,fold=args.fold,batch_size=args.batch_size,num_workers=args.workers,return_test=True,pin_memory=device.type=='cuda')
    priors=torch.as_tensor(np.load(args.prior),dtype=torch.float32,device=device)
    if priors.ndim!=2 or priors.shape[1]!=8 or not torch.isfinite(priors).all() or not ((priors>=0)&(priors<=1)).all():
        raise ValueError('Expected finite prior matrix [K,8] in [0,1]')
    labels=[int(i['class_id']) for i in train.dataset.items+val.dataset.items+test.dataset.items]
    if min(labels)<0 or max(labels)>=len(priors): raise ValueError('Class IDs must index prior rows')
    groups=json.load(open(args.groups)) if args.groups else None
    if groups is not None and sorted(j for g in groups for j in g)!=list(range(8)): raise ValueError('Groups must partition concept indices 0..7')
    print('KL mode:', 'published grouped Eq. 8' if groups else 'binary KL fallback')
    model=PCP(8,args.hidden_dim,args.beta,not args.no_pretrained).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=args.lr)
    best=float('inf')
    for epoch in range(args.epochs):
        model.train(); total=0.; n=0
        for x,_,y in train:
            x,y=x.to(device),y.to(device); opt.zero_grad()
            loss,_=pcp_loss(model(x,priors[y]),y,priors,groups,args.margin,args.kl_weight,args.entropy_weight)
            loss.backward(); opt.step(); total+=loss.item()*len(y); n+=len(y)
        # Label-free checkpoint selection: validation weak objective, no concept labels.
        model.eval(); v=0.; count=0
        with torch.no_grad():
            for x,_,y in val:
                x,y=x.to(device),y.to(device)
                loss,_=pcp_loss(model(x,priors[y],sample=False),y,priors,groups,args.margin,args.kl_weight,args.entropy_weight)
                v+=loss.item()*len(y); count+=len(y)
        v/=count
        print(f'Epoch {epoch+1}: train={total/n:.5f} val_weak={v:.5f}')
        if v<best:
            best=v; torch.save({'model':model.state_dict(),'args':vars(args),'priors':priors.cpu()},args.output)
    model.load_state_dict(torch.load(args.output,map_location=device,weights_only=True)['model'])
    print('VAL:',evaluate(model,val,device)); print('TEST:',evaluate(model,test,device))
if __name__=='__main__': main()
