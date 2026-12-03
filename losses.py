import torch
import torch.nn.functional as F

def pcp_loss(out, y, priors, groups=None, margin=1., kl_weight=.3, entropy_weight=0., triplet_weight=1., match_weight=1.):
    p, z = out['probabilities'], out['refined']
    zero = p.sum()*0
    terms = []
    for i in range(len(y)):
        pos = torch.where((y == y[i]) & (torch.arange(len(y), device=y.device) != i))[0]
        neg = torch.where(y != y[i])[0]
        if len(pos) and len(neg):
            j = pos[torch.randint(len(pos), (1,), device=y.device)].item()
            k = neg[torch.randint(len(neg), (1,), device=y.device)].item()
            terms.append(F.relu((z[i]-z[j]).norm() - (z[i]-z[k]).norm() + margin))
    triplet = torch.stack(terms).mean() if terms else zero
    match = F.cross_entropy(p @ priors.T, y)
    eps = 1e-6
    terms = []
    for k in y.unique():
        q = p[y == k].mean(0).clamp(eps, 1-eps)
        r = priors[k]
        if groups is not None:
            # Published Eq. 8: sum over supplied concept groups.
            terms.append(sum((torch.xlogy(r[g], r[g]) - r[g]*q[g].log()).sum() for g in groups))
        else:
            # Explicit binary KL fallback, not the original Eq. 8.
            terms.append((torch.xlogy(r,r)-r*q.log()+torch.xlogy(1-r,1-r)-(1-r)*torch.log1p(-q)).sum())
    kl = torch.stack(terms).mean()
    a = out['attention']
    entropy = -(a*a.clamp_min(eps).log()).sum(-1).mean() if a is not None else zero
    total = triplet_weight*triplet + match_weight*match + kl_weight*kl + entropy_weight*entropy
    return total, {'triplet':triplet,'match':match,'kl':kl,'entropy':entropy}
