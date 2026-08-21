import torch, torch.nn.functional as F

def soft_skel(x, iters=5):
    # x: [B,1,H,W] 0-1 prob
    skel = F.max_pool2d(x, 3, 1, 1)
    for _ in range(iters):
        skel = F.max_pool2d(skel, 3, 1, 1)
    # soft skeleton = opening - erosion approx
    return torch.clamp(skel, 0, 1)

def medical_tubule_loss(logits_4d, target_4d):
    # logits_4d: [N,1,H,W] raw logits, target_4d: [N,1,H,W] 0/1
    p = torch.sigmoid(logits_4d)
    y = target_4d.float()

    # Dice
    inter = (p*y).sum((2,3))
    dice = 1 - (2*inter + 1e-6)/(p.sum((2,3)) + y.sum((2,3)) + 1e-6)

    # clDice - only if we have true H,W > 32
    if p.shape[2] > 32:
        sp = soft_skel(p)
        sy = soft_skel(y)
        inter_s = (sp*sy).sum((2,3))
        cl = 1 - (2*inter_s + 1e-6)/(sp.sum((2,3)) + sy.sum((2,3)) + 1e-6)
    else:
        cl = dice*0 # fallback when we only have sampled points

    # Focal for borders
    bce = F.binary_cross_entropy_with_logits(logits_4d, y, reduction='none')
    pt = torch.exp(-bce)
    focal = (0.25 * (1-pt)**2 * bce).mean(dim=(2,3))

    return (focal.mean() + 0.6*dice.mean() + 0.4*cl.mean())
