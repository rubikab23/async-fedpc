import torch
import torch.nn.functional as F
from hospital.config import EPOCHS

def train(model, loader, opt, scheduler=None, global_protos=None, lam=0.0):
    device = next(model.parameters()).device
    model.train()
    
    total_correct = 0
    total_samples = 0
    
    for epoch in range(EPOCHS):
        epoch_correct = 0
        epoch_total = 0
        
        for x, yl, yg in loader:
            x = x.to(device)
            yl = torch.tensor(yl, device=device)
            
            opt.zero_grad()
            out, feat = model(x, return_feat=True)
            
            # Label smoothing prevents overconfidence
            loss = F.cross_entropy(out, yl, label_smoothing=0.1)
            
            if global_protos is not None and len(global_protos) > 0:
                # Vectorized prototype loss — group by class, one tensor op per class
                proto_loss = torch.tensor(0.0, device=device)
                count = 0
                for cls_id, proto_tensor in global_protos.items():
                    # Find all samples in this batch belonging to this global class
                    mask = torch.tensor(
                        [int(y) == cls_id for y in yg], dtype=torch.bool, device=device
                    )
                    if mask.any():
                        cls_feats = feat[mask]  # (k, feat_dim)
                        proto = proto_tensor.to(device).unsqueeze(0).expand(cls_feats.size(0), -1)
                        cos_sim = F.cosine_similarity(cls_feats, proto, dim=1)
                        proto_loss = proto_loss + (1.0 - cos_sim).mean()
                        count += 1

                if count > 0:
                    loss = loss + lam * (proto_loss / count)
            
            loss.backward()
            opt.step()
            
            preds = out.argmax(1)
            epoch_correct += (preds == yl).sum().item()
            epoch_total += yl.size(0)
        
        total_correct = epoch_correct
        total_samples = epoch_total
    
    if scheduler is not None:
        scheduler.step()
    
    acc = 100.0 * total_correct / total_samples
    return acc
