import os
import glob
import torch
from torch.utils.data import DataLoader
from hospital.dataset import NPZDataset
from hospital.model import CNN

N_CLASSES = 8

def evaluate_global(global_protos, device="cpu"):
    # Find the most recent local model checkpoint from any hospital
    checkpoints = glob.glob("local_models/*.pt")
    if not checkpoints:
        print("⚠️ No local model checkpoint found — skipping global evaluation")
        return None

    latest = max(checkpoints, key=os.path.getmtime)
    sd = torch.load(latest, map_location=device, weights_only=True)
    num_classes = sd['fc.weight'].shape[0]
    model = CNN(num_classes=num_classes, device=device)
    model.load_state_dict(sd)
    model.to(device)
    model.eval()

    correct, total = 0, 0

    for h in ["hospital_1", "hospital_2", "hospital_3"]:
        test_path = f"fedpc_bloodmnist_npz/{h}/test.npz"
        if not os.path.exists(test_path):
            continue
            
        ds = NPZDataset(test_path)
        dl = DataLoader(ds, batch_size=64)

        with torch.no_grad():
            for x, _, yg in dl:
                x = x.to(device)
                _, feats = model(x, return_feat=True)
                
                for f, y in zip(feats, yg):
                    y_int = int(y)
                    
                    if y_int not in global_protos:
                        continue
                    
                    best_sim = -float('inf')
                    best_class = None
                    
                    for class_id, proto in global_protos.items():
                        proto = proto.to(device)
                        sim = torch.cosine_similarity(
                            f.unsqueeze(0), 
                            proto.unsqueeze(0), 
                            dim=1
                        ).item()
                        
                        if sim > best_sim:
                            best_sim = sim
                            best_class = class_id
                    
                    if best_class == y_int:
                        correct += 1
                    total += 1

    if total == 0:
        return None
        
    return 100.0 * correct / total