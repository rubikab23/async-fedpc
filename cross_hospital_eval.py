import torch
import glob
import os
import argparse
from torch.utils.data import DataLoader

from hospital.model import CNN
from hospital.dataset import NPZDataset
from hospital.prototype import build_prototypes


def load_encoder(model, model_path, device):
    """Load only encoder weights (ignore classifier head)"""
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    state_dict = {k: v for k, v in state_dict.items() if "fc" not in k}
    model.load_state_dict(state_dict, strict=False)
    return model


def load_best_global_protos():
    """Load the latest global aggregated prototypes from server checkpoint."""
    checkpoints = glob.glob("global_models/async_checkpoint_*.pt")
    if not checkpoints:
        return None

    def extract_step(p):
        try:
            return int(os.path.basename(p).split("_")[-1].replace(".pt", ""))
        except:
            return -1

    latest = max(checkpoints, key=extract_step)
    protos = torch.load(latest, map_location="cpu", weights_only=True)
    return protos, latest


def evaluate(model_path, test_data_path, use_global_protos, source_data_path=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("[Cross-Hospital Evaluation]")
    print("----------------------------------")
    print(f"Model from      : {model_path}")
    print(f"Test dataset    : {test_data_path}")

    # Load model
    sd = torch.load(model_path, map_location=device, weights_only=True)
    num_classes = sd["fc.weight"].shape[0]
    model = CNN(num_classes=num_classes)
    model = load_encoder(model, model_path, device)
    model.to(device)
    model.eval()
    
    # Prototypes
    if use_global_protos:
        result = load_best_global_protos()
        if result is None:
            print("[WARN] No global checkpoint found. Falling back to source prototypes.")
            use_global_protos = False
        else:
            global_protos, ckpt_path = result
            print(f"Prototypes      : global checkpoint ({os.path.basename(ckpt_path)})")
            print(f"Classes covered : {sorted(global_protos.keys())}")
            print("----------------------------------")

    if not use_global_protos:
        if source_data_path is None:
            raise ValueError("--source is required when not using global prototypes.")
        print(f"Prototypes      : built from source ({source_data_path})")
        print("----------------------------------")
        train_dataset = NPZDataset(source_data_path)
        train_loader = DataLoader(train_dataset, batch_size=128, shuffle=False)
        print("\nBuilding source prototypes...")
        global_protos = build_prototypes(model, train_loader)
        for cls, proto in sorted(global_protos.items()):
            print(f"   class {cls} -> norm {proto.norm().item():.4f}")

    # Evaluate
    test_dataset = NPZDataset(test_data_path)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

    print("\nEvaluating on target hospital...")

    correct = 0
    total = 0
    skipped = 0

    with torch.no_grad():
        for x, _, yg in test_loader:
            x = x.to(device)

            _, feats = model(x, return_feat=True)

            for f, y in zip(feats, yg):
                y_int = int(y)

                # Skip samples whose class has no prototype at all
                if y_int not in global_protos:
                    skipped += 1
                    continue

                best_sim = -float("inf")
                best_class = None

                for cls, proto in global_protos.items():
                    sim = torch.cosine_similarity(
                        f.unsqueeze(0), proto.to(device).unsqueeze(0), dim=1
                    ).item()
                    if sim > best_sim:
                        best_sim = sim
                        best_class = cls

                if best_class == y_int:
                    correct += 1
                total += 1

    acc = 100.0 * correct / total if total > 0 else 0.0

    print("\nRESULT")
    print("----------------------------------")
    print(f"Samples evaluated : {total}")
    if skipped:
        print(f"Samples skipped   : {skipped}  (class not in prototypes)")
    print(f"Accuracy          : {acc:.2f}%")
    print("----------------------------------")

    return acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", type=str, required=True,
                        help="Path to saved hospital model (.pt)")
    parser.add_argument("--target", type=str, required=True,
                        help="Target hospital TEST/VAL dataset (.npz)")
    parser.add_argument("--source", type=str, default=None,
                        help="Source hospital TRAIN dataset (only needed without --global-protos)")
    parser.add_argument("--global-protos", action="store_true", default=True,
                        help="Use server's global aggregated prototypes (default: True)")
    parser.add_argument("--local-protos", dest="global_protos", action="store_false",
                        help="Use source-built local prototypes instead of global ones")

    args = parser.parse_args()

    evaluate(
        model_path=args.model,
        test_data_path=args.target,
        use_global_protos=args.global_protos,
        source_data_path=args.source,
    )