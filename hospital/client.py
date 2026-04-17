import socket
import pickle
import sys
import torch
import os

from hospital.config import *
from hospital.model import CNN
from hospital.dataset import NPZDataset
from hospital.local_train import train
from hospital.prototype import build_prototypes
from hospital.logger import ClientLogger

hospital = sys.argv[1]
logger = ClientLogger(hospital)

ds = NPZDataset(f"fedpc_bloodmnist_npz/{hospital}/train.npz")
dl = torch.utils.data.DataLoader(ds, BATCH_SIZE, shuffle=True, num_workers=0)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = CNN(len(ds.classes), device=device)
# Use lower LR since backbone is pretrained — avoids overwriting learned features
opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
# Cosine annealing with warm restarts every 5 rounds for consistent convergence
scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=5, eta_min=1e-5)
os.makedirs("local_models", exist_ok=True)

sock = socket.socket()
sock.connect((SERVER_HOST, SERVER_PORT))

# Handshake
sock.sendall(pickle.dumps(hospital))
ack = pickle.loads(sock.recv(1024))
if ack != "ACK":
    raise RuntimeError("Server handshake failed")

global_protos = {}

for r in range(ROUNDS):
    # Full lambda strength by round 2 (was: 0.5 * round — too slow)
    lam = min(LAMBDA_PROTO, LAMBDA_PROTO * (r + 1) / 2)
    logger.round_start(r, ROUNDS, lam)

    acc = train(model, dl, opt, scheduler, global_protos, lam)
    logger.train_result(acc)

    model_path = f"local_models/{hospital}_round_{r}.pt"
    torch.save(model.state_dict(), model_path)
    logger.model_saved(model_path)

    # Build prototypes and log full weight detail before sending
    local_protos = build_prototypes(model, dl)
    logger.log_sending_protos(local_protos)

    sock.sendall(pickle.dumps(local_protos))

    # Receive and log full weight detail of what server returned
    global_protos = pickle.loads(sock.recv(10_000_000))
    logger.log_received_protos(global_protos)

    # Log per-class drift: how far did the server move each prototype?
    logger.log_proto_delta(local_protos, global_protos)

sock.close()
logger.training_complete()