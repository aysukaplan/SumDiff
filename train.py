import torch
import torch.nn as nn
import time
import os
import h5py
import numpy as np
import wandb

from diffusion.diffusion import *
from diffusion.models.temporalunet import TemporalUNet

class Traj_train_dataset:
    def __init__(self, dataset_path, n_diffusion_steps):
        self.dataset_path = dataset_path
        self.T = n_diffusion_steps
        
        self.h5_file = h5py.File(dataset_path, 'r')
        self.data = self.h5_file['hybrid_solutions'] 
        self.num_samples = self.data.shape[0]

        beta_start = 1e-4
        beta_end = 0.02
        self.betas = torch.linspace(beta_start, beta_end, self.T)
        self.alphas = 1. - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

    def generate_training_batch(self, batch_size):
        indices = np.random.choice(self.num_samples, size=batch_size, replace=False)
        indices.sort()

        x_0 = torch.tensor(self.data[indices], dtype=torch.float32)  # (B, 50, 7)

        t     = torch.randint(0, self.T, (batch_size,), dtype=torch.long)
        noise = torch.randn_like(x_0)

        sqrt_alpha_bar       = torch.sqrt(self.alphas_cumprod[t]).view(-1, 1, 1)
        sqrt_one_minus_alpha = torch.sqrt(1. - self.alphas_cumprod[t]).view(-1, 1, 1)

        x_t = sqrt_alpha_bar * x_0 + sqrt_one_minus_alpha * noise

        # ── Keep boundaries clean at every noise level ────────────────
        x_t[:, 0, :]  = x_0[:, 0, :]   # first waypoint always clean
        x_t[:, -1, :] = x_0[:, -1, :]  # last waypoint always clean

        return x_t, noise, t


# -------------- Setup & Hyperparameters -------------- #
device = "cuda:0" if torch.cuda.is_available() else "cpu"

traj_len = 50
T = 256 
steps = 50000 # for 2048 train for 20k or 50k
batch_size = 2048 # 2048 8192 
lr= 0.001 # 0.0001 for 2048, 0.0008 for 16384

dataset_path = '/datavolume/data/aysu/mpinets_hybrid_training_data/train/train.hdf5'
dataset = Traj_train_dataset(dataset_path=dataset_path, n_diffusion_steps=T)



model_dir = "/datavolume/data/aysu/mpinet_models/Model_weights/train_fixed_lr001_b2048/"
os.makedirs(model_dir, exist_ok=True)
model_name = os.path.join(model_dir, f"TemporalUNetModel{T}_N{traj_len}")

model_time_dim = 32
model_dims = (32, 64, 128, 256, 512, 512)
denoiser = TemporalUNet(model_name=model_name, input_dim=7, time_dim=model_time_dim,device=device, dims=model_dims) 
denoiser = denoiser.to(device)

optimizer = torch.optim.Adam(denoiser.parameters(), lr=lr)
loss_fn = nn.MSELoss()


# -------------- Weights & Biases Setup -------------- #
wandb_save_dir = '/datavolume/data/aysu/wandb_logs'
os.makedirs(wandb_save_dir, exist_ok=True)

number = 10
NAME = f"train_fixed_{batch_size}_{lr}_{steps}_{number}"
ID = f"{number}"

run = wandb.init(
    project='FKMP', 
    name=NAME, 
    id=ID,
    dir=wandb_save_dir
)

wandb.config.update({
    'max_steps': steps,
    'batch_size': batch_size,
    'Max number of timesteps in diffusion': T,
    'Trajectory length': traj_len,
    'State dimension': 7,
    'model type': "Temporal UNet",
    'model time dim': model_time_dim,
    'model dims': model_dims,
    'Dataset size': '3.27M'
})

# -------------- Training Loop -------------- #
loss_history = []
denoiser.train()

print("Starting training...")
start_time = time.time()

for step in range(steps):
    
    # 1. Forward process (Data loading & adding noise)
    X, Y_true, t = dataset.generate_training_batch(batch_size=batch_size)
    

    X = X.to(device).permute(0, 2, 1)
    Y_true = Y_true.to(device).permute(0, 2, 1)
    t = t.to(device)

    # 2. Model prediction
    Y_pred = denoiser(X, t)

    # 3. Backpropagation
    optimizer.zero_grad()
    loss = loss_fn(Y_pred, Y_true)
    loss.backward()
    optimizer.step()

    # 4. Logging
    current_loss = loss.item()
    loss_history.append(current_loss) 
    
    wandb.log({'step': step, 'loss': current_loss}) 

    # 5. Output to terminal
    if step % 10 == 0:
        print(f"\rStep {step}/{steps} | Current Loss: {current_loss:.6f}", end="")

    # 6. Checkpointing
    if step % 500 == 0 and step > 0:
        denoiser.save() 
        denoiser.save_checkpoint(step)

print("\nTraining Complete.")
total_time_seconds = time.time() - start_time
print(f"\nTraining Complete. Total time: {total_time_seconds / 3600:.2f} hours")