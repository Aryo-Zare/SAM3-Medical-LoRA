

# %% loss

# test the loss function.

import os
import sys
from pathlib import Path
import torch

# %%% file location

# Ensure Python knows where this file ( medical_losses.py ) lives (Spyder-safe)

if '__file__' in globals():
    current_dir = Path(__file__).resolve().parent
else:
    # Fallback for Spyder's interactive IPython console
    current_dir = Path(r"C:\CODE\SAM3_LORA\SAM3\TRAIN\LOSS")

if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

# %%% check working directory

# after running the above cell !
pwd
    # Out[26]: 'C:\\Users\\User'

current_dir
    # Out[27]: WindowsPath('C:/CODE/SAM3_LORA/SAM3/TRAIN/LOSS')


sys.path
    # Out[28]: 
    # ['C:\\CODE\\SAM3_LORA\\SAM3\\TRAIN\\LOSS',
    #  '',
    #  'C:\\Users\\User\\miniconda3\\envs\\env_6\\python312.zip',
    #  'C:\\Users\\User\\miniconda3\\envs\\env_6\\DLLs',
    #  'C:\\Users\\User\\miniconda3\\envs\\env_6\\Lib',
    #  'C:\\Users\\User\\miniconda3\\envs\\env_6',
    #  'C:\\Users\\User\\miniconda3\\envs\\env_6\\Lib\\site-packages',
    #  '__editable__.sam3-0.1.0.finder.__path_hook__',
    #  'C:\\Users\\User\\miniconda3\\envs\\env_6\\Lib\\site-packages\\win32',
    #  'C:\\Users\\User\\miniconda3\\envs\\env_6\\Lib\\site-packages\\win32\\lib',
    #  'C:\\Users\\User\\miniconda3\\envs\\env_6\\Lib\\site-packages\\Pythonwin']

# %%% medical_losses.py

# Import your custom loss function.

from medical_losses import medical_tubule_loss


# %%%'

# =====================================================================
# 1. VERIFY GPU HARDWARE
# =====================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running unit test on device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

# =====================================================================
# 2. GENERATE SYNTHETIC DATA (2 crops of 1024x1024)
# =====================================================================
# p: Simulated model raw logits (requires_grad=True to test backpropagation)
# y: Simulated ground-truth binary masks (0 or 1)
p = torch.randn(2, 1, 1024, 1024, device=device, requires_grad=True)
y = torch.randint(0, 2, (2, 1, 1024, 1024), device=device).float()

print(f"Prediction tensor shape: {p.shape} | Ground-truth tensor shape: {y.shape}")

# =====================================================================
# 3. FORWARD PASS (Loss Calculation)
# =====================================================================
loss = medical_tubule_loss(p, y)
print(f"--> Forward Pass OK! Total Loss: {loss.item():.4f}")

# =====================================================================
# 4. BACKWARD PASS (Gradient Check)
# =====================================================================
# This confirms the optimizer will be able to update model weights
loss.backward()

if p.grad is not None and not torch.isnan(p.grad).any():
    print(f"--> Backward Pass OK! Gradients successfully computed (Max grad: {p.grad.abs().max().item():.4f})")
    print("\n[SUCCESS] Your custom medical loss function is fully functional and ready for training!")
else:
    print("\n[WARNING] Gradients contain NaN values or were not computed.")

# %%% out

    # Running unit test on device: cuda (NVIDIA RTX PRO 5000 Blackwell Generation Laptop GPU)
    # Prediction tensor shape: torch.Size([2, 1, 1024, 1024]) | Ground-truth tensor shape: torch.Size([2, 1, 1024, 1024])
    # --> Forward Pass OK! Total Loss: 0.4004
    # --> Backward Pass OK! Gradients successfully computed (Max grad: 0.0000)
    
    # [SUCCESS] Your custom medical loss function is fully functional and ready for training!

# %%'

from train_sam3_lora_native import SAM3TrainerNative
trainer = SAM3TrainerNative("configs/full_lora_config.yaml")
trainer.train()


# %%




