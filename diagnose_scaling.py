# diagnose_scaling.py
# Measures the TRUE val AUC and TRUE evasion rate by feeding bst the same
# scaling it was trained on (StandardScaled), with NO second MinMax layer.
# Requires nothing to be retrained. Run from the same folder as CGAN.py.

import numpy as np, torch, joblib, os
import torch.nn as nn
from sklearn.metrics import roc_auc_score

ART = "artifacts_full"
device = torch.device("cpu")

# --- Load the StandardScaled arrays exactly as saved by LightGBM.py ---
X_train = np.load(r"C:\Users\aksha\python\GAN_Project\artifacts_full\X_train.npy")
y_train = np.load(r"C:\Users\aksha\python\GAN_Project\artifacts_full\y_train.npy")
X_val   = np.load(r"C:\Users\aksha\python\GAN_Project\artifacts_full\X_val.npy")
y_val   = np.load(r"C:\Users\aksha\python\GAN_Project\artifacts_full\y_val.npy")

# --- Load the static detector ---
bst = joblib.load(r"C:\Users\aksha\python\GAN_Project\artifacts_full\lgb_model_round0.joblib")

n_features = X_train.shape[1]
latent_dim, cond_dim = 64, 32

# --- Same G and C architectures as CGAN.py ---
class Generator(nn.Module):
    def __init__(self, n_features, latent_dim=64, cond_dim=32):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(latent_dim + cond_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, n_features))
    def forward(self, z, cond):
        return self.fc(torch.cat([z, cond], dim=1))

class CondEncoder(nn.Module):
    def __init__(self, n_features, cond_dim=32):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(n_features, 128), nn.ReLU(),
            nn.Linear(128, cond_dim))
    def forward(self, x):
        return self.enc(x)

G = Generator(n_features, latent_dim, cond_dim).to(device)
C = CondEncoder(n_features, cond_dim).to(device)
G.load_state_dict(torch.load(r"C:\Users\aksha\python\GAN_Project\artifacts_full\g_cgan.pth", map_location=device))
C.load_state_dict(torch.load(r"C:\Users\aksha\python\GAN_Project\artifacts_full\c_enc.pth", map_location=device))
G.eval(); C.eval()

print("=" * 60)
print("A) VALIDATION AUC — bst fed its native StandardScaled X_val")
print("=" * 60)
val_probs = bst.predict_proba(X_val)[:, 1]          # NO second scaler
auc = roc_auc_score(y_val, val_probs)
print(f"True val AUC (correct scaling): {auc:.4f}")
print("  -> if this is ~0.97, the 0.67 was purely the double-scaling.\n")

print("=" * 60)
print("B) EVASION — generated samples fed to bst WITHOUT the MinMax layer")
print("=" * 60)
X_mal_tr = X_train[y_train == 1]
n_gen = 1000
gen = []
with torch.no_grad():
    for i in range(0, n_gen, 256):
        cur = min(256, n_gen - i)
        idx = np.random.choice(len(X_mal_tr), size=cur, replace=True)
        base = torch.tensor(X_mal_tr[idx], dtype=torch.float32, device=device)
        cond = C(base)
        z = torch.randn(cur, latent_dim, device=device)
        gen.append(G(z, cond).cpu().numpy())
gen = np.vstack(gen)

# Feed bst the generator's raw output DIRECTLY (already in StandardScaled space)
probs_direct = bst.predict_proba(gen)[:, 1]
evasion_direct = np.mean(probs_direct < 0.5) * 100
print(f"Evasion rate, correct scaling: {evasion_direct:.2f}%")
print(f"  bst prob on generated  min/median/max: "
      f"{probs_direct.min():.3f} / {np.median(probs_direct):.3f} / {probs_direct.max():.3f}")

print("\nInterpretation:")
print("  - AUC back near 0.97 AND evasion still high -> clean, strong result.")
print("  - AUC back near 0.97 but evasion collapses  -> the 100% was mostly")
print("    the scaling artifact; G was trained to fool a mis-fed bst.")