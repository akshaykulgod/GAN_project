#EMBER - Elastic Malware Benchmark for Empowering Reseachers 
# Define a conditional GAN (CGAN) that produces malicious-like feature vectors.
# The CGAN will be trained to produce vectors conditioned on a 'base malicious vector' embedding.
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
ARTIFACT_DIR = "artifacts_full"
import os, joblib
import shap
import matplotlib.pyplot as plt
import json
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
bce_surr = nn.BCELoss()


def scale_np(X):
    return (X - scaler.data_min_) * scaler.scale_

torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class Generator(nn.Module):
    def __init__(self, n_features, latent_dim=64, cond_dim=32):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(latent_dim + cond_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, n_features)
        )
    def forward(self, z, cond):
        x = torch.cat([z, cond], dim=1)
        return self.fc(x)

class Discriminator(nn.Module):
    def __init__(self, n_features, cond_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features + cond_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
    def forward(self, x, cond):
        inp = torch.cat([x, cond], dim=1)
        return self.net(inp)

# A simple encoder to create condition vectors from malicious base vectors (learnable)
class CondEncoder(nn.Module):
    def __init__(self, n_features, cond_dim=32):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(n_features, 128),
            nn.ReLU(),
            nn.Linear(128, cond_dim)
        )
    def forward(self, x):
        return self.enc(x)

print('CGAN classes defined. Device:', device)

X_train = np.load("artifacts_full/X_train.npy")
y_train = np.load("artifacts_full/y_train.npy")
X_val = np.load("artifacts_full/X_val.npy")
y_val = np.load("artifacts_full/y_val.npy")

print("✅ Loaded dataset splits for CGAN and adversarial training")

# Prepare malicious base vectors for conditioning (use random subset of malicious training samples)
mal_idx_tr = (y_train == 1)
if mal_idx_tr.sum() < 50:
    print('WARNING: Few malicious samples in training set. Consider acquiring more malicious rows.')
X_mal_tr = X_train[mal_idx_tr]
X_mal_val = X_val[y_val==1]

# Function to sample condition vectors (as torch tensors)
def sample_conditions(batch_size, cond_encoder, X_mal_pool=None):
    # choose random base malicious vectors and encode (X_mal_pool is collection of malware samples)
    idx = np.random.choice(len(X_mal_pool), size=batch_size, replace=True)
    base = torch.tensor(X_mal_pool[idx], dtype=torch.float32, device=device) #this converts chosen malware vectors into tensors
    with torch.no_grad():
        cond = cond_encoder(base)
    return base, cond #cond is basically conditional embeddings, these are used to describe what type of malware





# Training the CGAN with an additional evasion loss component.
# The idea: Generator tries to (a) fool Discriminator and (b) produce vectors that the detector labels as benign (low detector score).
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

n_features = X_train.shape[1]
latent_dim = 64
cond_dim = 32
G = Generator(n_features, latent_dim=latent_dim, cond_dim=cond_dim).to(device)
D = Discriminator(n_features, cond_dim=cond_dim).to(device)
C = CondEncoder(n_features, cond_dim=cond_dim).to(device)

g_optimizer = optim.Adam(list(G.parameters()) + list(C.parameters()), lr=8e-4)
d_optimizer = optim.Adam(D.parameters(), lr=1e-4)
bce = nn.BCELoss()
mse = nn.MSELoss()

# -----------------------------
# Load your trained LightGBM detector (stays STATIC)
# -----------------------------
bst = joblib.load("artifacts_full/lgb_model_round0.joblib")
print("✅ Loaded LightGBM detector model")

# -----------------------------
# Fit a scaler and prepare data for surrogate
# Reason: keep S and bst consistent on input scaling. We fit once on X_train.
# -----------------------------
scaler = MinMaxScaler()
scaler.fit(X_train)                       # fit on original training data
X_train_scaled = scaler.transform(X_train)
# Note: we'll train surrogate on scaled features and ensure generator -> surrogate path uses same scaling (torch ops).

# -----------------------------
# Train a small surrogate neural net to approximate LightGBM
# Why is it needed?
# LightGBM is static and non-differentiable — PyTorch can’t pass gradients through it. 
# So this model acts as a differentiable mimic just during training.
# -----------------------------
print("🔄 Training differentiable surrogate model for LightGBM predictions...")

# Get predicted scores from bst on your training data (use scaled inputs)

y_bst = bst.predict_proba(X_train_scaled)[:, 1].reshape(-1, 1)
idx = np.random.choice(len(X_train_scaled), size=50_000, replace=False)
mal_idx = np.where(y_train == 1)[0]
ben_idx = np.where(y_train == 0)[0]

mal_sample = np.random.choice(mal_idx, size=25000, replace=False)
ben_sample = np.random.choice(ben_idx, size=25000, replace=False)
idx = np.concatenate([mal_sample, ben_sample])

X_surr = scaler.transform(X_train[idx])
y_surr = bst.predict_proba(X_surr)[:, 1].reshape(-1, 1)
y_surr = np.power(y_surr, 0.7)  # slightly amplify higher values
y_surr = np.clip(y_surr, 0, 1)

print("Surrogate targets after balancing: min=", y_surr.min(), "mean=", y_surr.mean(), "max=", y_surr.max())

y_surr += np.random.normal(0, 1e-3, y_surr.shape)
y_surr = np.clip(y_surr, 0, 1)

X_t = torch.tensor(X_surr, dtype=torch.float32)
y_t = torch.tensor(y_surr, dtype=torch.float32)
preds = bst.predict(X_val)

loader = DataLoader(TensorDataset(X_t, y_t), batch_size=512, shuffle=True)

class Surrogate(nn.Module): 
    def __init__(self, n_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128,1),
            nn.Sigmoid()
        )
    def forward(self, x):
        out = self.net(x) 
        return out

S = Surrogate(X_surr.shape[1]).to(device) # S is a small neural net 
optS = optim.Adam(S.parameters(), lr=1e-3)


# Split surrogate data for validation
X_train_surr, X_val_surr, y_train_surr, y_val_surr = train_test_split(X_surr, y_surr, test_size=0.1, random_state=42)
train_loader = DataLoader(TensorDataset(torch.tensor(X_train_surr, dtype=torch.float32),
                                        torch.tensor(y_train_surr, dtype=torch.float32)), batch_size=512, shuffle=True)
val_t = torch.tensor(X_val_surr, dtype=torch.float32, device=device)
y_val_t = torch.tensor(y_val_surr, dtype=torch.float32, device=device)

best_val = float("inf")
patience, patience_counter = 3, 0

for e in range(10):
    S.train(); train_loss = 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        out = S(xb)
        bce = nn.BCELoss()
        loss = bce(out, yb)
        optS.zero_grad(); loss.backward(); optS.step()
        train_loss += loss.item() * xb.size(0)
    train_loss /= len(X_train_surr)

    # Validation
    S.eval()
    with torch.no_grad():
        val_loss = bce(S(val_t), y_val_t).item()
    print(f" Surrogate epoch {e+1}/10 train_loss={train_loss:.6f}, val_loss={val_loss:.6f}")

    # Early stopping
    if val_loss < best_val:
        best_val = val_loss
        patience_counter = 0
        best_state = S.state_dict()
#    else:
#        patience_counter += 1
#        if patience_counter >= patience:
#            print(" Early stopping triggered")
#            break

with torch.no_grad():
    x_check = torch.tensor(X_surr[:1000], dtype=torch.float32, device=device)
    preds = S(x_check).cpu().numpy().ravel()
print("✅ Surrogate sanity check — min/mean/max:", preds.min(), preds.mean(), preds.max())
S.load_state_dict(best_state)
S.eval()
with torch.no_grad():
    X_chk = torch.tensor(X_surr[:2000], dtype=torch.float32, device=device)
    preds = S(X_chk).cpu().numpy().ravel()
print("✅ Surrogate sanity check — min/mean/max/std:", preds.min(), preds.mean(), preds.max(), preds.std())
print("✅ Surrogate model trained with validation + early stopping")


print("🔁 Fine-tuning surrogate on noisy inputs to prevent flat output...")
noise_idx = np.random.choice(len(X_train_scaled), 5000, replace=False)
X_noisy = X_train_scaled[noise_idx] + np.random.normal(0, 0.05, X_train_scaled[noise_idx].shape)
y_noisy = bst.predict_proba(np.clip(X_noisy, 0, 1))[:,1].reshape(-1,1)

noisy_loader = DataLoader(TensorDataset(torch.tensor(X_noisy, dtype=torch.float32),
                                        torch.tensor(y_noisy, dtype=torch.float32)), batch_size=512, shuffle=True)
S.train()
for e in range(2):
    total_loss = 0
    for xb, yb in noisy_loader:
        xb, yb = xb.to(device), yb.to(device)
        loss = bce(S(xb), yb)
        optS.zero_grad(); loss.backward(); optS.step()
        total_loss += loss.item() * xb.size(0)
    print(f" Surrogate noise fine-tune epoch {e+1}/2 loss={total_loss/len(X_noisy):.6f}")
S.eval()



# -----------------------------
# CGAN Training Loop
# -----------------------------
epochs = 10
batch_size = 64
lambda_ev = 1000.0 # weight for evasion loss

# Precompute scaler params as torch tensors for torch-based scaling (so gradients flow)
scaler_min = torch.tensor(scaler.data_min_, dtype=torch.float32, device=device)   # shape (n_features,)
scaler_scale = torch.tensor(scaler.scale_, dtype=torch.float32, device=device)    # shape (n_features,)
D_update_every = 2  # train D once every 2 batches

for epoch in range(epochs):
    G.train(); D.train(); C.train()
    perm = np.random.permutation(len(X_mal_tr))
    for i in range(0, len(X_mal_tr), batch_size):
        # Real malicious samples
        real_idx = perm[i:i+batch_size]
        real = torch.tensor(X_mal_tr[real_idx], dtype=torch.float32, device=device)

        # Condition encoding
        cond_real = C(real)
        d_real = D(real, cond_real)

        # Generate fake samples
        z = torch.randn(len(real_idx), latent_dim, device=device) * 1.1
        fake = G(z, cond_real.detach())
        d_fake = D(fake.detach(), cond_real.detach())

        # Labels
        valid = torch.full((len(real_idx), 1), 0.9, device=device) * 0.9   # smoothed real labels
        fake_label = torch.full((len(real_idx), 1), 0.1, device=device) + 0.1 # smoothed fake labels


        # Train Discriminator
        if(i // batch_size) % D_update_every == 0: #this done so that D trained once every 2 batches 
            d_loss = bce(d_real, valid) + bce(d_fake, fake_label)
            d_optimizer.zero_grad()
            d_loss.backward()
            d_optimizer.step()

        # -----------------------------
        # Train Generator (+ condition encoder)
        # -----------------------------
        z2 = torch.randn(len(real_idx), latent_dim, device=device)
        cond_for_gen = cond_real.detach()
        gen_samples = G(z2, cond_for_gen)           # gen_samples: torch tensor, requires_grad=True



        # === DEBUG: check surrogate predictions on generated samples ===
        # clamp generated features to training min/max to avoid crazy OOD values
        feat_min = torch.tensor(scaler.data_min_, dtype=torch.float32, device=device)
        feat_max = feat_min + 1.0 / torch.tensor(scaler.scale_, dtype=torch.float32, device=device)
        # optionally add a tiny margin like 1% beyond min/max for exploration
        margin = 0.01
        min_clamp = feat_min - margin * (feat_max - feat_min)
        max_clamp = feat_max + margin * (feat_max - feat_min)
        gen_samples = torch.max(torch.min(gen_samples, max_clamp), min_clamp)


        gen_scaled_t = (gen_samples - scaler_min) * scaler_scale
        # ===============================================================

        # Fool the discriminator
        d_out = D(gen_samples, cond_for_gen)
        g_adv_loss = bce(d_out, valid)

        # NEW: Differentiable evasion loss via surrogate
        # Scale generated samples using torch ops (so gradient can flow back to gen_samples)
        # MinMax scaling: X_scaled = (X - data_min) * scale
        # Scale generated samples safely for surrogate
        gen_clamped = torch.clamp(gen_samples, -2.0, 2.0)  # prevent absurd outliers
        gen_scaled_t = (gen_clamped - scaler_min) * scaler_scale
        gen_scaled_t = torch.clamp(gen_scaled_t, 0.0, 1.0)  # ensure valid MinMax range
        det_scores_t = S(gen_scaled_t) # predicts LightGBM-like malicious probability (differentiable)


        # --- Evasion loss: make surrogate predict "benign" softly ---
        target = torch.full_like(det_scores_t, 0.2)  # soft target instead of pure 0
        bce_surr = nn.BCELoss()
        evasion_loss_bce = bce_surr(det_scores_t, target)

        # Add a stabilizer term to prevent gradient collapse
        evasion_loss_reg = 0.05 * (det_scores_t ** 2).mean()

        evasion_loss = evasion_loss_bce + evasion_loss_reg + 1e-6 * torch.randn(1, device=device)


        # Combine losses
        alpha = 1e-3  # small weight for reconstruction regularization
        recon_loss = mse(gen_samples, real)  # keeps G outputs closer to real malware
        g_loss = g_adv_loss + lambda_ev * evasion_loss + alpha * recon_loss
        g_optimizer.zero_grad()
        total_grad_norm = 0.0
        g_loss.backward()
        for p in G.parameters():
            if p.grad is not None:
                total_grad_norm += p.grad.detach().data.norm(2).item()
        g_optimizer.step()

    print(f'Epoch {epoch}/{epochs} | D_loss={d_loss.item():.4f} | G_adv={g_adv_loss.item():.4f} | Evasion={evasion_loss.item():.4f}')
    # quick epoch diagnostics
    with torch.no_grad():
        # generate small batch for diagnostics
        z_diag = torch.randn(256, latent_dim, device=device)
        base_idx = np.random.choice(len(X_mal_tr), 256, replace=True)
        base = torch.tensor(X_mal_tr[base_idx], dtype=torch.float32, device=device)
        cond_diag = C(base)
        gen_diag = G(z_diag, cond_diag)
        gen_scaled_diag = (gen_diag - scaler_min) * scaler_scale

    s_preds = S(gen_scaled_diag).detach().cpu().numpy().ravel()
    gen_np = gen_diag.cpu().numpy()
    print(f"[DIAG epoch {epoch}] S_pred mean/std/min/max: {s_preds.mean():.4f}/{s_preds.std():.4f}/{s_preds.min():.4f}/{s_preds.max():.4f}")
    print(f"[DIAG epoch {epoch}] gen raw mean/std: {gen_np.mean():.4f}/{gen_np.std():.4f}")

    # after your epoch print
    with torch.no_grad():
        # surrogate stats already printed
        s_probs = S(gen_scaled_t).detach().cpu().numpy().ravel()
        print(f"[EVAL] S evasion% (<0.5) = {np.mean(s_probs < 0.5)*100:.2f}%")

        gen_np = gen_samples.detach().cpu().numpy()
        gen_scaled_np = scaler.transform(gen_np)
        bst_probs = bst.predict_proba(gen_scaled_np)[:,1]
        print(f"[EVAL] real bst evasion% (<0.5) = {np.mean(bst_probs < 0.5)*100:.2f}%")


# Save models
torch.save(G.state_dict(), os.path.join(ARTIFACT_DIR, 'g_cgan.pth'))
torch.save(D.state_dict(), os.path.join(ARTIFACT_DIR, 'd_cgan.pth'))
torch.save(C.state_dict(), os.path.join(ARTIFACT_DIR, 'c_enc.pth'))
torch.save(S.state_dict(), os.path.join(ARTIFACT_DIR, 'surrogate_detector.pth'))
print('✅ Saved CGAN + surrogate artifacts.')





# Adversarial training loop: generate samples each round -> label as malicious -> append to training set -> retrain detector
# Log metrics and SHAP explanations per round.
# this includes training the Generator using surrogate S and then evaluating it against real untouched LightGBM model
rounds = 5
gen_per_round = 1000
metrics_log = []
shap_log = []

for r in range(1, rounds+1):
    print('\n=== Round', r, '===')
    # generate samples
    G.eval(); C.eval()
    gen_samples = []
    batch = 256
    with torch.no_grad():
        for i in range(0, gen_per_round, batch):
            cur = min(batch, gen_per_round - i)
            idx = np.random.choice(len(X_mal_tr), size=cur, replace=True)
            base = torch.tensor(X_mal_tr[idx], dtype=torch.float32, device=device)
            cond = C(base)
            z = torch.randn(cur, latent_dim, device=device)
            gen = G(z, cond).cpu().numpy()
            gen_samples.append(gen)
    gen_samples = np.vstack(gen_samples)

    # Evaluate generated samples on the REAL, static bst (scale first)
    gen_scaled = scale_np(gen_samples)
    bst_probs = bst.predict_proba(gen_scaled)[:, 1]
    evasions = np.sum(bst_probs < 0.5)
    evasions_pct = evasions / len(bst_probs)
    print(f'Generated {len(bst_probs)} samples; {evasions} bypassed current detector ({evasions_pct*100:.2f}%)')



    # ===== Debug checks start =====
    print("\n=== DEBUG CHECKS ===")
    # 1. scaling check
    print("gen_samples shape:", gen_samples.shape)
    print("gen raw min/max:", np.nanmin(gen_samples), np.nanmax(gen_samples))
    gen_scaled = scale_np(gen_samples)
    print("gen_scaled min/max:", np.nanmin(gen_scaled), np.nanmax(gen_scaled))

    # 2. distribution check
    probs = bst.predict_proba(gen_scaled)[:,1]
    print("bst probs min/median/max:", probs.min(), np.median(probs), probs.max())

    # 3. surrogate agreement
    with torch.no_grad():
        st = torch.tensor(gen_scaled, dtype=torch.float32, device=device)
        s_probs = S(st).cpu().numpy().ravel()
    print("surrogate probs min/median/max:", s_probs.min(), np.median(s_probs), s_probs.max())
    print("surrogate vs bst agreement:", ((s_probs<0.5) == (probs<0.5)).mean())

    # 4. validation sanity
    val_probs = bst.predict_proba(scaler.transform(X_val))[:,1]
    print("val probs min/median/max:", val_probs.min(), np.median(val_probs), val_probs.max())
    print("val class balance:", np.unique(y_val, return_counts=True))

    # 5. NaN/Inf check
    print("any NaN in gen:", np.isnan(gen_samples).any(), "any inf:", np.isinf(gen_samples).any())
    print("=== END DEBUG CHECKS ===\n")
    # ===== Debug checks end =====




    # Record metrics using scaled X_val for bst predictions
    val_scaled = scaler.transform(X_val)
    val_probs = bst.predict_proba(val_scaled)[:,1]
    auc = roc_auc_score(y_val, val_probs)

    agreement = ((s_probs<0.5) == (bst_probs<0.5)).mean()
    metrics_log.append({'round': r, 'evasion_pct': float(evasions_pct), 'val_auc': float(auc), 'surrogate_bst_agreement': float(agreement)})
    print(f'Surrogate–BST agreement this round: {agreement*100:.2f}%')

    print(f'Val AUC (bst unchanged) = {auc:.4f}')

    # SHAP explanations (use scaled data because bst was fed scaled data)
    expl = shap.TreeExplainer(bst)
    subset_scaled = val_scaled[:200]
    shap_vals = expl.shap_values(subset_scaled)

    mean_gen = gen_samples.mean(axis=0)
    mean_val_mal = X_val[y_val==1].mean(axis=0) if (y_val==1).sum()>0 else X_val.mean(axis=0)
    feature_shift = (mean_gen - mean_val_mal)
    top_idx = np.argsort(-np.abs(feature_shift))[:10]
    shap_log.append({'round': r, 'evasion_pct': float(evasions_pct), 'val_auc': float(auc),  # evasions_pct is fraction of generated samples the real LightGBM classified as benign (score < 0.5). Higher is better(actual attack success)
                     'top_feature_shift_idx': top_idx.tolist(), 'top_feature_shift_vals': feature_shift[top_idx].tolist()})

    # save logs
    with open(os.path.join(ARTIFACT_DIR, 'metrics_log.json'), 'w') as f:
        json.dump(metrics_log, f, indent=2)
    with open(os.path.join(ARTIFACT_DIR, 'shap_log.json'), 'w') as f:
        json.dump(shap_log, f, indent=2)





    # === Optional surrogate fine-tuning on disagreement samples ===
    print("\n🔄 Fine-tuning surrogate on disagreeing generated samples...")
    gen_scaled_np = scaler.transform(gen_samples)
    bst_probs = bst.predict_proba(gen_scaled_np)[:,1]
    s_probs = S(torch.tensor(gen_scaled_np, dtype=torch.float32, device=device)).detach().cpu().numpy().ravel()
    # find disagreement samples (where surrogate and bst predictions differ a lot)
    disagree_idx = np.where(np.abs(bst_probs - s_probs) > 0.25)[0]
    if len(disagree_idx) > 0:
        X_dis = gen_scaled_np[disagree_idx]
        y_dis = bst_probs[disagree_idx].reshape(-1,1)
        loader_dis = DataLoader(TensorDataset(torch.tensor(X_dis, dtype=torch.float32),
                                          torch.tensor(y_dis, dtype=torch.float32)), batch_size=256, shuffle=True)
        S.train()
        for e in range(2):  # small fine-tuning loop
            loss_sum = 0
            for xb, yb in loader_dis:
                xb, yb = xb.to(device), yb.to(device)
                loss = mse(S(xb), yb)
                optS.zero_grad(); loss.backward(); optS.step()
                loss_sum += loss.item() * xb.size(0)
            print(f" Surrogate fine-tune epoch {e+1}/2 loss={loss_sum / len(X_dis):.6f}")
        S.eval()
    else:
        print(" No major disagreement found, skipping fine-tuning.")


print('\nAdversarial generation + evaluation complete. bst was never retrained.')