# CGAN Malware Evasion — Scaling Bug Findings & Fix

Notes from debugging the evaluation pipeline. Written so Claude Code can locate
the issue and apply the fix. Repo: `github.com/akshaykulgod/GAN_project`.

## TL;DR

The reported **100% evasion** and the **"AUC dropped 0.97 → 0.67"** claim were both
**measurement artifacts caused by a double-scaling bug**, not real attack effects.
When the detector is fed correctly-scaled inputs:

- **True validation AUC = 0.9988** (the detector is excellent, not degraded)
- **True evasion rate = 7.2%** (median detector probability on generated samples = 0.724)

The generator produces realistic malware-like vectors (detector still flags most as
malicious), but the evasion it learned does **not** transfer to the correctly-fed
detector, because it was optimized against a mis-scaled surrogate.

## Root cause: a second scaler is applied on top of the first

The scaling is inconsistent across the three scripts:

1. **`splitData_scalarVal.py`** fits a **StandardScaler** and saves it as
   `artifacts_full/scaler.joblib`.
2. **`LightGBM.py`** applies that StandardScaler, trains `bst` on **StandardScaled**
   data (reports ~0.97–0.9988 AUC), and saves `X_train.npy` / `X_val.npy` — these
   arrays are **already StandardScaled**.
3. **`CGAN.py`** loads those already-StandardScaled `.npy` arrays, then fits a
   **new MinMaxScaler on top of them**. Every subsequent `bst.predict_proba(...)`
   call in `CGAN.py` therefore feeds the detector `MinMax(StandardScaled(x))` —
   a distribution `bst` never saw in training.

`bst` trained on StandardScaled inputs, but is evaluated everywhere in `CGAN.py`
on double-scaled inputs. That mismatch is the entire 0.97 → 0.67 "drop." It happens
on the untouched validation set, before the generator is involved at all.

## Evidence

Ran a diagnostic that loads the saved `bst`, `G`, and `C` and feeds `bst` its native
StandardScaled inputs (no second scaler), retraining nothing:

```
A) VALIDATION AUC — bst fed native StandardScaled X_val
   True val AUC (correct scaling): 0.9988

B) EVASION — generated samples fed to bst WITHOUT the MinMax layer
   Evasion rate, correct scaling: 7.20%
   bst prob on generated  min/median/max: 0.299 / 0.724 / 0.973
```

Interpretation: realism worked (median 0.724 → detector still sees malware), evasion
did not transfer (only 7.2% fall below the 0.5 threshold).

## The fix — align scaling so `bst` always sees StandardScaled inputs

Goal: remove the second (MinMax) scaler from `CGAN.py` entirely. The `.npy` arrays are
already in the scaling `bst` expects, and `G` (trained on StandardScaled malicious
vectors) already outputs in that same space. Everything that touches `bst` should use
the arrays / generator output **directly**.

Locate and change these spots in `CGAN.py` (line numbers approximate — match by code):

- **Remove the MinMaxScaler fit** (around L121–123): delete the
  `MinMaxScaler().fit(...)` and the `X_train_scaled = scaler.transform(...)` line.
- **Surrogate targets** (around L136): `y_bst = bst.predict_proba(X_train)[:, 1]` —
  pass the StandardScaled array directly, not `X_train_scaled`.
- **Surrogate input samples** (around L145–146): `X_surr = X_train[idx]` — do not
  re-scale before computing surrogate targets.
- **Generator → surrogate path** (around L316, L327–329): feed `gen_samples` to the
  surrogate directly. Remove the `(gen_samples - scaler_min) * scaler_scale` remap
  and the `torch.clamp(..., 0, 1)` — StandardScaled data is not in [0, 1].
- **Evasion evaluation** (around L421–422, and any `scale_np(...)` calls ~L380, L434,
  L449, L496–497): `bst.predict_proba(gen_samples)` directly — remove `scale_np`.
- **Validation AUC** (around L462–463): `bst.predict_proba(X_val)` directly — remove
  the `scaler.transform(X_val)`.

Also delete the `scale_np` helper (top of file, ~L18–19) and the `scaler_min` /
`scaler_scale` tensors (~L263–264) once nothing references them.

After the edits, **retrain `G` and the surrogate** so the surrogate mimics the real
`bst` and the generator optimizes against the real decision surface. The evasion rate
after retraining is the true result.

## Suggested baseline to add

Before reporting any evasion number, compute a reference: feed **real malicious
validation vectors** to `bst` and report their benign-misclassification rate (expected
near 0% at 0.9988 AUC). Then the generator's evasion rate can be stated as a delta
against that baseline (e.g. "raises benign-misclassification from ~0% to X%").

## Honest claims for the report / README

- ✅ "The detector is a strong baseline (val AUC 0.9988)."
- ✅ "The CGAN generates malware-conditioned feature vectors; X% are scored benign by
  the detector under correct scaling." (Use the retrained number; 7.2% is the current
  floor.)
- ⚠️ Phrase as "generated malware-conditioned vectors," **not** "confirmed malicious
  vectors" — feature-space perturbation does not guarantee preserved maliciousness.
- ❌ Do **not** claim 100% evasion.
- ❌ Do **not** claim the attack dropped the detector's AUC from 0.97 to 0.67 — that
  was the double-scaling, not an attack effect.

## Files

- `diagnose_scaling.py` — the diagnostic used above (safe to keep in the repo; it
  retrains nothing and prints the true AUC + true evasion).
