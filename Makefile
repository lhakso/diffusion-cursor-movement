# Simple pipeline for Ghosthand
# Default usage (no args):
#   make pipeline     # preprocess -> train -> sample with defaults below
#   make server       # serve sampling for the frontend using latest OUTDIR

PY ?= python

# Inputs/outputs (defaults hardcoded for early testing)
# Change these two lines to point at your local data/experiment path.
INPUT ?= data.json
OUTDIR ?= runs/ghosthand_unet1d/exp_latest

# Preprocess
TARGET_LEN ?= 200

# Train
STEPS ?= 5000
BATCH ?= 32
LR ?= 2e-4
TIMESTEPS ?= 1000
BASE ?= 64

# Sample
N_SAMPLES ?= 8

.PHONY: preprocess train sample pipeline server

preprocess:
	mkdir -p $(OUTDIR)
	$(PY) prep_reparam.py --input_csv $(INPUT) --output_npz $(OUTDIR)/ghosthand_residuals.npz --target_len $(TARGET_LEN)

train:
	$(PY) train_unet1d_ddpm.py --mode train --data $(OUTDIR)/ghosthand_residuals.npz --outdir $(OUTDIR) --steps $(STEPS) --batch_size $(BATCH) --lr $(LR) --timesteps $(TIMESTEPS) --base $(BASE)
	# Update stable checkpoint symlink for convenience (server and sampling fallback)
	mkdir -p runs/ghosthand_unet1d
	ln -sf $(OUTDIR)/unet1d_ddpm.pt runs/ghosthand_unet1d/unet1d_ddpm.pt

sample:
	$(PY) train_unet1d_ddpm.py --mode sample --n_samples $(N_SAMPLES) --outdir $(OUTDIR) --timesteps $(TIMESTEPS) --base $(BASE)

pipeline: preprocess train sample

server:
	# Serve sampling for the frontend using the checkpoint in OUTDIR
	GHOSTHAND_CKPT=$(OUTDIR)/unet1d_ddpm.pt GHOSTHAND_TIMESTEPS=200 GHOSTHAND_BASE=$(BASE) $(PY) server.py
