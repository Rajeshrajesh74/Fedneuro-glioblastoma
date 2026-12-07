from dataclasses import dataclass
import torch


@dataclass
class Config:
    # data
    size: int = 32                 # cubic volume size (use 64/96/128 on a real GPU)
    n_mod: int = 4                 # T1, T1ce, T2, FLAIR
    n_cls: int = 4                 # bg, NCR, ED, ET
    max_visits: int = 4
    n_bins: int = 10               # discrete survival bins
    max_os: float = 36.0           # months covered by the bins
    clin_dim: int = 4              # age, sex, KPS, MGMT
    sites: tuple = ("UCSF-PDGM", "BraTS2021", "LUMIERE")
    patients_per_site: int = 16
    seed: int = 0
    # 3D conditional latent diffusion
    latent_ch: int = 8
    diff_T: int = 100
    ddim_steps: int = 10
    n_unc_samples: int = 3
    # HMS3-UNet
    base_ch: int = 16
    # cross-modal masked autoencoder
    patch: int = 8
    mae_dim: int = 64
    mae_depth: int = 2
    mask_ratio: float = 0.6
    # UC-GNCDE + DTST
    n_regions: int = 4             # whole tumour, NCR, ED, ET
    node_emb: int = 16
    hidden: int = 32
    model_dim: int = 64
    # federated (FedProx)
    rounds: int = 3
    local_epochs: int = 1
    batch_size: int = 2
    lr: float = 1e-3
    mu: float = 0.01
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir: str = "outputs"
