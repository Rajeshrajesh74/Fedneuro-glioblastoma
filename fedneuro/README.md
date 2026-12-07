# FedNeuro – local workflow (no Colab)

Pipeline: physics-guided preprocessing (bias-field correction) -> federated Adaptive Intensity Harmonization ->
3D conditional latent diffusion (missing MRI modalities + voxel uncertainty) -> HMS3-UNet segmentation ->
cross-modal 3D masked autoencoder -> radiomics + deep features -> UC-GNCDE longitudinal model ->
discrete-time survival transformer (DTST). All trained with FedProx and reliability-weighted aggregation
across 3 simulated sites (UCSF-PDGM, BraTS2021, LUMIERE).

    python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python run_pipeline.py                                  # synthetic demo, CPU ok
    python run_pipeline.py --data real --root ./data --size 96 --rounds 20 --patients 0 --device cuda

Real data layout (`--data real`), per site folder name in `Config.sites`:
    data/<site>/manifest.csv   patient_id,time_months,t1,t1ce,t2,flair,seg   (NIfTI paths; empty = missing)
    data/<site>/clinical.csv   patient_id,age,sex,kps,mgmt,os_months,event
BraTS labels (1,2,4) are remapped to (1,2,3). Visits without `seg` are ignored by the segmentation loss.

Notes: `size=32` keeps the demo fast; the pure-PyTorch SSM scan is sequential, so use size 64-96 with a GPU
(or swap `SelectiveSSM` for `mamba_ssm`). Federation is simulated in one process; for real deployment replace
`fedprox()` with a Flower/NVFlare client-server loop using the same `local_update` / `aggregate`.
