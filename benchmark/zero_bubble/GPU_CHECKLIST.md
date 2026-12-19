# GPT-350M GPU benchmark checklist

Fill in what you know. Write “unknown” for anything you’re unsure of.

## Cluster details

- [ ] Cluster name and job scheduler (SLURM, Kubernetes, Ray, etc.) — ___
- [ ] GPU model and memory per GPU — ___
- [ ] GPUs available per job and GPUs per node — ___
- [ ] Maximum job duration — ___
- [ ] Available environments (Apptainer, Docker, Conda, etc.) — ___
- [ ] Do Alpa and Ray already work on the cluster? — ___

## Helpful if available

- [ ] A sample GPU job script with credentials removed — ___
- [ ] Python, CUDA and NVIDIA driver versions — ___
- [ ] GPU and node interconnects (NVLink, PCIe, InfiniBand, etc.) — ___

The benchmark will compare 1F1B and ZeroBubble with Alpa’s original
optimizer. Four GPUs allow two pipeline stages with two GPUs each, so
the ILP solver can choose how to shard operations within each stage.
