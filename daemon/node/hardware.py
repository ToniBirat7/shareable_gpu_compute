from __future__ import annotations

import psutil
from pydantic import BaseModel


class HardwareProfile(BaseModel):
    gpu_name: str
    vram_total_gb: float
    vram_free_gb: float
    gpu_utilization_pct: float
    cpu_cores: int
    cpu_utilization_pct: float
    ram_total_gb: float
    ram_free_gb: float
    cuda_version: str | None


def get_hardware_profile() -> HardwareProfile:
    cpu_cores = psutil.cpu_count(logical=False) or 1
    vm = psutil.virtual_memory()

    try:
        import GPUtil

        gpus = GPUtil.getGPUs()
        gpu = gpus[0] if gpus else None
    except Exception:
        gpu = None

    if gpu is not None:
        gpu_name = gpu.name
        vram_total = round(gpu.memoryTotal / 1024, 2)
        vram_free = round(gpu.memoryFree / 1024, 2)
        gpu_util = round(gpu.load * 100, 1)
    else:
        gpu_name = "CPU-only"
        vram_total = 0.0
        vram_free = 0.0
        gpu_util = 0.0

    cuda_version: str | None = None
    try:
        import torch

        if torch.cuda.is_available():
            cuda_version = torch.version.cuda
            if gpu is None:
                # GPU not in GPUtil but torch sees it
                gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass

    cpu_util = round(psutil.cpu_percent(interval=None), 1)

    return HardwareProfile(
        gpu_name=gpu_name,
        vram_total_gb=vram_total,
        vram_free_gb=vram_free,
        gpu_utilization_pct=gpu_util,
        cpu_cores=cpu_cores,
        cpu_utilization_pct=cpu_util,
        ram_total_gb=round(vm.total / 1e9, 2),
        ram_free_gb=round(vm.available / 1e9, 2),
        cuda_version=cuda_version,
    )


def refresh_gpu_stats(profile: HardwareProfile) -> HardwareProfile:
    """Return a new profile with updated VRAM/utilization readings only."""
    try:
        import GPUtil

        gpus = GPUtil.getGPUs()
        if gpus:
            gpu = gpus[0]
            return profile.model_copy(
                update={
                    "vram_free_gb": round(gpu.memoryFree / 1024, 2),
                    "gpu_utilization_pct": round(gpu.load * 100, 1),
                }
            )
    except Exception:
        pass
    return profile
