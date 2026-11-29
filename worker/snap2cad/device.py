"""Choix du périphérique, de la précision et du profil mémoire (plan §3.3).

Les étapes passent par ce module : aucun `torch.cuda` en dur ailleurs.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass

import torch

# Une carte « 8 Go » expose ~7,99 Gio, une « 6 Go » ~6,0 Gio.
FULL_MIN_GIB = 7.5
DEGRADED_MIN_GIB = 5.5
# Laissé au bureau et au pilote, en plus de ce qu'ils occupent déjà au lancement du processus.
VRAM_MARGIN_MB = 256

_budget_mb: float | None = None


@dataclass(frozen=True)
class DeviceInfo:
    device: torch.device
    dtype: torch.dtype
    name: str
    memory_gib: float
    profile: str  # "full" | "degraded" | "unsupported"
    budget_mb: float | None = None  # plafond VRAM du processus (CUDA), cf. cap_cuda_memory


def profile_for(memory_gib: float, kind: str) -> str:
    if kind == "cpu":
        return "unsupported"  # pas de mode tout-processeur pour l'IA (plan §2)
    if memory_gib >= FULL_MIN_GIB:
        return "full"
    if memory_gib >= DEGRADED_MIN_GIB:
        return "degraded"
    return "unsupported"


def used_by_all_mb() -> float | None:
    """VRAM occupée sur la carte par tous les processus (pilote NVIDIA), None si `nvidia-smi` est indisponible.

    Sous WDDM, `torch.cuda.mem_get_info` ne voit pas la VRAM des autres processus (#119) : nvidia-smi, si.
    """
    uuid = torch.cuda.get_device_properties(0).uuid  # même carte que cuda:0, quel que soit l'ordre des GPU
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", f"GPU-{uuid}"],
            capture_output=True, text=True, timeout=10, check=True,
        )  # fmt: skip
        return float(out.stdout.strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def nvidia_memory_mb() -> tuple[float, float] | None:
    """(total, occupé) en Mo sur le GPU 0 selon nvidia-smi, sans créer de contexte CUDA dans ce processus.

    Pour les étapes qui lancent un binaire CUDA externe (COLMAP) : un contexte torch y gaspillerait ≈ 300 Mo.
    shortcut: GPU 0 de nvidia-smi (ordre PCI) supposé être le CUDA 0 de COLMAP, à revoir pour plusieurs GPU.
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits", "-i", "0"],
            capture_output=True, text=True, timeout=10, check=True,
        )  # fmt: skip
        total, used = (float(v) for v in out.stdout.split(","))
        return total, used
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def cap_cuda_memory() -> float:
    """Plafonne la VRAM du processus à (libre au premier appel − marge) et retourne ce plafond en Mo.

    Sous Windows (WDDM), sans plafond, `cudaMalloc` déborde en mémoire partagée au lieu d'échouer :
    l'allocateur de torch ne rend alors jamais son cache et le réservé dépasse la VRAM physique
    (VGGT, 8 images, RTX 4060 : 8,0 Go réservés pour 5,2 Go alloués, temps ×2 à ×3).
    Le plafond déclenche « vider le cache puis réessayer » et change un débordement silencieux en
    `torch.OutOfMemoryError` explicite. « Libre » est le plus petit de ce que voit CUDA (qui, sous WDDM,
    décompte une réserve du système mais pas les autres processus) et de ce que laisse l'occupation de la
    carte selon nvidia-smi (bureau, navigateur, autre étape GPU). Mesuré une seule fois par processus :
    les étapes tournent chacune dans le leur.
    """
    global _budget_mb
    if _budget_mb is None:
        free, total = torch.cuda.mem_get_info()  # crée le contexte CUDA : il est donc déjà décompté
        free_mb, total_mb = free / 2**20, total / 2**20
        used = used_by_all_mb()
        if used is not None:
            free_mb = min(free_mb, total_mb - used)
        _budget_mb = max(free_mb - VRAM_MARGIN_MB, 0.0)
        torch.cuda.set_per_process_memory_fraction(_budget_mb / total_mb)
    return _budget_mb


def detect() -> DeviceInfo:
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        mem = props.total_memory / 2**30
        dtype = torch.bfloat16 if props.major >= 8 else torch.float16
        return DeviceInfo(
            torch.device("cuda:0"), dtype, props.name, mem, profile_for(mem, "cuda"), cap_cuda_memory()
        )
    if torch.backends.mps.is_available():
        mem = torch.mps.recommended_max_memory() / 2**30
        return DeviceInfo(torch.device("mps"), torch.float16, "Apple MPS", mem, profile_for(mem, "mps"))
    return DeviceInfo(torch.device("cpu"), torch.float32, "CPU", 0.0, "unsupported")


def reset_peak_memory(info: DeviceInfo) -> None:
    if info.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(info.device)


def peak_memory_mb(info: DeviceInfo) -> float | None:
    """Pic de mémoire allouée depuis le dernier reset (enregistré dans project.json)."""
    if info.device.type == "cuda":
        return torch.cuda.max_memory_allocated(info.device) / 2**20
    return None  # shortcut: pas de mesure de pic sur MPS/CPU, à ajouter avec le portage Mac


def peak_reserved_mb(info: DeviceInfo) -> float | None:
    """Pic de mémoire réservée par l'allocateur (alloué + cache) : c'est elle qui doit tenir en VRAM."""
    if info.device.type == "cuda":
        return torch.cuda.max_memory_reserved(info.device) / 2**20
    return None


def autocast(info: DeviceInfo) -> torch.autocast:
    return torch.autocast(device_type=info.device.type, dtype=info.dtype, enabled=info.device.type != "cpu")
