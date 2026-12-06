"""Zero-copy mapped host-SHM 1-shot AllReduce / AllGather for TP4 over PCIe.

Targets heterogeneous rigs (V100 SM70 + Blackwell SM120) where CUDA P2P is
unavailable and NCCL falls back to a 3-hop SHM ring.  Enabled with
SGLANG_SHM_CUSTOM_AR=1; only small FP16 all-reduces (<= 512 KB) and
all-gathers (<= 1 MB per rank) are routed here. Calls must be serialized
on each rank, with matching shapes and dtypes across the TP group.
"""

from __future__ import annotations

import fcntl
import importlib.util
import logging
import os
import socket
import uuid
from pathlib import Path

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

_EXT = None


def _build_dir() -> Path:
    env_dir = os.environ.get("SGLANG_SHM_CUSTOM_AR_BUILD_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(os.path.expanduser("~/.cache/sglang-v100/shm_custom_ar"))


def _load_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    src = Path(__file__).resolve().parent / "csrc" / "shm_custom_ar.cu"
    build_dir = _build_dir()
    build_dir.mkdir(parents=True, exist_ok=True)
    so_path = build_dir / "shm_custom_ar_ops.so"
    with open(build_dir / ".build.lock", "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        if not so_path.is_file() or so_path.stat().st_mtime < src.stat().st_mtime:
            from torch.utils.cpp_extension import load

            # flock serializes builders and is released even if one is killed.
            (build_dir / "lock").unlink(missing_ok=True)
            _EXT = load(
                name="shm_custom_ar_ops",
                sources=[str(src)],
                build_directory=str(build_dir),
                extra_cuda_cflags=[
                    "-O3",
                    "-std=c++17",
                    "-gencode=arch=compute_70,code=sm_70",
                    "-gencode=arch=compute_120,code=sm_120",
                ],
                verbose=False,
            )
            return _EXT

    spec = importlib.util.spec_from_file_location("shm_custom_ar_ops", str(so_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _EXT = mod
    return _EXT


class ShmCustomAR:
    """Collectives for a single TP group with stream-ordered launches."""

    def __init__(self, ext, device: torch.device):
        self._context = ext.Context()
        self._device = device
        self._max_ar_bytes = ext.max_ar_bytes()
        self._max_ag_rank_bytes = ext.max_ag_rank_bytes()

    def can_all_reduce(self, inp: torch.Tensor) -> bool:
        nbytes = inp.numel() * inp.element_size()
        return (
            inp.device == self._device
            and inp.dtype == torch.float16
            and inp.layout == torch.strided
            and 0 < nbytes <= self._max_ar_bytes
            and nbytes % 16 == 0
        )

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        buf = (
            inp
            if _is_vectorizable(inp)
            else inp.clone(memory_format=torch.contiguous_format)
        )
        self._context.all_reduce_f16(buf)
        if buf is not inp:
            inp.copy_(buf)
        return inp

    def can_all_gather(self, out: torch.Tensor, inp: torch.Tensor) -> bool:
        nbytes = inp.numel() * inp.element_size()
        return (
            out.device == inp.device == self._device
            and out.dtype == inp.dtype
            and inp.layout == out.layout == torch.strided
            and 0 < nbytes <= self._max_ag_rank_bytes
            and nbytes % 16 == 0
            and out.numel() == inp.numel() * 4
        )

    def all_gather(self, out: torch.Tensor, inp: torch.Tensor) -> None:
        src = (
            inp
            if _is_vectorizable(inp)
            else inp.clone(memory_format=torch.contiguous_format)
        )
        dst = (
            out
            if _is_vectorizable(out)
            else torch.empty_like(out, memory_format=torch.contiguous_format)
        )
        self._context.all_gather(dst, src)
        if dst is not out:
            out.copy_(dst)


def _is_vectorizable(tensor: torch.Tensor) -> bool:
    # Alignment can differ between ranks. Stage locally so it never changes
    # which collective a rank calls.
    return tensor.is_contiguous() and tensor.data_ptr() % 16 == 0


def init_shm_custom_ar(rank: int, cpu_group, device: torch.device) -> ShmCustomAR | None:
    hosts = [None] * 4
    dist.all_gather_object(hosts, socket.gethostname(), group=cpu_group)
    if len(set(hosts)) != 1:
        return None

    backend = None
    try:
        if torch.cuda.get_device_capability(device) not in ((7, 0), (12, 0)):
            raise RuntimeError(f"unsupported GPU architecture on {device}")
        backend = ShmCustomAR(_load_ext(), device)
    except Exception as exc:
        logger.warning("SHM collectives unavailable on rank %d: %s", rank, exc)

    ready = [None] * 4
    dist.all_gather_object(ready, backend is not None, group=cpu_group)
    if not all(ready):
        return None

    name = [f"/dev/shm/sglang_shm_ar_{uuid.uuid4().hex}" if rank == 0 else None]
    dist.broadcast_object_list(
        name, src=dist.get_global_rank(cpu_group, 0), group=cpu_group
    )
    path = name[0]
    try:
        initialized = False
        if rank == 0:
            initialized = _map_shm(backend, path, rank, device.index)
        created = [initialized]
        dist.broadcast_object_list(
            created, src=dist.get_global_rank(cpu_group, 0), group=cpu_group
        )
        if not created[0]:
            return None

        if rank != 0:
            initialized = _map_shm(backend, path, rank, device.index)
        dist.all_gather_object(ready, initialized, group=cpu_group)
        if not all(ready):
            return None
    finally:
        if rank == 0:
            Path(path).unlink(missing_ok=True)

    if rank == 0:
        logger.info("SHM custom 1-shot AllReduce and AllGather enabled for TP4")
    return backend


def _map_shm(backend: ShmCustomAR, path: str, rank: int, device: int) -> bool:
    try:
        backend._context.init(path, rank, rank == 0, device)
        return True
    except Exception as exc:
        logger.warning("SHM collectives could not map memory on rank %d: %s", rank, exc)
        return False
