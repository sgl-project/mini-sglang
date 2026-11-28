from __future__ import annotations

import functools
from typing import Tuple


@functools.cache
def _get_torch_cuda_version() -> Tuple[int, int] | None:
    import torch
    import torch.version

    if not torch.cuda.is_available() or not torch.version.cuda:
        return None
    return torch.cuda.get_device_capability()


def is_arch_supported(major: int, minor: int = 0) -> bool:
    arch = _get_torch_cuda_version()
    if arch is None:
        return False
    return arch >= (major, minor)


def _is_arch_major(major: int) -> bool:
    arch = _get_torch_cuda_version()
    return arch is not None and arch[0] == major


def is_sm90_supported() -> bool:
    """SM 9.0 or newer (e.g. Hopper and all Blackwell variants)."""
    return is_arch_supported(9, 0)


def is_sm100_supported() -> bool:
    """SM 10.x only (datacenter Blackwell, e.g. B200/GB200/B300)."""
    return _is_arch_major(10)


def is_sm120_supported() -> bool:
    """SM 12.x only (consumer and workstation Blackwell, e.g. RTX 50xx, RTX PRO)."""
    return _is_arch_major(12)
