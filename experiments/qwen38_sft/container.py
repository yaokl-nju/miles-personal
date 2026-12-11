"""Run a command inside the unpacked official Miles OCI image on remote101."""

import json
import os
import sys
from pathlib import Path

BUNDLE = Path("/data/yaokl/miles-env/miles-bundle")
SHARED = Path("/mnt/shared")
WORK = SHARED / "yaokl"
GPUS = (4, 5, 6, 7)


def main():
    args = [
        "bwrap",
        "--unshare-user",
        "--uid",
        "0",
        "--gid",
        "0",
        "--unshare-pid",
        "--unshare-net",
        "--unshare-uts",
        "--hostname",
        "localhost",
        "--unshare-ipc",
        "--bind",
        str(BUNDLE / "rootfs"),
        "/",
        "--ro-bind",
        "/etc/hosts",
        "/etc/hosts",
        "--proc",
        "/proc",
        "--ro-bind",
        "/sys",
        "/sys",
        "--dev",
        "/dev",
        "--tmpfs",
        "/dev/shm",
        "--tmpfs",
        "/tmp",
        "--ro-bind",
        str(SHARED),
        str(SHARED),
        "--bind",
        str(WORK / "qwen38-sft"),
        str(WORK / "qwen38-sft"),
        "--ro-bind",
        str(WORK / "miles"),
        "/root/miles",
        "--chdir",
        "/root/miles",
        "--ro-bind",
        "/usr/bin/nvidia-smi",
        "/usr/bin/nvidia-smi",
    ]
    for device in ["nvidiactl", "nvidia-uvm", "nvidia-uvm-tools", *(f"nvidia{i}" for i in GPUS)]:
        args.extend(["--dev-bind", f"/dev/{device}", f"/dev/{device}"])
    env = dict(item.split("=", 1) for item in json.loads((BUNDLE / "config.json").read_text())["process"]["env"])
    driver_dir = Path("/usr/lib/x86_64-linux-gnu")
    for pattern in (
        "libcuda.so*",
        "libnvidia-ml.so*",
        "libnvidia-ptxjitcompiler.so*",
        "libnvidia-nvvm*.so*",
        "libnvidia-gpucomp.so*",
        "libnvidia-allocator.so*",
    ):
        for library in driver_dir.glob(pattern):
            args.extend(["--ro-bind", str(library.resolve()), f"/run/host-driver/{library.name}"])
    env.update(
        HOME="/root",
        LD_LIBRARY_PATH="/run/host-driver:" + env.get("LD_LIBRARY_PATH", ""),
        PYTHONPATH="/root/miles:/root/Megatron-LM:" + env.get("PYTHONPATH", ""),
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        NCCL_SOCKET_IFNAME="lo",
        GLOO_SOCKET_IFNAME="lo",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="6",
    )
    os.execvpe("bwrap", [*args, "--", *sys.argv[1:]], env)


if __name__ == "__main__":
    main()
