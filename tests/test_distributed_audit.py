"""Unit tests for multi-GPU NCCL / DDP topology and env readiness auditor."""

from __future__ import annotations

import unittest

from gpuvet.distributed_audit import audit_distributed_readiness, parse_nvlink_from_topo
from gpuvet.models import GPUDevice

_NVLINK_TOPO = """\tGPU0\tGPU1\tCPU Affinity
GPU0\t X \tNV12\t0-31
GPU1\tNV12\t X \t0-31
"""

_PCIE_TOPO = """\tGPU0\tGPU1\tCPU Affinity
GPU0\t X \tPHB\t0-15
GPU1\tPHB\t X \t0-15
"""


class TestDistributedAudit(unittest.TestCase):
    def test_parses_nvlink_and_recommends_nccl_env_on_linux(self) -> None:
        self.assertTrue(parse_nvlink_from_topo(_NVLINK_TOPO))
        self.assertFalse(parse_nvlink_from_topo(_PCIE_TOPO))

        devs = [
            GPUDevice(index=0, name="NVIDIA H100", vendor="nvidia"),
            GPUDevice(index=1, name="NVIDIA H100", vendor="nvidia"),
        ]
        rep = audit_distributed_readiness(
            devs,
            os_name="Linux",
            env={},
            topo_output=_NVLINK_TOPO,
        )
        self.assertEqual(rep.recommended_backend, "nccl")
        self.assertTrue(rep.nvlink_detected)
        self.assertEqual(rep.warnings, [])
        self.assertEqual(rep.recommended_env.get("TORCH_NCCL_ASYNC_ERROR_HANDLING"), "1")
        self.assertIn("--nproc_per_node=2", rep.torchrun_hint)

    def test_flags_windows_nccl_heterogeneous_and_empty_visible_devices(self) -> None:
        devs = [
            GPUDevice(index=0, name="NVIDIA RTX 5070", vendor="nvidia"),
            GPUDevice(index=1, name="NVIDIA RTX 4060", vendor="nvidia"),
        ]
        rep = audit_distributed_readiness(
            devs,
            os_name="Windows",
            env={"CUDA_VISIBLE_DEVICES": "", "NCCL_P2P_DISABLE": "1"},
            topo_output=_PCIE_TOPO,
        )
        self.assertEqual(rep.recommended_backend, "gloo")
        self.assertGreaterEqual(len(rep.warnings), 4)


if __name__ == "__main__":
    unittest.main()
