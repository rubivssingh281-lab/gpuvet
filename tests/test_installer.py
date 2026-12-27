"""Unit tests for hardware-aware PyTorch install command recommender."""

from __future__ import annotations

import unittest

from gpuvet.doctor.installer import recommend_torch_install
from gpuvet.models import GPUDevice


class TestInstaller(unittest.TestCase):
    def test_blackwell_rtx_5070_laptop_selects_cu128_with_uv(self) -> None:
        rec = recommend_torch_install(
            backend="cuda",
            devices=[
                GPUDevice(
                    index=0,
                    name="NVIDIA GeForce RTX 5070 Laptop GPU",
                    vendor="nvidia",
                    compute_capability="12.0",
                )
            ],
            driver_max_cuda="13.5",
            use_uv=True,
            target_python="C:\\ai-env\\Scripts\\python.exe",
            include_audio=True,
        )
        self.assertEqual(rec.wheel_tag, "cu128")
        self.assertIn("uv pip install --python", rec.command)
        self.assertIn("torchaudio", rec.command)
        self.assertIn("whl/cu128", rec.command)

    def test_older_cuda_rocm_and_mps_recommendations(self) -> None:
        c124 = recommend_torch_install(backend="cuda", driver_max_cuda="12.4")
        self.assertEqual(c124.wheel_tag, "cu124")

        rocm = recommend_torch_install(backend="rocm")
        self.assertEqual(rocm.wheel_tag, "rocm6.2")

        mps = recommend_torch_install(backend="mps")
        self.assertIsNone(mps.index_url)
        self.assertNotIn("--index-url", mps.command)


if __name__ == "__main__":
    unittest.main()
