"""Tests for pure-Python Windows PE/DLL import parser and Linux ldd walker."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

from gpuvet.doctor.dll_walker import inspect_linux_so, parse_pe_imports, resolve_windows_dlls


def _build_minimal_pe64_with_imports(dll_names: list[str]) -> bytes:
    """Construct a valid minimal PE32+ binary containing an import table for unit testing."""
    buf = bytearray(0x400)
    buf[0:2] = b"MZ"
    pe_off = 0x80
    struct.pack_into("<I", buf, 0x3C, pe_off)
    buf[pe_off : pe_off + 4] = b"PE\x00\x00"
    struct.pack_into("<H", buf, pe_off + 6, 1)  # NumberOfSections = 1
    opt_size = 0xF0
    struct.pack_into("<H", buf, pe_off + 20, opt_size)

    opt_off = pe_off + 24
    struct.pack_into("<H", buf, opt_off, 0x20B)  # PE32+ magic
    # Import Directory RVA = 0x1000, Size = 0x100
    struct.pack_into("<II", buf, opt_off + 120, 0x1000, 0x100)

    # Single section: VirtualAddress=0x1000, RawPtr=0x200, Size=0x200
    sec_off = opt_off + opt_size
    buf[sec_off : sec_off + 6] = b".idata"
    struct.pack_into("<IIII", buf, sec_off + 8, 0x200, 0x1000, 0x200, 0x200)

    # Write import descriptors starting at 0x200, DLL names starting at 0x300
    desc_pos = 0x200
    name_pos = 0x300
    for name in dll_names:
        raw_name = name.encode("ascii") + b"\x00"
        buf[name_pos : name_pos + len(raw_name)] = raw_name
        name_rva = 0x1000 + (name_pos - 0x200)
        struct.pack_into("<IIIII", buf, desc_pos, 1, 0, 0, name_rva, 1)
        desc_pos += 20
        name_pos += len(raw_name)

    return bytes(buf)


class TestDLLWalker(unittest.TestCase):
    def test_parse_pe_imports_and_detect_missing_and_shadowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dir_a = root / "a"
            dir_b = root / "b"
            dir_a.mkdir()
            dir_b.mkdir()

            dll_path = dir_a / "torch_cuda.dll"
            dll_path.write_bytes(
                _build_minimal_pe64_with_imports(
                    ["cudart64_12.dll", "cudnn64_9.dll", "kernel32.dll"]
                )
            )
            # cudart64_12.dll exists in both dir_a and dir_b (shadowed), cudnn64_9.dll missing
            (dir_a / "cudart64_12.dll").write_bytes(b"MZ")
            (dir_b / "cudart64_12.dll").write_bytes(b"MZ")

            parsed = parse_pe_imports(dll_path)
            self.assertEqual(parsed, ["cudart64_12.dll", "cudnn64_9.dll", "kernel32.dll"])

            res = resolve_windows_dlls(dll_path, search_dirs=[dir_a, dir_b])
            self.assertEqual(res.missing, ["cudnn64_9.dll"])
            self.assertIn("cudart64_12.dll", res.shadowed)
            self.assertEqual(len(res.shadowed["cudart64_12.dll"]), 2)

    def test_inspect_linux_so_parses_missing_and_resolved(self) -> None:
        fake_ldd = (
            "\tlibcudart.so.12 => /usr/local/cuda/lib64/libcudart.so.12 (0x00007f)\n"
            "\tlibcudnn.so.9 => not found\n"
            "\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f)\n"
        )
        res = inspect_linux_so(Path("libtorch_cuda.so"), runner=lambda _: (0, fake_ldd, ""))
        self.assertEqual(res.missing, ["libcudnn.so.9"])
        self.assertIn("libcudart.so.12", res.resolved)

    def test_msvc_duplicate_not_flagged_as_shadowed_gpu_dll(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dir_a = root / "torch_lib"
            dir_b = root / "System32"
            dir_a.mkdir()
            dir_b.mkdir()
            dll_path = dir_a / "torch_cuda.dll"
            dll_path.write_bytes(_build_minimal_pe64_with_imports(["msvcp140.dll"]))
            (dir_a / "msvcp140.dll").write_bytes(b"MZ")
            (dir_b / "msvcp140.dll").write_bytes(b"MZ")
            res = resolve_windows_dlls(dll_path, search_dirs=[dir_a, dir_b])
            self.assertEqual(res.missing, [])
            self.assertEqual(res.shadowed, {})
