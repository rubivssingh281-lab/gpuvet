"""Pure-Python Windows PE/DLL import-table parser and Linux ldd dependency walker."""

from __future__ import annotations

import os
import platform
import struct
from pathlib import Path

from gpuvet.backends.base import CommandRunner, default_command_runner
from gpuvet.models import DLLCheckResult

MSVC_DLL_PREFIXES = ("msvcp140", "vcruntime140", "vcomp140")

CRITICAL_DLL_PREFIXES = (
    "cudart",
    "cublas",
    "cudnn",
    "curand",
    "cusolver",
    "cusparse",
    "cufft",
    "nvrtc",
    "nvcuda",
    "msvcp140",
    "vcruntime140",
    "vcomp140",
    "amdhip64",
    "rocblas",
)


def _rva_to_offset(rva: int, sections: list[tuple[int, int, int, int]]) -> int | None:
    """Convert a PE Relative Virtual Address (RVA) to a raw file offset."""
    for vaddr, vsize, raw_ptr, raw_size in sections:
        span = max(vsize, raw_size)
        if vaddr <= rva < vaddr + span:
            return raw_ptr + (rva - vaddr)
    return None


def parse_pe_imports(binary_path: Path) -> list[str]:
    """Parse the PE32/PE32+ import directory table purely with struct (zero external deps)."""
    data = binary_path.read_bytes()
    if len(data) < 0x40 or data[:2] != b"MZ":
        raise ValueError(f"Not a valid PE binary: {binary_path}")

    pe_offset = struct.unpack_from("<I", data, 0x3C)[0]
    if pe_offset + 24 > len(data) or data[pe_offset : pe_offset + 4] != b"PE\x00\x00":
        raise ValueError(f"Missing PE signature in {binary_path}")

    num_sections = struct.unpack_from("<H", data, pe_offset + 6)[0]
    opt_header_size = struct.unpack_from("<H", data, pe_offset + 20)[0]
    opt_offset = pe_offset + 24
    magic = struct.unpack_from("<H", data, opt_offset)[0]

    # Import Table is DataDirectory[1]: offset 104 for PE32 (0x10B), 120 for PE32+ (0x20B)
    if magic == 0x20B:
        import_dir_offset = opt_offset + 120
    elif magic == 0x10B:
        import_dir_offset = opt_offset + 104
    else:
        raise ValueError(f"Unsupported PE optional header magic: 0x{magic:x}")

    import_rva, import_size = struct.unpack_from("<II", data, import_dir_offset)
    if import_rva == 0 or import_size == 0:
        return []

    sec_offset = opt_offset + opt_header_size
    sections: list[tuple[int, int, int, int]] = []
    for i in range(num_sections):
        entry = sec_offset + i * 40
        vsize, vaddr, raw_size, raw_ptr = struct.unpack_from("<IIII", data, entry + 8)
        sections.append((vaddr, vsize, raw_ptr, raw_size))

    imp_file_offset = _rva_to_offset(import_rva, sections)
    if imp_file_offset is None:
        return []

    imports: list[str] = []
    pos = imp_file_offset
    while pos + 20 <= len(data):
        orig_first_thunk, _, _, name_rva, first_thunk = struct.unpack_from("<IIIII", data, pos)
        if orig_first_thunk == 0 and name_rva == 0 and first_thunk == 0:
            break
        name_off = _rva_to_offset(name_rva, sections)
        if name_off is not None:
            end = data.find(b"\x00", name_off)
            if end != -1:
                dll_name = data[name_off:end].decode("ascii", errors="ignore").strip()
                if dll_name:
                    imports.append(dll_name)
        pos += 20
    return imports


def _is_critical_dll(dll_name: str) -> bool:
    lower = dll_name.lower()
    return any(lower.startswith(prefix) for prefix in CRITICAL_DLL_PREFIXES)


def resolve_windows_dlls(
    binary_path: Path,
    search_dirs: list[Path] | None = None,
) -> DLLCheckResult:
    """Walk critical DLL imports of a Windows PE binary and detect missing or shadowed DLLs."""
    result = DLLCheckResult(binary_path=str(binary_path))
    try:
        all_imports = parse_pe_imports(binary_path)
    except (OSError, ValueError, struct.error) as exc:
        result.error = str(exc)
        return result

    critical = [dll for dll in all_imports if _is_critical_dll(dll)]
    result.imports = critical

    dirs = list(search_dirs or [])
    if not dirs:
        dirs.append(binary_path.parent)
        path_env = os.environ.get("PATH", "")
        for entry in path_env.split(os.pathsep):
            if entry:
                dirs.append(Path(entry))
        sys32 = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32"
        if sys32 not in dirs:
            dirs.append(sys32)

    for dll in critical:
        matches: list[str] = []
        seen: set[str] = set()
        for folder in dirs:
            candidate = folder / dll
            if candidate.is_file():
                resolved_str = str(candidate)
                key = resolved_str.lower()
                if key not in seen:
                    seen.add(key)
                    matches.append(resolved_str)
        if not matches:
            result.missing.append(dll)
        else:
            result.resolved[dll] = matches[0]
            if len(matches) > 1 and not dll.lower().startswith(MSVC_DLL_PREFIXES):
                result.shadowed[dll] = matches

    return result


def inspect_linux_so(
    binary_path: Path,
    runner: CommandRunner | None = None,
) -> DLLCheckResult:
    """Inspect ELF shared library dependencies via `ldd` on Linux."""
    run = runner or default_command_runner
    result = DLLCheckResult(binary_path=str(binary_path))
    code, stdout, stderr = run(["ldd", str(binary_path)])
    if code != 0:
        result.error = stderr.strip() or f"ldd failed with exit code {code}"
        return result

    for line in stdout.splitlines():
        line = line.strip()
        if "=>" not in line:
            continue
        lib_part, target_part = line.split("=>", 1)
        lib_name = lib_part.strip()
        target = target_part.strip()
        if not _is_critical_dll(lib_name.removeprefix("lib")):
            continue
        result.imports.append(lib_name)
        if "not found" in target:
            result.missing.append(lib_name)
        else:
            resolved_path = target.split("(", 1)[0].strip()
            result.resolved[lib_name] = resolved_path
    return result


def walk_native_dependencies(
    binaries: list[Path],
    runner: CommandRunner | None = None,
) -> list[DLLCheckResult]:
    """Walk native dependencies across Windows PE DLLs or Linux ELF .so files."""
    system = platform.system()
    results: list[DLLCheckResult] = []
    for binary in binaries:
        if system == "Windows" or binary.suffix.lower() == ".dll":
            results.append(resolve_windows_dlls(binary))
        elif system == "Linux" or binary.suffix.lower() == ".so":
            results.append(inspect_linux_so(binary, runner=runner))
    return results
