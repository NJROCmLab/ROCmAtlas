#!/usr/bin/env python3
"""Build the patched MES object and run its PASID submit path on a Linux CPU."""

import argparse
from pathlib import Path
import shlex
import subprocess
import tempfile


MES_C = Path("amd/amdgpu/mes_v12_0.c")
SAVED_CMD = MES_C.with_name(".mes_v12_0.o.cmd")


def compiler_command(driver, kernel_headers):
    with (driver / SAVED_CMD).open(encoding="utf-8") as saved:
        first_line = saved.readline()
    # Kbuild records a compiler command, then an optional objtool command.
    args = shlex.split(first_line.split(":=", 1)[1].split(";", 1)[0])
    if kernel_headers:
        kconfig = next(arg for arg in args if arg.endswith("/include/linux/kconfig.h"))
        old_kernel = kconfig.removesuffix("/include/linux/kconfig.h")
        args = [arg.replace(old_kernel + "/", str(kernel_headers) + "/") for arg in args]
    return [arg for arg in args if not arg.startswith("-Wp,-MMD,")]


def header_options(command):
    """Carry the real include paths, forced includes and configuration into the CPU test."""
    options = []
    it = iter(command[1:])
    for arg in it:
        if arg in ("-I", "-isystem", "-iquote", "-include", "-imacros", "-D", "-U"):
            options.extend((arg, next(it)))
        elif arg.startswith(("-I", "-D", "-U", "-std=")) or arg == "-nostdinc":
            options.append(arg)
    return options


def source_slice(text, start, stop):
    if text.count(start) != 1 or text.count(stop) != 1:
        raise ValueError("Unexpected MES source layout at " + start)
    return text[text.index(start):text.index(stop, text.index(start))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path, help="patched, configured DKMS build tree")
    parser.add_argument("--kernel-headers", type=Path, help="relocated copy of the matching headers")
    args = parser.parse_args()
    driver = args.driver.resolve()
    kernel = args.kernel_headers.resolve() if args.kernel_headers else None
    cc = compiler_command(driver, kernel)
    src = (driver / MES_C).read_text(encoding="utf-8")
    if "MES INV_TLBS pre-recovery" not in src:
        parser.error("apply the pipe 1 patch to the offline driver tree first")

    with tempfile.TemporaryDirectory(prefix="mes-pipe1-test-") as directory:
        scratch = Path(directory)
        obj_cmd = cc.copy()
        obj_cmd[obj_cmd.index("-o") + 1] = str(scratch / "mes_v12_0.o")
        subprocess.run(obj_cmd, cwd=driver, check=True)
        print("PASS: complete mes_v12_0.c compiled with the saved DKMS compiler flags", flush=True)

        # Exercise the actual static functions without linking a kernel or loading a module.
        submit = source_slice(src, "static const char *mes_v12_0_opcodes[]",
                              "static int convert_to_mes_queue_type(")
        pasid = source_slice(src, "static int mes_v12_inv_tlb_convert_hub_id(",
                            "static int mes_v12_0_set_host_trap(")
        (scratch / "mes_pipe1_test_slice.inc").write_text(submit + pasid, encoding="utf-8")
        binary = scratch / "test_pipe1"
        test_c = Path(__file__).resolve().with_name("test_pipe1.c")
        subprocess.run(
            [cc[0], *header_options(cc), "-I" + str(scratch), "-Iamd/amdgpu",
             "-O2", "-m64", "-mno-red-zone", "-fshort-wchar", "-fno-strict-aliasing",
             "-ffunction-sections", "-fdata-sections", "-fno-stack-protector",
             "-fno-pie", "-no-pie", "-Wno-address-of-packed-member",
             "-Werror=implicit-function-declaration",
             "-Wl,--gc-sections", str(test_c), "-o", str(binary)],
            cwd=driver, check=True,
        )
        subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    main()
