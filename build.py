"""Build the private x64 CPU kernel with the venv-local Zig C compiler."""
from pathlib import Path
import os
import subprocess
import sys

root = Path(__file__).resolve().parent
if __name__ == "__main__":
    cache = str(root/".zig-cache")
    env = dict(os.environ, ZIG_GLOBAL_CACHE_DIR=cache, ZIG_LOCAL_CACHE_DIR=cache)
    variants = {"forge":[], "forge_fast":["-DFORGE_FAST"],
                "forge_tile":["-DFORGE_FAST","-DFORGE_TILE"],
                "forge_dynamic":["-DFORGE_FAST","-DFORGE_TILE","-DFORGE_DYNAMIC"]}
    names = ["forge_dynamic"] if "--dynamic" in sys.argv else ["forge_tile"] if "--tile" in sys.argv else (
            ["forge_fast"] if "--fast" in sys.argv else variants)
    linux = sys.platform.startswith("linux") or "--linux" in sys.argv
    extra = ["-pthread","-fPIC","-lm"] if linux else []
    if "--linux" in sys.argv and sys.platform=="win32":
        extra += ["-target","x86_64-linux-gnu.2.31"]
    for name in names:
        flags = variants[name]
        target = "kernels/"+name+(".so" if linux else ".dll")
        subprocess.run([sys.executable, "-m", "ziglang", "cc", "-shared", "-O3",
                        "-mavx2", "-mfma", "-mf16c", "-ffp-contract=fast",
                        *extra, *flags, "kernels/forge.c", "-o", target], cwd=root, env=env, check=True)
