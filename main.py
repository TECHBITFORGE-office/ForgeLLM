"""Limit nested BLAS pools in this process before importing NumPy."""
import os
import json
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["detect"]:
            from engine.hardware import detect
            print(json.dumps(detect(), indent=2))
        else:
            from interface.cli import main
            main()
    except (MemoryError, OSError, ValueError, RuntimeError, KeyError, OverflowError) as exc:
        sys.exit(f"ForgeLLM: {exc}")
    except KeyboardInterrupt:
        sys.exit(130)
