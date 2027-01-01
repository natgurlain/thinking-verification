"""Run all standalone Paper 1 test functions across tests/test_*.py."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    passed = 0
    failed = 0
    skipped = 0
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        spec = importlib.util.spec_from_file_location(path.stem, path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fns = [getattr(mod, k) for k in sorted(dir(mod)) if k.startswith("test_") and callable(getattr(mod, k))]
        print(f"=== {path.name} ({len(fns)} tests) ===")
        for fn in fns:
            try:
                fn()
                print(f"  PASS {fn.__name__}")
                passed += 1
            except ModuleNotFoundError as exc:
                if exc.name == "pyarrow" and fn.__name__ == "test_dedup_zero_overlap":
                    print(f"  SKIP {fn.__name__} (optional dependency missing: {exc.name})")
                    skipped += 1
                else:
                    print(f"  FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
                    failed += 1
            except Exception as exc:
                print(f"  FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
                failed += 1
    print(f"\nSUMMARY: {passed} passed, {skipped} skipped (optional deps), {failed} failed")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
