"""R0: run eval.timing_stress unchanged, but write its metrics.json to results/R0_reproduction/timing_stress/.

timing_stress.main() always writes to results/timing_stress/metrics.json (the released file). This wrapper redirects that one
write and nothing else, so the released file stays untouched. Usage: python -m voicegate.eval.rev_r0_timing
"""

import pathlib

from voicegate.config import project_root
from voicegate.eval import timing_stress


def main() -> None:
    root = project_root()
    released = (root / "results/timing_stress/metrics.json").resolve()
    out = root / "results/R0_reproduction/timing_stress"
    out.mkdir(parents=True, exist_ok=True)
    orig = pathlib.Path.write_text

    def redirect(self, data, *a, **k):
        if pathlib.Path(self).resolve() == released:
            return orig(out / "metrics.json", data, *a, **k)
        return orig(self, data, *a, **k)

    pathlib.Path.write_text = redirect
    try:
        timing_stress.main()
    finally:
        pathlib.Path.write_text = orig


if __name__ == "__main__":
    main()
