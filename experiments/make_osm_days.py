"""Two disjoint sets of 100 days on our own road data (data/osm).

    python -m experiments.make_osm_days

    cache/osm_days/tune100/day_8001 .. day_8100    tuning only
    cache/osm_days/test100/day_5001 .. day_5100    final test only, used once

Like the other road instances: the 250 addresses of data/osm, fresh orders per
seed.  The folders are rebuilt from the seeds, so they are not committed;
``manifest.json`` in each set holds the SHA-256 of every file.
"""

from __future__ import annotations

import json
from pathlib import Path

from experiments import make_road_instances as mri

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "cache" / "osm_days"
SETS = {"tune100": range(8001, 8101), "test100": range(5001, 5101)}


def main() -> None:
    mri.ROAD = ROOT / "data" / "osm"
    for name, seeds in SETS.items():
        manifest = {}
        for seed in seeds:
            day = f"day_{seed}"
            manifest[day] = mri.build_instance(day, 250, seed, OUT / name / day)
        (OUT / name / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        print(f"{name}: {len(manifest)} days in {OUT / name}")


if __name__ == "__main__":
    main()
