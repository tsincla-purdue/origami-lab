"""Immutable Stage 3.4 activation, including fallback past the first published episode."""

import json
import math

from .pursuit import MODES, RULES, Pursuit
from .pursuit_evidence import Evidence
from .thought import digest


def configuration(mode, path, sheet, encoder):
    if mode not in MODES or (mode == "observe") != (path is None):
        raise ValueError("Only observation runs without a frozen pursuit calibration")
    if sheet is None and mode in ("ordinary", "one", "persistent"):
        raise ValueError("Diagnostic arms require a preselected --pursuit-sheet")
    cal = dict(delta={}, thresholds={})
    if path:
        report = json.loads(path.read_bytes())
        cal = report["calibration"]
        if (
            digest(cal) != report["digest"]
            or cal["rules"] != digest(RULES)
            or cal["encoder"] != encoder
            or not cal["delta"]
        ):
            raise ValueError("Invalid, empty or incompatible pursuit calibration")
        for k, value in cal["delta"].items():
            horizons = {"touch": ["touch"], "vision": ["direct", "return"]}[k]
            if (
                not math.isfinite(value)
                or value < RULES["floor"]
                or any(not math.isfinite(cal["thresholds"][h]) or cal["thresholds"][h] < 0 for h in horizons)
            ):
                raise ValueError("Invalid pursuit thresholds")
    return dict(mode=mode, sheet=sheet, calibration=cal, fingerprint=digest([RULES, cal]))


def activate(store, memory, args, paper, latest):
    saved = store.active.get("stage34")
    expected = latest.get("stage34", {}).get("binding")
    if store.db.execute("SELECT 1 FROM sqlite_master WHERE name='pursuit_activation'").fetchone():
        recorded = json.loads(store.db.execute("SELECT binding FROM pursuit_activation").fetchone()[0])
        if expected and expected != recorded:
            raise ValueError("Stage 3.4 activation and journal disagree")
        expected = recorded
    mode = getattr(args, "stage34", None)
    if not mode:
        if saved or expected:
            raise ValueError("Cannot disable Stage 3.4 on resume or fallback")
        return
    now = memory.s["now"]
    if (
        args.stage33 != "full"
        or not saved
        and (
            (paper and paper["carry"])
            or memory.s["sheet"] != now
            or memory.s["active"]
            or (store.previous is None and not expected)
        )
    ):
        raise ValueError("Stage 3.4 requires a fresh Stage 3.3 Full boundary")
    binding = configuration(
        mode, args.pursuit_calibration, args.pursuit_sheet, memory.thought.binding["encoder"]
    )
    generation = saved["binding"]["generation"] if saved else store.index
    parent = store.db.execute("SELECT state_hash,record FROM ledger WHERE idx=?", (generation,)).fetchone()
    binding.update(
        generation=generation,
        parent=parent[0],
        first=json.loads(parent[1])["decisions"],
        thought=digest(memory.thought.binding),
    )
    length = args.paper_decisions
    if binding["sheet"] is not None and (
        binding["sheet"] < binding["first"]
        or (binding["sheet"] - binding["first"]) % length
        or binding["sheet"] >= int(args.run_target)
    ):
        raise ValueError("Select a scheduled sheet start for this pursuit trial")
    if binding["sheet"] is not None:
        binding.update(length=length, stop=int(args.run_target))
    if (expected and expected != binding) or saved and (not expected or saved["binding"] != binding):
        raise ValueError("Stage 3.4 mode, activation or calibration changed")
    memory.pursuit = Pursuit(binding, now, saved and saved["policy"])
    memory.evidence34 = Evidence(saved and saved["observer"])
