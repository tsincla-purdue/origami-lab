"""One bounded experimental sheet. No lifetime importer, worker, extension or social endpoint."""

import argparse
import base64
import json
import shutil
import subprocess
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import torch

from . import bayes_init, checkpoint, visuotactile
from .agent import Agent, Proposal
from .bayes import HABITUATED
from .inspection import MODES, Acquisition, InspectionModel, camera
from .lifetime_store import atomic_bytes, json_bytes, writer_lock
from .observation import action_tensor, encode_grounded
from .retinal_data import decode_frame

ROOT = Path(__file__).resolve().parents[1]
VERSION = "inspection-1"
MIB = 1 << 20


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def frame_id(frame):
    return sha256(base64.b64decode(frame)).hexdigest() if frame else None


def inputs(data):
    paths = [data / name for name in ("foundation", "bayes")]
    return dict(zip(("foundation", "bayes"), map(bayes_init.fingerprint, paths), strict=True))


def physical(data, seed):
    base = checkpoint.load(data / "foundation", visuotactile.KIND)
    initial = checkpoint.load(data / "bayes", bayes_init.KIND)
    if initial["provenance"]["base"] != bayes_init.fingerprint(data / "foundation"):
        raise ValueError("Mismatched physical inputs")
    model = visuotactile.restore(base)
    if model.config.step != 0.01:
        raise ValueError("Incompatible motor interval")
    agent = Agent(base, seed, initialized=initial, mechanism=HABITUATED, spatial_model=model)
    agent.opening_resistance = True
    return agent


@contextmanager
def host(seed, budget, commands):
    with subprocess.Popen(
        ["node", "scripts/inspection-host.mjs", str(seed), str(budget), str(commands)],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as child:

        def send(op, **payload):
            child.stdin.write(json.dumps(dict(op=op, **payload)) + "\n")
            child.stdin.flush()
            raw = child.stdout.readline()
            if not raw:
                raise RuntimeError("Inspection host failed before verification")
            return json.loads(raw)

        try:
            yield send
        finally:
            child.stdin.close()


def propose_script(agent, choice):
    motor = action_tensor(choice)
    touch = torch.from_numpy(agent.spatial.query([choice]))
    x = agent.model.candidate_inputs(motor[None], touch, agent.retina, agent.visual_field, agent.motor_tensor)
    values, contexts, _ = agent.score_bayesian([choice], x)
    feat = values[0][0]
    agent.pending = Proposal(
        choice, motor, agent.bayes.predict(feat), values[-1][0].item(), feat, contexts[0]
    )


def snapshot(acquisition, agent, state):
    # The physical prefix reconstructs transient agent state. Store the current stream as an
    # additional check rather than assuming that an episode number gives a decision count.
    return {
        "model": acquisition.model.state(),
        "policy": agent.policy_state(),
        "entry": acquisition.entry,
        "selectorRng": acquisition.rng.getstate(),
        "shuffleRng": acquisition.shuffle.getstate(),
        "previous": acquisition.previous,
        "error": acquisition.error,
        "pending": acquisition.pending,
        "inspecting": acquisition.active,
        "pose": agent.motor,
        "crop": state["local"],
    }


@torch.no_grad()
def run_sheet(
    data,
    seed,
    budget,
    mode,
    model=None,
    *,
    learn=True,
    script=None,
    rerank=False,
    episode=32,
    commands=32768,
    stop=None,
    callback=None,
):
    if mode not in MODES or (mode == "script") != (script is not None):
        raise ValueError("Supply choices only for scripted diagnostics")
    if not (
        0 <= seed <= 0x7FFFFFFF and 1 <= budget <= 250 and 1 <= episode <= 250 and 1 <= commands <= 32768
    ):
        raise ValueError("Invalid disposable sheet limits")
    if script is not None and len(script) != budget:
        raise ValueError("Script length must match the choice budget")
    model = model or InspectionModel()
    agent = physical(data, seed)
    policy = Acquisition(model, seed, mode, learn)
    model_start = [model.heads[0].count, model.value.count]
    rows = []
    with host(seed, budget, commands) as send:
        state = send("reset")
        wide = state["wide"]
        agent.reset(state["observation"], "full", wide)
        initial = frame_id(wide)
        while not state["done"] and state["B"] != stop:
            b, m, i = (state[k] for k in ("B", "M", "I"))
            scripted = script[b] if script is not None else None
            legal = None if agent.bout_left else state["legal"]
            unspent = policy.entry is not None
            switch, selector = policy.select(agent, legal, scripted)
            row = {
                "generation": b // episode + 1,
                "selector": selector,
                "mode": agent.mode,
                "motor": agent.motor,
                "wideBefore": frame_id(wide),
                "localBefore": frame_id(state["local"]),
                "active": policy.active,
                "preVisible": bool(agent.retina.available),
            }
            if switch:
                action = {"action": switch}
                if unspent and switch == "endInspect":
                    row["censored"] = True
                if scripted is not None and scripted != action:
                    raise ValueError("Optical choices take no arguments")
            else:
                if scripted is not None:
                    action = scripted
                    propose_script(agent, action)
                else:
                    action, log = agent.decide()
                    action, ranking = policy.rerank(agent, action, log, apply=rerank)
                    row.update(ranking=ranking, exploratory=log["randomExploration"])
                row["forecast"] = policy.seal(agent, action)
                row["forecastId"] = digest([b, m, action, row["forecast"]])
            result = send("choose", choice=action)
            row.update(choice=action, closure=result["closure"], commands=result["commands"])
            if not result["complete"]:
                policy.pending = policy.entry = None
                policy.boundary(agent, None)
                agent.observe(action, None, complete=False)
                state = dict(state, done=True, local=None, commands=result["commands"])
                row.update(partial=True, censored=True, readings=result["readings"], B=b, M=m, I=i)
                rows.append(row)
                break
            state = result
            if (state["B"], state["M"], state["I"]) != (b + 1, m + int(not switch), i + int(bool(switch))):
                raise ValueError("Optical and physical clocks disagree")
            if not switch:
                observation = state["observation"]
                grounded = encode_grounded(observation, agent.motor, action)
                target = agent.model.encode([grounded.tactile.tokens], [grounded.spatial])[0][0]
                row["forecast"].update(policy.settle(target))
                wide = state["wide"]
                physical_log = agent.observe(action, observation, visual=wide)
                row.update(
                    touch=digest(observation),
                    outcome=agent.sense["outcome"],
                    contact=agent.sense["contact"],
                    physicalLoss=physical_log["predictionLoss"],
                    returned=not row["preVisible"] and bool(agent.retina.available),
                )
            policy.boundary(agent, state["local"])
            row.update(
                B=state["B"],
                M=state["M"],
                I=state["I"],
                wide=frame_id(wide),
                local=frame_id(state["local"]),
                localOffsets=decode_frame(state["local"]).offsets.tolist() if policy.active else None,
                visible=bool(agent.retina.available),
                crop=camera(agent.motor) if policy.active else None,
                channel=(
                    "observed" if policy.field is not None else "unavailable" if policy.active else "off"
                ),
                updates=model.heads[0].count,
                valueUpdates=model.value.count,
            )
            rows.append(row)
            if callback and not state["done"] and (b + 1) % episode == 0:
                send("verify")
                callback(rows, snapshot(policy, agent, state))
        evidence = send("seal")
        if state["done"]:
            if policy.entry is not None:
                rows[-1]["censored"] = True
            policy.entry = None
            policy.boundary(agent, None)
            state["local"] = None
        if agent.executed != state["M"] or state["B"] != state["M"] + state["I"]:
            raise ValueError("Physical evidence count mismatch")
        trace = {
            "version": VERSION,
            "seed": seed,
            "mode": mode,
            "initial": initial,
            "rows": rows,
            "episode": episode,
            "budget": budget,
            "commandLimit": commands,
            "learning": learn,
            "rerank": rerank,
            "startUpdates": model_start,
            "sheet": seed,
            "parent": digest(inputs(data)),
            "B": state["B"],
            "M": state["M"],
            "I": state["I"],
            "complete": state["done"],
            "evidence": evidence,
        }
        return trace, snapshot(policy, agent, state)


def check_equal(x, y):
    if isinstance(x, torch.Tensor):
        equal = torch.equal(x, y)
    elif isinstance(x, dict):
        equal = x.keys() == y.keys()
        for k in x.keys() & y.keys():
            check_equal(x[k], y[k])
    elif isinstance(x, (tuple, list)):
        equal = len(x) == len(y)
        for a, b in zip(x, y):
            check_equal(a, b)
    else:
        equal = x == y
    if not equal:
        raise ValueError("Experimental checkpoint or replay mismatch")


def publish(root, state):
    stream = BytesIO()
    torch.save(state, stream)
    data = stream.getvalue()
    if len(data) > 32 * MIB or shutil.disk_usage(root).free < 1024 * MIB + len(data):
        raise ValueError("Inspection checkpoint exceeds storage reserve")
    atomic_bytes(root / "inspection.pt", data)


def experiment(
    data,
    output,
    seed,
    budget,
    mode,
    *,
    script=None,
    episode=32,
    rerank=False,
    resume=False,
    pause=False,
    commands=32768,
):
    binding = {
        "version": VERSION,
        "inputs": inputs(data),
        "seed": seed,
        "budget": budget,
        "mode": mode,
        "script": digest(script),
        "episode": episode,
        "rerank": rerank,
        "commands": commands,
        "engine": bayes_init.fingerprint(ROOT / ".worldmodel-build/index.js"),
        "optics": visuotactile.CAMERA,
        "scale": 8,
    }
    if any((directory / "lifetime.sqlite3").exists() for directory in [output, *output.parents]):
        raise ValueError("Keep experimental output outside lifetime directories")
    if not resume:
        output.mkdir()
    path = output / "inspection.pt"
    if resume and (not path.is_file() or path.is_symlink() or (output / "lifetime.sqlite3").exists()):
        raise ValueError("Expected a disposable inspection checkpoint")
    with writer_lock(output / "inspection.lock"):
        old = torch.load(path, weights_only=True) if resume else None
        if resume and (not old or old["binding"] != binding):
            raise ValueError("Incompatible optical experiment")
        previous = len(old["trace"]["rows"]) if old else 0
        verified = not resume

        def commit(rows, snapshot):
            nonlocal verified
            if len(rows) < previous:
                return
            if not verified:
                check_equal(old["trace"]["rows"], rows)
                check_equal(old["state"], snapshot)
                verified = True
                return
            publish(output, {"binding": binding, "trace": {"rows": rows}, "state": snapshot})

        stop = min(previous + episode, budget) if pause else None
        trace, state = run_sheet(
            data,
            seed,
            budget,
            mode,
            script=script,
            episode=episode,
            rerank=rerank,
            commands=commands,
            stop=stop,
            callback=commit,
        )
        trace.update(lineage=digest(binding))
        if not verified:
            check_equal(old["trace"], trace)
            check_equal(old["state"], state)
        publish(output, {"binding": binding, "trace": trace, "state": state})
        export = json_bytes(trace)
        if len(export) > 32 * MIB or shutil.disk_usage(output).free < 1024 * MIB + len(export):
            raise ValueError("Trace exceeds storage reserve")
        atomic_bytes(output / "trace.json", export)
        return trace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--mode", choices=MODES, default="off")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--budget", type=int, default=64)
    p.add_argument("--episode", type=int, default=32)
    p.add_argument("--commands", type=int, default=32768)
    p.add_argument("--script", type=Path)
    for flag in ("resume", "pause", "rerank"):
        p.add_argument("--" + flag, action="store_true")
    args = vars(p.parse_args())
    if args["script"]:
        args["script"] = json.loads(args["script"].read_text())
    torch.set_num_threads(1)
    result = experiment(**args)
    print({k: result[k] for k in ("lineage", "B", "M", "I", "complete")})


if __name__ == "__main__":
    main()
