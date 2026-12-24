"""Small engineering fixtures only. No production inputs or tuning flags."""

import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from . import continual_lifetime as worker, continue35 as c, develop35 as eye, fixture31
from .bayes_init import fingerprint
from .inspection import Acquisition, InspectionModel
from .fork_lifetime import files
from .lifetime_social import Catalogue
from .lifetime_store import Store, json_bytes
from .pursuit import RULES
from .thought import digest
from .verify31 import compare


def miniature(calibration):
    # Scale the fixture only in this test process and its disposable child workers.
    worker.DEFAULT_PAPER_DECISIONS = c.EPISODE = 4
    c.LENGTH = eye.LENGTH = c.PARENT = 12
    c.TARGET = 30
    c.GEN = 0
    c.CALIBRATION = calibration


def saved_eye(m, experiment):
    model = InspectionModel()
    for h in model.heads:
        h.count = m
    model.value.count = 32
    acq = Acquisition(model, 350017, "learned", True)
    return dict(
        binding=dict(eye.BINDING, experiment=experiment),
        model=model.state(),
        selector=random.Random(31).getstate(),
        shuffle=acq.shuffle.getstate(),
        previous=acq.previous,
        error=0.0,
        entry=None,
        local=None,
        total={"scored": 32},
        scale=0.1,
        B=m,
        I=0,
    )


def parent(work):
    inputs = work / "inputs"
    inputs.mkdir(parents=True)
    fixture31.build(inputs)
    (inputs / "diagnosticCases").write_text("[]")
    hashes = {k: fingerprint(inputs / k) for k in c.INPUTS}
    cal = dict(encoder=hashes["foundation"], rules=digest(RULES), delta=dict(touch=0.03), thresholds=dict(touch=0.12))
    miniature(digest(cal))
    (work / "cal.json").write_bytes(json_bytes(dict(calibration=cal, digest=digest(cal))))
    root = work / "lineage"
    root.mkdir()
    (root / ".writer.lock").touch()
    args = []
    for name in c.INPUTS:
        args.extend(["--stage15-cases" if name == "diagnosticCases" else "--" + name, str(inputs / name)])
    args.extend(["--output", str(root), "--run-target", str(c.START + 12)])
    args.extend("--threads 1 --stage282 --paper-decisions 12 --episode-decisions 4 --train-every 2".split())
    args.extend("--optimizer-steps 1 --storage-mib 512 --min-free-mib 0 --skip-diagnostics".split())
    with patch.object(sys, "argv", ["fixture", *args]):
        args, config = worker.options()
    store = Store(root, config)
    store.paper_policy = c.PaperLifetime(store, 12)
    runner = worker.Lifetime(args, store, config, hashes)
    runner.baseline()
    c.ANCHOR = fingerprint(store.generation(0))
    lineage = dict(lineageId="disposable", anchor=dict(generation=0, decisions=0))
    (root / "lineage.json").write_bytes(json_bytes(lineage))
    Catalogue(store.db, lineage["lineageId"], True)
    plan = dict(
        inputs=hashes,
        config=config,
        social=4096,
        arm="3.5-develop-v1",
        generation=0,
        start=c.START,
        merge=c.MERGE,
        parent=c.ANCHOR,
        lineage=lineage["lineageId"],
        budget=12,
        paperChoices=12,
        maxPhysical=c.START + 12,
        steps=0,
    )
    (work / "plan.json").write_bytes(json_bytes(plan))
    history = sha256()
    (root / "evidence35").mkdir()
    for idx in (1, 2, 3):
        if idx == 2:
            directory = "experiences/00000002"
            cache = root / directory / "cache.pt"
            cache.parent.mkdir()
            worker.save_checkpoint(
                cache,
                dict(
                    kind=worker.EPISODE_KIND,
                    version=1,
                    source="selfDirected",
                    index=idx,
                    inputs=hashes,
                    episode=runner.development[0],
                ),
            )
            runner.replay = [
                dict(index=idx, count=4, directory=directory, fingerprints={"cache.pt": fingerprint(cache)})
            ]
            runner.train(runner.replay, idx)
        b = idx * 4
        events = [
            dict(before=j, after=j + 1, physical=c.START + max(j - 1, 0), action=dict(action="flip"))
            for j in range(b - 4, b)
        ]
        if idx == 1:
            events[0].pop("action")
            events[0].update(switch="beginInspect", legal="beginInspect")
        path = eye.path35(root, idx)
        path.write_bytes(gzip.compress(json_bytes(events), mtime=0))
        h = fingerprint(path)
        state = runner.state(idx)
        state.update(
            decisions=c.START + b - 1,
            stage35=dict(saved_eye(b - 1, digest(plan)), B=b, I=1, evidence=h),
            paper=dict(start=c.START, policySequence=0, carry=dict(experiment=dict(attempts=[]))),
        )
        state["policy"]["executed"] = c.START + b - 1
        posterior = state["policy"]["posterior"]
        posterior["count"] = posterior["initialCount"] + c.START + b - 1
        row = dict(
            B=b, M=b - 1, I=1, sheets=b // 12, active=False, hash=None, total=state["stage35"]["total"], evidence=h
        )
        store.publish(
            state,
            dict(
                episode=idx,
                completed=4 - int(idx == 1),
                decisions=c.START + b - 1,
                stage35=row,
                prospective={},
                training=None,
                trace=None,
                experience=None,
                motorSha256="m",
                tactileSha256="t",
                retinalSha256="r",
                forecastSha256="f",
            ),
        )
        history.update(json.dumps([idx, h, "m", "t", "r", "f"]).encode())
    receipt = dict(
        parent=c.ANCHOR,
        experiment=digest(plan),
        B=b,
        M=b - 1,
        I=1,
        sheets=1,
        generation=idx,
        physical=c.START + b - 1,
        optimizerSteps=1,
        totals=row["total"],
        history=history.hexdigest(),
        checkpoint=fingerprint(store.generation(idx)),
    )
    (work / "summary.json").write_bytes(json_bytes(receipt))
    store.db.close()
    return receipt


class Revision(unittest.TestCase):
    def test_dirty_source(self):
        with patch.object(subprocess, "check_output", side_effect=["abc\n", b" M worldmodel/agent.py\n"]):
            with self.assertRaisesRegex(ValueError, "local runtime changes"):
                c.source_revision()


class Selection(unittest.TestCase):
    def test_one_winner(self):
        for mode in ("inspection", "guided", "thought", "recall"):
            with self.subTest(mode=mode):
                self.decision(mode)

    def decision(self, mode):
        from types import SimpleNamespace
        from .autobiography_policy import PersonalPolicy, sensory
        from .test_next_view import NextViewTests
        from .test_pursuit import Play
        from .pursuit_evidence import Evidence
        from .thought_ledger import Observer
        from .test_spatial import move, observation, reading
        from .test_thought import model, tick
        from .observation import action_tensor

        fixture = NextViewTests()
        agent = fixture.setup_view()
        action, _ = fixture.choose(agent, [move(0.2)])
        agent.observe(action, observation(reading(0.2)), visual=fixture.frame(1))
        actions = [move(-0.5), move(-0.1), move(0.25), move(0.6), move(1.5)]
        values, contexts, counts = agent.score_bayesian(actions, agent.candidate_inputs(actions))
        target = agent.bayes.predict(values[0])[3].float()
        play = Play()
        item = play.source["Q"]
        item["target"]["touch"] = target
        m = agent.autobiography = PersonalPolicy("full", 17, "test", 0, 100, "test")
        m.thought, m.observer, m.evidence34, m.pursuit = model(), Observer(), Evidence(), play.policy
        m.s.update(pool=play.source, ready=200)
        if mode == "guided":
            m.pursuit.s["focus"]["target"] = target.tolist()
            m.pursuit.cal["delta"]["touch"] = 1e-9
        else:
            m.pursuit.s["focus"] = None
        if mode == "thought":
            tick(m.thought, m.s["pool"], "Q")
            m.s["now"] = m.pursuit.s["now"] = 101
        if mode == "recall":
            item.update(last=None, recalls=0, birth=0, score=0.4, distinct=0.5, returns=0, failures=0)
            item["path"][0].update(cue=sensory(agent.online[-1], agent.mode, agent.motor, True), action=actions[2])
            m.s["ready"] = 0
            agent.epsilon = 1.0
        agent.executed = c.START + 1000
        state = saved_eye(1000, "fixture")
        agent.eye35 = e = eye.Eye(
            SimpleNamespace(
                memory=m,
                agent=agent,
                continuation35=dict(experiment="fixture", until=c.TARGET),
                store=SimpleNamespace(root=None, active=dict(stage35=state)),
            )
        )
        e.begin(agent)
        before = agent.bayes.count
        self.assertEqual(e.request(agent, "beginInspect", 10), "beginInspect")
        e.frame(agent, fixture.frame(1))
        self.assertEqual((e.B, e.I, agent.bayes.count, m.thought.pending), (1001, 1, before, None))
        self.assertIsNone(e.request(agent, "endInspect", 9))
        # Only candidate 2 is in frame. A controlled posterior puts its
        # revised score just above the original maximum.
        e.acq.field = torch.ones_like(agent.visual_field)
        e.model.heads[1].B[-1].fill_(1)
        scores = torch.tensor([0, 0.25, 1.0000002 - 0.10000001 / 1.1, 1.0, 1.0000001], dtype=torch.double)
        with (
            patch.object(agent, "score_bayesian", return_value=((*values[:-1], scores), contexts, counts)),
            patch.object(m.rng, "randrange", return_value=0),
            patch.object(agent.rng, "randrange", return_value=2),
            patch.dict(RULES, near=0),
        ):
            action, log = fixture.choose(agent, actions)
        i = 3 if mode in ("guided", "thought") else 2
        if mode == "recall":
            self.assertTrue(log["stage31"]["flags"]["personal"])
            self.assertEqual(log["stage33"]["reason"], "recall")
            self.assertNotIn("rank", e.current)
        else:
            rank = e.current["rank"]
            self.assertEqual((rank["ordinaryIndex"], rank["proposalIndex"]), (4, 2))
            self.assertEqual(rank["scores"], scores.tolist())
            self.assertLessEqual(max(rank["bonuses"]), rank["cap"])
            self.assertEqual(log["stage33"]["personal"], actions[2])
        if mode == "thought":
            self.assertTrue(log["stage33"]["live"])
        self.assertEqual(action, actions[i])
        self.assertEqual(agent.pending.context, contexts[i])
        self.assertEqual(log["stage33"]["actual"], action)
        e.seal(agent, action, log)
        x = e.acq.pending[0][1]
        self.assertTrue(torch.equal(x[53:62], action_tensor(action)))
        old = e.model.heads[1].B.clone()
        agent.observe(action, observation(reading(action["at"]["x"])), visual=fixture.frame(2))
        e.observe(agent, action, True)
        e.frame(agent, fixture.frame(2))
        m.observer.verify([log])
        if mode == "guided":
            event = m.observer.rows[0]["pursuit"]
            self.assertEqual(event["base"], actions[2])
            self.assertTrue(event["switch"])
            self.assertEqual(event["checks"], 1)
            self.assertEqual(e.stats["changedScored"], 0)
        self.assertTrue(torch.equal(e.model.heads[1].B, old + torch.outer(x, agent.online[-1]["tactile"].double())))
        self.assertEqual((agent.bayes.count, e.B, e.I, e.model.value.count), (before + 1, 1002, 1, 33))
        self.assertEqual(e.events[-1]["credit"], "entry")
        for record in (e.events[-1], m.s["window"][-1], agent.experience[-1]):
            self.assertEqual(record["action"], action)


@unittest.skipUnless((c.REPO / ".worldmodel-build/index.js").exists(), "build with npm run worldmodel:build")
class Continuation(unittest.TestCase):
    def test_fork_resume(self):
        with TemporaryDirectory() as tmp, patch.multiple(
            c,
            GEN=c.GEN,
            LENGTH=c.LENGTH,
            PARENT=c.PARENT,
            EPISODE=c.EPISODE,
            ANCHOR=c.ANCHOR,
            CALIBRATION=c.CALIBRATION,
            TARGET=c.TARGET,
        ), patch.object(worker, "DEFAULT_PAPER_DECISIONS", 250), patch.object(eye, "LENGTH", eye.LENGTH):
            base = Path(tmp)
            src, left, right = (base / name for name in ("parent", "whole", "restart"))
            receipt = parent(src)
            original = files(src)
            plan = c.read(src / "plan.json")
            empty = dict(parent=receipt["checkpoint"], sheets=[], digest=digest([]))
            with c.stopped(src, plan) as store:
                with self.assertRaisesRegex(ValueError, "ancestry"):
                    c.verify(store, plan, dict(receipt, checkpoint="other"), plan["inputs"])
                with self.assertRaisesRegex(ValueError, "receipt history"):
                    c.verify(store, plan, dict(receipt, history="other"), plan["inputs"])
                with self.assertRaisesRegex(ValueError, "frozen inputs"):
                    c.verify(store, plan, receipt, dict(plan["inputs"], cache="other"))
                with patch.dict(store.active["stage35"]["binding"], weight=1):
                    with self.assertRaisesRegex(ValueError, "learned eye"):
                        c.verify(store, plan, receipt, plan["inputs"])
                with patch.dict(store.active["stage282"], sheet={"start": 123}):
                    with self.assertRaisesRegex(ValueError, "sheet boundary"):
                        c.verify(store, plan, receipt, plan["inputs"])
            with self.assertRaisesRegex(ValueError, "exclusions"):
                c.identity(plan, receipt, src / "cal.json", dict(empty, parent="foreign"), False)
            with self.assertRaisesRegex(ValueError, "incompatible"):
                c.identity(dict(plan, inputs=dict(foundation="wrong")), receipt, src / "cal.json", empty, False)
            with patch.object(c, "CALIBRATION", "other"), self.assertRaisesRegex(ValueError, "digest"):
                c.identity(plan, receipt, src / "cal.json", empty, False)
            wrapper = base / "worker"
            wrapper.write_text(f"""#!/bin/sh
if [ "$1" = "-u" ]; then shift; fi
shift 2
exec {shlex.quote(sys.executable)} -u -m worldmodel.test_continue35 {c.ANCHOR} {c.CALIBRATION} "$@"
""")
            wrapper.chmod(0o700)
            run = c.command

            def command(work, plan):
                cmd = run(work, plan)
                cmd[cmd.index("--python") + 1] = str(wrapper)
                return cmd

            with patch.object(c, "command", command):
                c.prepare(src, left, src / "cal.json", preflight=True)
                self.assertFalse(left.exists())
                c.prepare(src, left, src / "cal.json")
                shutil.copytree(left, right)
                c.launch(left)
                with patch.dict(os.environ, CLYDIE_TEST_INTERRUPT_GENERATION="5"):
                    with self.assertRaises(subprocess.CalledProcessError):
                        c.launch(right)
                self.assertFalse((right / "joint-summary.json").exists())
                with (
                    patch.object(c, "source_revision", return_value="different"),
                    patch.object(subprocess, "run") as run_worker,
                ):
                    with self.assertRaisesRegex(ValueError, "continuation revision"):
                        c.launch(right)
                    run_worker.assert_not_called()
                first = torch.load(right / "lineage/generations/00000004.pt", weights_only=True)
                self.assertTrue(first["stage35"]["local"])
                self.assertEqual(first["replay"][0]["index"], 2)
                self.assertEqual(first["stage35"]["I"], 2)
                self.assertEqual(first["optimizerSteps"], 2)
                self.assertTrue(all(v["step"].item() == 2 for v in first["optimizer"]["state"].values()))
                self.assertEqual(first["stage35"]["binding"]["experiment"], receipt["experiment"])
                self.assertEqual(first["stage35"]["model"]["heads"][0]["count"], 14)
                self.assertGreaterEqual(first["stage35"]["model"]["value"]["count"], 32)
                self.assertEqual(first["stage31"]["arm"], "full")
                self.assertEqual(first["stage31"]["memory"]["pool"], {})
                self.assertEqual(first["stage33"]["binding"]["mode"], "full")
                self.assertEqual(first["stage33"]["config"]["viewTouchFeatureScale"], 0.352)
                self.assertEqual(first["stage31"]["memory"]["parent"], receipt["checkpoint"])
                self.assertEqual(first["stage33"]["binding"]["experiment33b"]["name"], c.PROFILE)
                self.assertEqual(first["stage34"]["binding"]["mode"], "guided")
                with patch.dict(os.environ, CLYDIE_TEST_INTERRUPT_GENERATION="8"):
                    with self.assertRaises(subprocess.CalledProcessError):
                        c.launch(right)
                pending = torch.load(right / "lineage/generations/00000007.pt", weights_only=True)
                self.assertEqual(pending["stage34"]["policy"]["focus"]["phase"], "waiting")
                c.launch(right)
            self.assertEqual(files(src), original)

            def result(path):
                root = path / "lineage"
                status = c.read(root / "status.json")
                self.assertEqual(c.read(path / "summary.json"), receipt)
                joint = c.read(path / "joint-summary.json")
                binding = c.read(path / "continuation.json")
                self.assertEqual(joint["sourceRevision"], c.source_revision())
                self.assertEqual(joint["parent"], receipt["checkpoint"])
                self.assertEqual(joint["continuation"], digest(binding))
                self.assertEqual(joint["generation"], status["episodes"])
                checkpoint = root / "generations" / f"{status['episodes']:08d}.pt"
                self.assertEqual(joint["checkpoint"], fingerprint(checkpoint))
                for key in ("B", "M", "I", "sheets", "evidence"):
                    self.assertEqual(joint[key], status["stage35"][key])
                self.assertEqual(status["stage35"]["B"], 30)
                self.assertGreater(status["stage35"]["I"], 0)
                self.assertEqual(status["stage35"]["sheets"], 2)
                self.assertGreater(status["optimizerSteps"], 1)
                self.assertEqual(status["decisions"], c.START + 30 - status["stage35"]["I"])
                rows = list(map(json.loads, (root / "metrics.jsonl").read_bytes().splitlines()))[4:]
                for row in rows:
                    # torch.save object aliasing can change encoded size after reload.
                    row["stage33"].pop("policyBytes")
                self.assertEqual(sum(len(r["stage282"]["finishedSheets"]) for r in rows), 1)
                self.assertEqual(rows[-1]["stage35"]["B"] - rows[-2]["stage35"]["B"], 2)
                last = torch.load(sorted((root / "generations").glob("*.pt"))[-1], weights_only=True)
                return (
                    [
                        {
                            k: r[k]
                            for k in (
                                "motorSha256",
                                "forecastSha256",
                                "retinalSha256",
                                "tactileSha256",
                                "stage31",
                                "stage33",
                                "stage34",
                                "stage35",
                            )
                        }
                        for r in rows
                    ],
                    last,
                )

            compare(result(left), result(right))


if __name__ == "__main__":
    c.ANCHOR = sys.argv.pop(1)
    miniature(sys.argv.pop(1))
    # Stage a waiting offer on both copies, from a real first-sheet memory.
    # This tests the persisted waiting state independently of spontaneous adoption.
    publish = worker.thought_store.publish

    def with_offer(store, memory, state, *rest):
        if state["index"] == 7:
            item = next(iter(memory.s["pool"].values()))
            memory.pursuit.s["focus"] = dict(
                id=item["id"],
                at=memory.s["now"] - 1,
                root=memory.s["now"] - 2,
                end=item["path"][-1]["decision"],
                phase="waiting",
                channel="touch",
                target=item["target"]["touch"].tolist(),
            )
        publish(store, memory, state, *rest)

    worker.thought_store.publish = with_offer
    worker.main()
