"""A transactional Stage 2.5 worker using the existing visuotactile play protocol."""

import argparse
from collections import Counter
from copy import deepcopy
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil
from time import perf_counter, process_time

import numpy as np
import torch

from . import checkpoint, autobiography_evidence
from .autobiography import CONFIG as MEMORY_CONFIG
from .autobiography_policy import PersonalPolicy
from . import thought_store
from .thought import MODES
from .pursuit import MODES as PURSUIT_MODES
from .agent import serve
from .bayes import HABITUATED
from .bayes_init import KIND as BAYES_KIND, fingerprint
from .evaluate_temporal import horizon_report, train_summary
from .lifetime_diagnostics import assess
from .lifetime_construction import MECHANICS_VERSION, accumulate_sheets, observe_episode, update_gallery
from .lifetime_experience import (LEARN_FIELDS, MOTOR_OBSERVATIONS, PairedAgent, autonomous_contact_categories,
                                  behavior, merge_metrics, replay_cache, selected_gain_histogram, summary_metrics,
                                  verify_online)
from .lifetime_extension import authorize, check_plan, recovery_history
from .lifetime_paper import DEFAULT as DEFAULT_PAPER_DECISIONS, PaperLifetime
from .lifetime_specimens import migrate, preserve, selection
from .lifetime_social import (INDEX, Catalogue, autonomous_ranges, autonomous_segments, checked_human_evidence,
                              detailed_selection, material_transformations, observations, retrieval_specimen)
from .lifetime_social_storage import POLICY, deployment
from .next_view import NextView
from .visual_curiosity import VisualCuriosity
from .lifetime_store import (KIND, Store, atomic_bytes, json_bytes, retained_episodes, save_checkpoint,
                             sync_directory, sync_file, writer_lock)
from .observation import fields
from .retinal_data import CAMERA, RECORD, tensors, validate
from .spatial_sensory import class_balance
from .temporal import KIND as TEMPORAL_KIND, Temporal, load_foundation
from .temporal_cache import load_cache, read_json
from .train_temporal import OBJECTIVES, TERMS, forward, pack_batch

EPISODE_KIND = "clydie-wm-lifetime-perception"
MIB = 1024 ** 2


def freeze_record(path, content):
    with path.open("xb") as target:
        with gzip.GzipFile(fileobj=target, mode="wb", mtime=0, filename="") as archive:
            archive.write(content)
    sync_file(path)


def temporal_file(path, saved, model):
    checkpoint.save({"kind": TEMPORAL_KIND, "version": 1, "dynamics": model.dynamics.state_dict(),
                     "provenance": saved["provenance"], "variance": saved["variance"],
                     "options": saved["options"]}, path)
    sync_file(path)


def step_loss(model, episodes, scale, weights, generator):
    outputs = {name: None for name in OBJECTIVES}
    loss = 0.
    for name, terms, counts, examples in forward(model, pack_batch(episodes), scale, weights, generator):
        outputs[name] = {"examples": examples, **counts, **{key: v.detach().item() for key, v in terms.items()}}
        loss = loss + OBJECTIVES[name] * sum(TERMS[key] * value for key, value in terms.items())
    return loss, outputs


def sample_sources(replay, current, interval, development, generator):
    recent = [row for row in replay if row["index"] > current - interval]
    if not recent:
        raise ValueError("Continual training requires an episode from the recent interval.")
    first = recent[int(torch.randint(len(recent), (), generator=generator))]
    other = [row for row in replay if row["index"] <= current - interval]
    if not other:
        other = [row for row in recent if row["index"] != first["index"]]
    chosen = [first]
    if other:
        chosen.append(other[int(torch.randint(len(other), (), generator=generator))])
    dev = [development[i] for i in torch.randperm(len(development), generator=generator)[:2]]
    return chosen, dev


def snapshot_digest(data):
    contents = BytesIO()
    torch.save(data, contents)
    return sha256(contents.getbuffer()).hexdigest()


def input_identities(args):
    inputs = {name: fingerprint(getattr(args, name)) for name in ("foundation", "temporal", "cache", "bayes")}
    if args.stage15_cases:
        inputs["diagnosticCases"] = fingerprint(args.stage15_cases)
    return inputs


class Lifetime:
    def __init__(self, args, store, configuration, inputs):
        self.args, self.store, self.configuration = args, store, configuration
        self.paper = store.paper_policy
        self.continuation35 = None
        if getattr(args, "continuation35", False):
            from .continue35 import verify_branch
            self.continuation35 = verify_branch(store, args, inputs)
        elif "stage35" in (store.active or {}):
            raise ValueError("Checkpointed inspection requires the verified continuation worker")
        self.committed_paper = store.active.get("paper") if store.active else None
        self.base = load_foundation(args.foundation)
        self.saved = checkpoint.load(args.temporal, TEMPORAL_KIND)
        self.data = load_cache(args.cache, args.foundation)
        self.inputs = inputs
        if (self.saved["provenance"]["foundation"] != self.inputs["foundation"]
                or self.saved["provenance"]["cache"] != self.inputs["cache"]
                or self.saved["variance"] != self.data["variance"]):
            raise ValueError("The Stage 2 checkpoint, frozen foundation and developmental cache must be the original matched artifacts.")
        initialized = checkpoint.load(args.bayes, BAYES_KIND)
        if initialized["provenance"]["base"] != self.inputs["foundation"]:
            raise ValueError("Use the Stage 1.5 Bayesian head trained on the same frozen features.")
        self.adaptive, self.frozen = [Temporal(self.base) for _ in range(2)]
        for model in (self.adaptive, self.frozen):
            model.dynamics.load_state_dict(self.saved["dynamics"])
            model.eval()
        self.frozen.requires_grad_(False)
        self.agent = PairedAgent({}, args.seed, initialized=initialized, mechanism=HABITUATED,
                                 spatial_model=self.base, models=(self.adaptive, self.frozen))
        self.agent.base_fingerprint = self.inputs["foundation"]
        self.agent.initial_fingerprint = self.inputs["bayes"]
        self.agent.on_episode_start = self.start_episode
        self.sheet_memory = None
        self.mechanics = args.mechanics
        mechanical_state = (store.active or {}).get("stage282")
        if mechanical_state and (mechanical_state["version"], mechanical_state["mechanics"]) != (
                MECHANICS_VERSION, self.mechanics):
            raise ValueError("Resume with the recorded Stage 2.8.2 mechanics and version.")
        if self.mechanics and mechanical_state is None:
            paper = self.paper.next()
            if paper and paper["carry"]:
                raise ValueError("Activate Stage 2.8.2 at a fresh paper boundary.")
        self.construction_sheet = mechanical_state.get("sheet") if mechanical_state else None
        self.construction_gallery = mechanical_state.get("gallery", []) if mechanical_state else []
        self.construction_alternates = mechanical_state.get("galleryAlternates", []) if mechanical_state else []
        self.construction_totals = mechanical_state.get("totals", {}) if mechanical_state else {}
        self.agent.opening_resistance = self.mechanics in ("resistance", "both")
        self.agent.record_opening_offers = self.mechanics is not None
        self.visual_key = "stage281" if args.stage281 else "stage28" if args.stage28 else None
        active = store.active or {}
        for stage in ("stage28", "stage281"):
            if stage in active and self.visual_key != stage:
                raise ValueError(f"Resume this intervention with --{stage}. Start a new predictor from a pre-intervention copy.")
        visual_state = active.get(self.visual_key)
        self.optimizer = torch.optim.AdamW(self.adaptive.dynamics.parameters(), lr=args.learning_rate)
        self.training_rng = torch.Generator().manual_seed(args.seed + 317)
        self.development = self.data["splits"]["train"]
        self.weights, _ = class_balance([(e["senses"], e["applicable"]) for e in self.development])
        self.steps, self.replay, self.cumulative, self.evaluations, self.fitted = 0, [], {}, [], None
        self.pending_baseline = store.active is None
        if not self.pending_baseline:
            state = store.active
            self.adaptive.dynamics.load_state_dict(state["adaptive"])
            self.optimizer.load_state_dict(state["optimizer"])
            self.agent.restore_policy(state["policy"])
            self.training_rng.set_state(state["trainingRng"])
            self.replay, self.steps = state["replay"], state["optimizerSteps"]
            self.cumulative, self.evaluations = state["cumulative"], state["evaluations"]
            if self.agent.executed != state["decisions"]:
                raise ValueError("Bayesian and committed decision counts disagree.")
        if args.stage28:
            head = (VisualCuriosity(visual_state["head"]) if visual_state else
                    VisualCuriosity.initialize(self.base, self.data["splits"]))
            if head.validation_returns is None:
                head.calibrate_returns(self.adaptive, self.data["splits"]["validation"])
            self.agent.visual_curiosity = head
        if args.stage281:
            self.agent.visual_curiosity = (NextView(visual_state["head"]) if visual_state else
                                           NextView.initialize(self.adaptive, self.data["splits"], args.seed))
        if visual_state:
            self.sheet_memory = visual_state["sheet"]
        saved = active.get("stage31")
        if saved and args.stage31 != saved["arm"]:
            raise ValueError("Resume with the original --stage31 arm.")
        if store.recovery_required and not saved:
            latest = json.loads(store.db.execute("SELECT record FROM ledger ORDER BY idx DESC LIMIT 1").fetchone()[0])
            if "stage31" in latest and latest["stage31"]["schema"] != MEMORY_CONFIG["schema"]:
                raise ValueError("Cannot regenerate a legacy Stage 3.1 generation with new scoring.")
            # The fallback parent predates activation, so only the ledger can identify the lost calibration.
            if "stage31" in latest and latest["stage31"].get("calibration") != MEMORY_CONFIG["calibration"]:
                raise ValueError("Cannot regenerate Stage 3.1 with a different calibration. Use the original checkout.")
            if latest.get("stage31", {}).get("arm", args.stage31) != args.stage31:
                raise ValueError("First Stage 3.1 generation lost. Specify its recorded arm for regeneration.")
        self.memory = None
        if args.stage31:
            paper = self.paper.next()
            if not saved and (not mechanical_state or not visual_state or (paper and paper["carry"])):
                raise ValueError("Activate Stage 3.1 on a verified combined fresh-sheet boundary.")
            self.memory = self.agent.autobiography = PersonalPolicy(
                args.stage31, args.seed, inputs["foundation"], store.index, self.agent.executed,
                fingerprint(store.generation(store.index)), saved)
            evidence = autobiography_evidence.load(store.root, saved and saved.get("evidence"))
            self.memory.frames = evidence["frames"]
            self.memory.display = evidence["events"]
            if saved and evidence.get("missing"):
                self.memory.count("evidenceMissing")
        if store.initialized:
            thought_store.activate(store, self.memory, args, inputs["foundation"], self.paper.next(),
                                   self.agent.rng, joint_parent=self.continuation35)
        elif args.stage33:
            raise ValueError("Start Stage 3.3 from a verified Full parent")
        if self.continuation35:
            from .develop35 import Eye
            self.agent.eye35 = Eye(self)
        store.prepare()
        if args.social:
            self.social_samples = {
                reason for _, raw in store.journal(store.lineage["anchor"]["generation"] + 1)
                for reason in json.loads(raw).get("social", {}).get("specimenSelection", ())
                if reason.startswith("socialDetailed:")
            }
            self.agent.social_catalogue = Catalogue(
                store.db, store.lineage["lineageId"], not args.retrieval_off,
                read_lineage=store.lineage["parentId"] if args.observational_probe else None)
        store.recover_captures()
        migrate(store)

    def start_episode(self):
        self.agent.episode_index = self.store.index + 1
        self.episode_cpu_start = process_time()
        if self.agent.visual_curiosity is not None:
            paper = self.paper.next()
            self.agent.sheet_origin = self.sheet_memory if paper and paper["carry"] else None
        self.report("exploring")

    def state(self, index):
        return {"index": index, "decisions": self.agent.executed, "inputs": self.inputs,
                "configuration": self.configuration, "policy": self.agent.policy_state(),
                "adaptive": self.adaptive.dynamics.state_dict(), "optimizer": self.optimizer.state_dict(),
                "trainingRng": self.training_rng.get_state(), "optimizerSteps": self.steps,
                "replay": self.replay, "cumulative": self.cumulative, "evaluations": self.evaluations,
                **({self.visual_key: {"head": self.agent.visual_curiosity.state_dict(), "sheet": self.sheet_memory}}
                   if self.agent.visual_curiosity is not None else {}),
                **({"stage282": {"version": MECHANICS_VERSION, "mechanics": self.mechanics,
                                 "sheet": self.construction_sheet, "gallery": self.construction_gallery,
                                 "galleryAlternates": self.construction_alternates, "totals": self.construction_totals}}
                   if self.mechanics else {}),
                **({"paper": self.committed_paper} if self.committed_paper else {})}

    def evaluation(self, index, decisions):
        if self.args.skip_diagnostics:
            return None
        self.report("diagnostics")
        def guarded_state():
            return {
                "durable": self.state(self.store.index), "foundation": self.base.state_dict(),
                "frozenDynamics": self.frozen.dynamics.state_dict(), "features": self.agent.features.state,
                "local": self.agent.spatial.snapshot() if hasattr(self.agent, "spatial") else None,
                "beliefs": getattr(self.agent, "beliefs", None), "familiarity": getattr(self.agent, "familiarity", None),
                "locations": getattr(self.agent, "locations", None), "contexts": getattr(self.agent, "last_context", None),
            }
        before = snapshot_digest(guarded_state())
        if self.fitted is None:
            self.fitted = train_summary(self.development)
        isolated = deepcopy(self.adaptive).eval().requires_grad_(False)
        reference = deepcopy(self.frozen).eval().requires_grad_(False)
        result = assess(self.store.root / "diagnostics" / f"{index:08}", isolated, reference, self.saved, self,
                        decisions, self.fitted)
        if snapshot_digest(guarded_state()) != before:
            raise RuntimeError("Evaluation changed lifetime state or a random-number stream.")
        return result

    def baseline(self):
        if not self.pending_baseline:
            return
        self.store.check_budget((128 if self.args.skip_diagnostics else 256) * MIB)
        before = perf_counter()
        baseline = self.evaluation(0, 0)
        if baseline is not None:
            self.evaluations.append(baseline)
        self.store.publish(self.state(0), {"type": "baseline", "decisions": 0, "episode": 0,
            "target": self.args.run_target, "diagnostic": baseline, "elapsedSeconds": perf_counter() - before,
            **({"paperDecisions": self.paper.configured} if self.paper.configured != DEFAULT_PAPER_DECISIONS else {})})
        self.pending_baseline = False

    def train(self, replay, index):
        start = perf_counter()
        self.adaptive.train()
        measurements = []
        loaded = {}
        for _ in range(self.args.optimizer_steps):
            self_rows, dev = sample_sources(replay, index, self.args.train_every, self.development, self.training_rng)
            active = []
            for row in self_rows:
                key = row["index"]
                if key not in loaded:
                    self.store.verify_experience(row)
                    record = checkpoint.load(self.store.root / row["directory"] / "cache.pt", EPISODE_KIND)
                    if record["source"] != "selfDirected" or record["index"] != key or record["inputs"] != self.inputs:
                        raise ValueError("Replay cache is incompatible with the current lifetime.")
                    loaded[key] = record["segments"] if record.get("schema") == 2 else [record["episode"]]
                active.extend(loaded[key])
            self.optimizer.zero_grad(set_to_none=True)
            own, own_terms = step_loss(self.adaptive, active, self.saved["variance"], self.weights, self.training_rng)
            historical, dev_terms = step_loss(self.adaptive, dev, self.saved["variance"], self.weights, self.training_rng)
            rho = self.args.self_weight
            loss = rho * own + (1. - rho) * historical
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite continual temporal objective.")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(self.adaptive.dynamics.parameters(), 5., error_if_nonfinite=True)
            self.optimizer.step()
            self.steps += 1
            measurements.append({"step": self.steps, "total": loss.item(), "norm": norm.item(),
                                 "selfLoss": own.item(), "developmentalLoss": historical.item(),
                                 "selfEpisodes": [row["index"] for row in self_rows],
                                 "developmentalEpisodes": [ep["id"] for ep in dev],
                                 "selfTerms": own_terms, "developmentalTerms": dev_terms})
        if not all(torch.isfinite(p).all() for p in self.adaptive.dynamics.parameters()):
            raise FloatingPointError("Nonfinite temporal dynamics after continual update.")
        self.adaptive.eval()
        if self.args.stage28:
            self.agent.visual_curiosity.calibrate_returns(self.adaptive, self.data["splits"]["validation"])
        return {"steps": measurements, "seconds": perf_counter() - start}

    @torch.no_grad()
    def verify_capture(self, directory, index):
        if directory.parent != self.store.root / "_capture":
            raise ValueError("Only the lifetime host's capture directory is eligible for replay.")
        log = read_json(directory / "worldmodel.json")
        info = read_json(directory / "experience-verified.json")
        retina = read_json(directory / "retina.json")
        host = read_json(directory / "episode.json")
        rows = info["transitions"]
        n = len(rows)
        if self.agent.online is None or self.agent.experience != rows or self.agent.initial != info["initial"]:
            raise ValueError("Live tactile history disagrees with the verified host replay.")
        if (host["controller"].get("optics") == "material-edges-v1") != bool(self.visual_key):
            raise ValueError("Retinal replay optics differ from the worker policy.")
        predictor = self.agent.next_view.version if self.agent.next_view is not None else None
        if host["controller"].get("visualPredictor") != predictor:
            raise ValueError("Visual predictor version differs from the worker policy.")
        if (host["controller"].get("mechanics"), host["controller"].get("mechanicsVersion")) != (
                self.mechanics, MECHANICS_VERSION if self.mechanics else None):
            raise ValueError("Paper mechanics differ from the worker policy.")
        if (host["controller"]["lifetimeEpisode"] != index - 1
                or host["controller"]["lifetimeStart"] != self.agent.start_count
                or host["controller"]["appearanceSeed"] != retina["seed"]
                or log["motorReplay"] != "verified" or log["final"]["executed"] != self.agent.executed
                or self.agent.executed - self.agent.start_count != sum(source != "human" for source in self.agent.sources)):
            raise ValueError("The replay counters, host identity or retinal schedule disagree.")
        completed = [row for row in log["decisions"] if row.get("complete")]
        if self.memory and [r.get("stage31") for r in completed if r.get("source")!="human"] != self.agent.personal_logs:
            raise ValueError("Personal proposal attribution differs from live choices.")
        if self.memory and self.memory.thought:
            self.memory.observer.verify([r for r in completed if r.get("source") != "human"])
        attributed = ["human" if row.get("source") == "human" else (
            "autonomous-retrieved" if row.get("socialRetrieval", {}).get("exclusiveSelection") else "autonomous-native")
            for row in completed]
        if (attributed != self.agent.sources or any(
                (row.get("source") == "human") != (decision.get("source") == "human")
                for row, decision in zip(log["decisions"], host["decisions"], strict=True))):
            raise ValueError("Canonical host and live worker disagree about action source.")
        raw = (directory / "retina.bin").read_bytes()
        identity = sha256(raw).hexdigest()
        if (retina["camera"] != CAMERA or retina["recordBytes"] != RECORD.itemsize or retina["count"] != n + 1
                or len(raw) != (n + 1) * RECORD.itemsize or retina["sha256"] != identity or self.agent.retinal.hexdigest() != identity):
            raise ValueError("Live retinal history disagrees with independent replay.")
        pixels = np.frombuffer(raw, dtype=RECORD)
        validate(pixels)
        frames = tensors(pixels)
        scenes, transforms = info["scenes"], info["transforms"]
        if [scene is not None for scene in scenes] != frames.available.tolist() or len(transforms) != n:
            raise ValueError("Host evaluator metadata has misaligned decision boundaries.")
        public = {"initial": info["initial"], "transitions": rows}
        data = replay_cache(self.base, f"self-{index:08}", public, frames, scenes, transforms,
                            continued=bool(host.get("material", {}).get("origin")), origin=self.agent.sheet_origin) if n else None
        if data is not None:
            verify_online(self.agent, data)
        return host, log, raw, retina, public, data

    def archive(self, index, raw, retinal, public, data, log, segments=None):
        prefix = f"experiences/{index:08}"
        directory = self.store.root / prefix
        directory.mkdir()
        records = log["decisions"][:len(public["transitions"])]
        if segments is None:
            choices = [{key: row[key] for key in ("decision", "selectedAction", "selectedScore", "selectionMechanism",
                                                  "randomExploration", "selectedCandidate")} for row in records]
            targets = {"episode": {key: data[key] for key in LEARN_FIELDS}}
        else:
            choices = [{key: row[key] for key in ("decision", "selectedAction", "selectedScore", "selectionMechanism",
                                                  "randomExploration", "selectedCandidate") if key in row}
                       for row in records]
            targets = {"schema": 2, "segments": [{key: part[key] for key in LEARN_FIELDS} for part in segments]}
        for choice, row in zip(choices, records, strict=True):
            for key in ("stage28", "stage281", "visualPredictor", "nextViewForecast", "curiosityTerms"):
                if key in row:
                    choice[key] = row[key]
        freeze_record(directory / "experience.json.gz", json_bytes({**public, "episode": index,
            "lifetimeStart": self.agent.start_count, "retina": retinal, "choices": choices,
            "prequential": self.agent.prequential_trace, **({"sources": self.agent.sources} if segments is not None else {})}))
        freeze_record(directory / "retina.bin.gz", raw)
        save_checkpoint(directory / "cache.pt", {"kind": EPISODE_KIND, "version": 1, "source": "selfDirected",
                        "index": index, "inputs": self.inputs, **targets})
        sync_directory(directory)
        sync_directory(directory.parent)
        entry = {"index": index, "count": len(data["actions"]) if segments is None else sum(len(part["actions"]) for part in segments),
                 "directory": prefix,
                 "fingerprints": {file.name: fingerprint(file) for file in sorted(directory.iterdir())}}
        self.store.verify_experience(entry)
        return entry

    def retain_trace(self, source, index, archive):
        link = f"traces/{index:08}"
        directory = self.store.root / link
        directory.mkdir()
        for name in ("episode.json", "worldmodel.json", "experiment.json", "retina.json"):
            freeze_record(directory / (name + ".gz"), (source / name).read_bytes())
        if archive is not None:
            for name in ("experience.json.gz", "retina.bin.gz"):
                shutil.copyfile(self.store.root / archive["directory"] / name, directory / name)
                sync_file(directory / name)
        else:
            freeze_record(directory / "retina.bin.gz", (source / "retina.bin").read_bytes())
        checkpoint.save({"kind": "clydie-wm-paired-prequential", "version": 1, "predictions": self.agent.sealed},
                        directory / "predictions.pt")
        sync_file(directory / "predictions.pt")
        temporal_file(directory / "adaptive-before.pt", self.saved, self.adaptive)
        sync_directory(directory)
        sync_directory(directory.parent)
        return link

    def social_evidence(self, directory, nonce, host, log, encounters):
        relative = f"social-evidence/{nonce}"
        target = self.store.root / relative
        target.mkdir(parents=True)
        for name in ("episode.json", "retina.json", "experience-verified.json"):
            freeze_record(target / (name + ".gz"), (directory / name).read_bytes())
        retrieval = []
        for row in log["decisions"]:
            for offer in row.get("socialRetrieval", {}).get("offers", ()):
                if offer["selected"]:
                    retrieval.append({"decision": row["decision"], "indexVersion": INDEX["version"], **offer})
        freeze_record(target / "sources.json.gz", json_bytes({
            "version": 2, "sources": self.agent.sources, "prequential": self.agent.prequential_trace,
            "autonomousRanges": list(autonomous_ranges(self.agent.sources)), "selectedOffers": retrieval,
        }))
        sync_directory(target)
        sync_directory(target.parent)
        return {"version": 2, "directory": relative, "encounterCount": len(encounters),
                "materialSha256": {name: sha256(json_bytes(host["experiment"][name])).hexdigest()
                                   for name in ("initial", "final")},
                "sha256": {file.name: fingerprint(file) for file in sorted(target.iterdir())}}

    def commit(self, directory):
        started = perf_counter()
        capture_cpu_end = process_time()
        index = self.store.index + 1
        self.report("verifying")
        host, log, raw, retinal, public, data = self.verify_capture(directory, index)
        rows = public["transitions"]
        n = self.agent.executed - self.agent.start_count
        sources = self.agent.sources
        mixed = "human" in sources or any(row.get("source") == "human" for row in log["decisions"])
        if mixed and not n:
            raise RuntimeError("A human-only capture cannot advance the lifetime. Its interaction evidence remains in the journal.")
        self.committed_paper, paper_record = self.paper.verify(directory, host, self.agent.start_count, self.agent.executed)
        available = data["available"].tolist() if data is not None else []
        transforms = data["transform"].tolist() if data is not None else []
        construction = read_json(directory / "construction.json") if self.mechanics else None
        accepted_by_source = (material_transformations(sources, rows, construction["rows"])
                              if construction is not None else None)
        own = [source != "human" for source in sources]
        episode_counts = (summary_metrics(self.agent.errors, rows, data["scene"], transforms, available,
                                          own if mixed else None) if n else {})
        segments = autonomous_segments(data, sources, data) if mixed and n else None
        social = None
        if self.args.social:
            import re
            marker = log.get("social", {})
            nonce = marker.get("episodeNonce")
            if not isinstance(nonce, str) or not re.fullmatch(r"[a-f0-9-]{36}", nonce):
                raise ValueError("Social captures require a unique host episode ID.")
            lineage = self.store.lineage["lineageId"]
            if mixed:
                checked_human_evidence(self.store.db, lineage, nonce, index, log["decisions"])
            social = {"schema": 2, "episodeNonce": nonce, "lineage": lineage, "index": INDEX,
                      **observations(sources, rows, transforms, log["decisions"], marker.get("gestures", 0),
                                     accepted_by_source=accepted_by_source),
                      "catalogueReloadMilliseconds": self.agent.social_catalogue.reload_ms,
                      "encounters": marker.get("encounters", []),
                      "physicalExecuted": sum(decision["motorCount"] > 0 for decision in host["decisions"])}
            social["prospectiveBySource"] = {source: summary_metrics(
                self.agent.errors, rows, data["scene"], transforms, available, [s == source for s in sources])
                for source in sorted(set(sources))}
            social["autonomousSegments"] = [len(part["actions"]) for part in segments] if segments else ([n] if n else [])
            if mixed:
                social["evidence"] = self.social_evidence(directory, nonce, host, log, social["encounters"])
        due = [m for m in self.args.milestones if self.agent.start_count < m <= self.agent.executed]
        reasons = selection(index, self.agent.start_count, self.agent.executed, due)
        if self.args.social and not mixed and n == self.args.episode_decisions and self.agent.start_count % 10_000 == 0:
            reasons.append(f"socialHumanFree:{self.agent.start_count}")
        if social:
            reasons.extend(detailed_selection(self.store.lineage["anchor"]["decisions"], self.agent.start_count,
                                             sources, transforms, social["retrieval"], self.social_samples))
            if not mixed and social["retrieval"]["queriesWithOffers"]:
                sample = retrieval_specimen(self.store.lineage["anchor"]["decisions"], self.agent.start_count, self.agent.executed)
                if sample:
                    reasons.append(sample)
            social["specimenSelection"] = reasons
        retained = index == 1 or index % self.args.trace_every == 0 or bool(due) or host["ending"] not in (
            "decision-limit", "motor-limit") or not n
        entry = self.archive(index, raw, retinal, public, data, log, segments) if n else None
        trace = self.retain_trace(directory, index, entry) if retained or reasons else None
        specimen = preserve(self.store, index, reasons, trace, entry)
        if trace and not retained:
            shutil.rmtree(self.store.root / trace)
            trace = None
        retrospective = None
        if due and not self.args.skip_diagnostics:
            with torch.no_grad():
                if self.fitted is None:
                    self.fitted = train_summary(self.development)
                retrospective = {name: horizon_report(model, self.development, segments or [data], fitted=self.fitted)["horizons"]
                                 for name, model in zip(("adaptive", "frozen"), self.agent.temporal_models, strict=True)}
                retrospective["checkpointBeforeEpisode"] = fingerprint(self.store.generation(index - 1))
                retrospective["conditioning"] = "recorded actions, no intervening outcomes"
        replay = retained_episodes([*self.replay, entry] if entry else self.replay, self.args.replay_decisions)
        training = None
        if index % self.args.train_every == 0:
            if any(row["index"] > index - self.args.train_every for row in replay):
                self.report("training")
                training = self.train(replay, index)
        diagnostic = self.evaluation(index, self.agent.executed) if due else None
        if diagnostic is not None:
            diagnostic["milestones"] = due
            self.evaluations.append(diagnostic)
        self.cumulative = merge_metrics(deepcopy(self.cumulative), episode_counts)
        self.replay = replay
        own_logs = [row for row in log["decisions"] if row.get("source") != "human"] if mixed else log["decisions"]
        motor = ({} if mixed else {k: host["worldmodelBehavior"][k] for k in MOTOR_OBSERVATIONS})
        contact_categories = (autonomous_contact_categories(rows, sources) if mixed else
                              host["worldmodelBehavior"]["contactCategories"])
        if accepted_by_source is None and mixed:
            accepted_by_source = social["acceptedTransformations"]
        if accepted_by_source is not None:
            accepted_transformations = Counter()
            for source, outcomes in accepted_by_source.items():
                if source != "human":
                    accepted_transformations.update(outcomes)
        else:
            accepted_transformations = host["worldmodelBehavior"]["acceptedMaterialTransformations"]
        behavior_view = behavior(rows, log["decisions"], sources if mixed else None,
                                 public["initial"] if mixed or host.get("material") else None)
        record = {"type": "episode", "episode": index, "decisions": self.agent.executed, "completed": n,
                  "ending": host["ending"], "partialDecisions": len(own_logs) - n,
                  "motorCommands": len(host["trajectory"]["entries"]), "retinalScheduleSeed": retinal["seed"],
                  "motorSha256": sha256(json_bytes([r["action"] for r in rows])).hexdigest(),
                  "tactileSha256": sha256(json_bytes(rows)).hexdigest(), "retinalSha256": retinal["sha256"],
                  "forecastSha256": self.agent.forecast_digest.hexdigest(), "experience": entry,
                  "prospective": episode_counts, "training": training, "retrospective": retrospective,
                  "trainingSkipped": ("no completed episodes in this interval"
                                      if index % self.args.train_every == 0 and training is None else None),
                  "diagnostic": diagnostic, "behavior": {**behavior_view,
                      "contactCategories": contact_categories, "acceptedMaterialTransformations": accepted_transformations},
                  "observational": {"selectedGainHistogram": selected_gain_histogram(
                                        [row for row in own_logs if row.get("complete")] if mixed else own_logs[:n]),
                                    **({"motor": motor} if not mixed else {})},
                  "captureSeconds": host["elapsedMs"] / 1000, "verificationTrainingSeconds": perf_counter() - started,
                  "trace": trace, "specimen": specimen, **({"social": social} if social else {}),
                  **({"paper": paper_record} if paper_record else {})}
        if not mixed:
            self.store.check_budget(8 * MIB)
        complete_boundary = all(row.get("complete") for row in log["decisions"])
        if self.args.stage28:
            self.sheet_memory = self.agent.sheet_memory() if self.committed_paper and complete_boundary else None
            samples = [row["stage28"] for row in own_logs if "stage28" in row]
            seen = [r["visualSurprise"] for r in samples if r["visualSurprise"] is not None]
            return_errors = [r["peakRawVisualReturnError"] for r in samples if r["peakRawVisualReturnError"] is not None]
            record["stage28"] = {"visualObservations": self.agent.visual_curiosity.posterior.count,
                                 "visibleOutcomes": sum(r["visualForecastSource"] is not None for r in samples),
                                 "continuedMemory": self.agent.sheet_origin is not None,
                                 "validationReturns": self.agent.visual_curiosity.validation_returns,
                                 "meanPeakVisualSurprise": sum(seen)/len(seen) if seen else None,
                                 "meanPeakRawVisualReturnError": sum(return_errors)/len(return_errors)
                                 if return_errors else None,
                                 "meanTactileSurprise": sum(r["tactileSurprise"] for r in samples)/len(samples)
                                 if samples else None}
        if self.agent.next_view is not None:
            paper = self.paper.next()
            continuing = self.committed_paper is not None and n < paper["remaining"]
            if self.continuation35:
                continuing = bool(self.agent.eye35.B % self.paper.configured)
            if not (continuing and complete_boundary):
                self.agent.next_view.censor()
            self.sheet_memory = self.agent.sheet_memory(complete=complete_boundary) if continuing else None
            samples = [row["stage281"] for row in log["decisions"] if "stage281" in row]
            record["stage281"] = self.agent.next_view.episode_metrics(samples)
            capture_cpu = capture_cpu_end - self.episode_cpu_start
            record["stage281"]["workerCpuMsPerDecision"] = 1000 * capture_cpu / len(rows) if rows else None
        if construction is not None:
            sheet_start = self.committed_paper["start"] if self.committed_paper else self.agent.start_count
            self.construction_sheet, measures = observe_episode(
                self.construction_sheet, construction, [row for row in log["decisions"] if row.get("complete")],
                rows, sources, initial_mode=public["initial"]["handMode"],
                start=sheet_start, start_count=self.agent.start_count, index=index, continuing=continuing)
            self.construction_gallery, self.construction_alternates, gallery = update_gallery(
                self.store, self.construction_gallery + self.construction_alternates, construction["specimens"], directory,
                sheet_start, index, self.agent.start_count, sources)
            self.construction_totals = accumulate_sheets(self.construction_totals, measures["finishedSheets"])
            record["stage282"] = {"version": MECHANICS_VERSION, "mechanics": self.mechanics,
                                  **measures, "gallery": gallery}
        state = self.state(index)
        if self.memory:
            memory = self.memory
            if memory.s["now"] != self.agent.executed:
                raise ValueError("Autobiography decision clock disagrees with capture.")
            sheet = memory.s["sheet"]
            if not continuing:
                memory.boundary("sheet")
            ref = autobiography_evidence.publish(self.store, memory, index, raw, public, construction)
            scientific = memory.ledger.close_episode()
            state["stage31"] = dict(**memory.state(), evidence=ref)
            record["stage31"] = dict(schema=memory.binding["config"]["schema"], arm=memory.arm, sheet=sheet,
                                     calibration=memory.binding["config"]["calibration"],
                                     scientific=scientific, counts=dict(memory.stats),
                                     activeTrigger=memory.s["active"] and memory.s["active"]["kind"],
                                     retained=len(memory.s["pool"]), evidence=ref)
            memory.stats.clear()
            if memory.thought:
                thought_store.publish(self.store, memory, state, record, raw, public, self.args.thought_archive_mib)
        if self.continuation35:
            self.agent.eye35.publish(self.agent, state, record, continuing)
        self.store.publish(state, record)
        if social:
            self.social_samples.update(reason for reason in reasons if reason.startswith("socialDetailed:"))

        self.agent.online = None
        shutil.rmtree(directory)
        self.store.usage()
        return self.report("ready")

    def report(self, phase):
        from .lifetime_report import publish
        return publish(self, phase)

    def extend(self, kind, request):
        common = ("version", "id", "kind")
        if kind == "status":
            fields(request, common)
            self.baseline()
            imminent = any(self.agent.executed < m <= self.agent.executed + self.args.episode_decisions
                           for m in self.args.milestones)
            self.store.check_budget((256 if imminent and not self.args.skip_diagnostics else 128) * MIB)
            return {"status": self.report("ready"), "paper": self.paper.next()}
        fields(request, (*common, "directory"))
        status = self.commit(Path(request["directory"]).resolve())
        return {"status": status, "paper": self.paper.next()}


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "foundation", "bayes", "temporal", "cache", "stage15-cases"):
        parser.add_argument("--" + name, type=lambda x: Path(x).resolve(), required=name != "stage15-cases")
    for name, fallback in (("threads", 2), ("seed", 17), ("episode-decisions", 250), ("max-commands", 32768),
                           ("train-every", 4), ("optimizer-steps", 8), ("replay-decisions", 50_000),
                           ("trace-every", 40), ("retain-traces", 20), ("retain-diagnostics", 10),
                           ("storage-mib", 4096), ("min-free-mib", 1024), ("social-storage-mib", POLICY["defaultSocialMiB"])):
        parser.add_argument("--" + name, type=int, default=fallback)
    parser.add_argument("--paper-decisions", type=int, default=DEFAULT_PAPER_DECISIONS)
    parser.add_argument("--learning-rate", type=float, default=.0001)
    parser.add_argument("--self-weight", type=float, default=.5)
    parser.add_argument("--milestones", default="10000,50000,100000")
    parser.add_argument("--skip-diagnostics", action="store_true")
    visual = parser.add_mutually_exclusive_group()
    visual.add_argument("--stage28", action="store_true")
    visual.add_argument("--stage281", action="store_true")
    parser.add_argument("--continuation35", action="store_true")
    parser.add_argument("--stage34", choices=PURSUIT_MODES)
    parser.add_argument("--pursuit-calibration", type=Path)
    parser.add_argument("--pursuit-sheet", type=int)
    parser.add_argument("--stage33", choices=MODES)
    parser.add_argument("--invitations-disabled", action="store_true")
    parser.add_argument("--thought-33b-experiment")
    parser.add_argument("--thought-exclusions", type=Path)
    parser.add_argument("--thought-cutoffs")
    parser.add_argument("--thought-archive-mib", type=int)
    parser.add_argument("--stage31", choices=["control", "motor", "full"])
    visual.add_argument("--stage282", action="store_true")
    parser.add_argument("--mechanics", choices=("baseline", "resistance", "crease", "both"))
    parser.add_argument("--no-construction-gallery", action="store_true")
    parser.add_argument("--social", action="store_true")
    parser.add_argument("--retrieval-off", action="store_true")
    parser.add_argument("--observational-probe", action="store_true")
    parser.add_argument("--node", default="node")
    parser.add_argument("--run-target", type=lambda value: value if value == "indefinite" else int(value), required=True)
    administrative = parser.add_mutually_exclusive_group()
    administrative.add_argument("--authorize-extension", action="store_true")
    administrative.add_argument("--check-extension", action="store_true")
    administrative.add_argument("--validate-plan", action="store_true")
    administrative.add_argument("--authorize-social-storage", action="store_true")
    administrative.add_argument("--authorize-paper-lifetime", action="store_true")
    parser.add_argument("--from-decisions", type=int)
    args = parser.parse_args()
    if not args.stage282 and (args.mechanics or args.no_construction_gallery):
        parser.error("Paper mechanics and construction gallery options require --stage282.")
    if args.stage282:
        args.mechanics = args.mechanics or "both"
        args.stage281 = True
    if args.stage31 and (not args.stage282 or args.mechanics != "both" or args.retrieval_off):
        parser.error("Stage 3.1 requires combined mechanics and normal retrieval.")
    if args.thought_33b_experiment is not None and (
        args.stage33 != "full" or not args.thought_33b_experiment.strip() or not args.thought_exclusions
    ):
        parser.error("The 3.3b profile requires a named experiment, Stage 3.3 Full and explicit exclusions")
    if args.stage34:
        if args.stage33 != "full" or not args.thought_archive_mib:
            parser.error("Stage 3.4 requires Stage 3.3 Full with a positive archive budget")
    elif args.pursuit_calibration is not None or args.pursuit_sheet is not None:
        parser.error("Pursuit options require --stage34")
    if args.stage33:
        if (args.stage31 != "full" or not args.social or not args.invitations_disabled or args.observational_probe
                or args.run_target == "indefinite" or (args.thought_archive_mib or 0) < 0):
            parser.error("Stage 3.3 requires finite Stage 3.1 Full social retrieval with invitations disabled.")
    elif any(x is not None for x in (args.thought_exclusions, args.thought_cutoffs, args.thought_archive_mib)):
        parser.error("Thought options require --stage33")
    schedule = [int(value) for value in args.milestones.split(",")]
    args.milestones = sorted(set(schedule))
    extension = args.authorize_extension or args.check_extension
    if (extension or args.authorize_paper_lifetime) != (args.from_decisions is not None):
        parser.error("Extension and paper authorization commands require --from-decisions.")
    if extension and args.milestones != schedule:
        parser.error("Supply extension milestones in strictly increasing order.")
    if (args.paper_decisions < DEFAULT_PAPER_DECISIONS or args.paper_decisions % DEFAULT_PAPER_DECISIONS
            or (args.paper_decisions != DEFAULT_PAPER_DECISIONS and args.episode_decisions != DEFAULT_PAPER_DECISIONS)
            or args.paper_decisions > 2 ** 53 - 1):
        parser.error("Paper lifetime must be a positive multiple of 250 decisions with 250-decision episodes.")
    if isinstance(args.run_target, int) and args.run_target < 1:
        parser.error("Provide a positive lifetime decision total.")
    if (min(args.threads, args.episode_decisions, args.max_commands, args.train_every, args.optimizer_steps,
            args.trace_every, args.retain_traces, args.retain_diagnostics, args.storage_mib, args.social_storage_mib, *args.milestones) < 1
            or not 0 <= args.seed <= 0x7fffffff or not 0 <= args.self_weight <= 1 or not 0 < args.learning_rate < 1
            or args.min_free_mib < 0 or args.replay_decisions < args.episode_decisions
            or args.episode_decisions > 2048 or args.max_commands > 32768
            or (not args.skip_diagnostics and args.stage15_cases is None)):
        parser.error("Invalid lifetime schedule, replay capacity, inputs, or storage configuration.")
    config = {name: getattr(args, name) for name in ("threads", "seed", "episode_decisions", "max_commands",
        "train_every", "optimizer_steps", "replay_decisions", "trace_every", "learning_rate", "self_weight",
        "milestones", "skip_diagnostics")}
    config.update(retainTraces=args.retain_traces, retainDiagnostics=args.retain_diagnostics,
                  storageBytes=args.storage_mib * MIB, minFreeBytes=args.min_free_mib * MIB)
    return args, config


def main():
    args, config = options()
    torch.set_num_threads(args.threads)
    admin = (args.authorize_extension or args.validate_plan or args.check_extension
             or args.authorize_social_storage or args.authorize_paper_lifetime)
    if admin and not (args.output / "lifetime.sqlite3").is_file():
        raise ValueError("An administrative operation requires an existing lifetime ledger.")
    args.output.mkdir(parents=True, exist_ok=True)
    with writer_lock(args.output / ".writer.lock"):
        store = Store(args.output, config, existing=admin, social_limit=args.social_storage_mib * MIB)
        try:
            inputs = input_identities(args)
            if store.active is not None and any(
                    state["inputs"] != inputs for state in (store.active, store.previous) if state is not None):
                raise ValueError("Lifetime input fingerprints differ. Use the original artifacts.")
            records, proposal = check_plan(store, args.run_target, None if args.authorize_paper_lifetime else args.from_decisions)
            store.paper_policy = PaperLifetime(store, args.paper_decisions,
                                               args.from_decisions if args.authorize_paper_lifetime else None)
            if admin:
                if store.active is None:
                    raise ValueError("An administrative operation requires a committed lifetime.")
                if args.authorize_extension:
                    authorize(store, proposal)
                storage_policy = None
                if args.authorize_social_storage:
                    if not store.lineage or not records:
                        raise ValueError("A social storage policy requires an authorized social lineage.")
                    storage_policy = deployment(store, store.social_limit, authorize=True)
                replay = store.active["replay"]
                print(json_bytes({"generation": store.index, "decisions": store.active["decisions"],
                                  "verifiedCheckpointGenerations": [s["index"] for s in (store.active, store.previous)
                                                                    if s is not None],
                                  "replay": {"episodes": len(replay), "decisions": sum(row["count"] for row in replay),
                                             "capacity": args.replay_decisions},
                                  "recoveryRequired": store.recovery_required, "inputs": inputs,
                                  "configuration": config, "target": args.run_target,
                                  "extensions": records, "anchorRecovery": recovery_history(store.db), "proposal": proposal,
                                  **({"socialStoragePolicy": storage_policy} if storage_policy else {}),
                                  **({"paperPolicies": store.paper_policy.records,
                                      "paperDecisions": args.paper_decisions} if store.paper_policy.records
                                     or args.paper_decisions != DEFAULT_PAPER_DECISIONS else {}),
                                  "authorizationWritten": args.authorize_extension and proposal is not None}).decode(), end="")
                return
            if args.social != (store.lineage is not None) or (args.retrieval_off and not args.social):
                raise ValueError("Social play requires an independent fork and an explicit social worker.")
            if args.social and args.observational_probe != store.lineage.get("diagnosticCopy", False):
                raise ValueError("Observation probes require a fork marked as a diagnostic copy.")
            if args.social and (not records or args.run_target <= store.lineage["anchor"]["decisions"]):
                raise ValueError("Authorize the fork's finite experimental plan before starting its worker.")
            store.social_deployment = deployment(store, store.social_limit) if args.social else None
            runner = Lifetime(args, store, config, inputs)
            try:
                serve(runner.agent, runner.extend)
                runner.report("stopped")
            except (OSError, RuntimeError, ValueError, FloatingPointError) as error:
                atomic_bytes(args.output / "failure.json", json_bytes(
                    {"error": str(error), "lastCompleteGeneration": store.index}))
                raise
        finally:
            store.db.close()


if __name__ == "__main__":
    main()
