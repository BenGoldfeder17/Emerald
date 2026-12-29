"""Several models behind one server: what the start checks of each entry, and the names two entries may share."""
from __future__ import annotations

import json
import os
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.service import Service
from serve.util.text import ByteTokenizer

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"


class Startup(unittest.TestCase):
    """main() over a config of two models: what each entry's checks do, with no engine and no weights."""

    def run_main(self, cfg, plan=None, refused=None, argv=(), listen=None, lazy=True, arch=None):
        """main() to the end of the registration: (exit code, stderr, the plan calls, the registry). The server's own
        HTTP listener is a stand-in; the loop ends once every model has been checked."""
        import io
        import sys
        import tempfile
        from serve import server
        err, made = io.StringIO(), []

        class Spy(server.Registry):
            def __init__(self, *a):
                super().__init__(*a)
                made.append(self)
        real_sleep = time.sleep
        real_thread = threading.Thread
        checks = []                                     # the thread that runs the start's model checks

        def thread(*a, **k):
            t = real_thread(*a, **k)
            if k.get("name") == "register":
                checks.append(t)
            return t

        def sleep(seconds):
            if threading.current_thread() is not threading.main_thread():
                return real_sleep(seconds)               # the helper threads' own waits
            if made[0].done:
                # the checks are over: join the thread that ran them, so nothing it records is still in flight.  A start
                # that failed (`fatal`) is then left to main()'s own loop, which returns 2 for it - interrupting here
                # would race it and hand back 0 (issue #1252).
                if checks:
                    checks[0].join(30)
                    if made[0].fatal is not None:
                        return
                raise KeyboardInterrupt
            real_sleep(0.01)
        with tempfile.TemporaryDirectory() as d:
            eng = Path(d) / "eng"
            eng.write_bytes(b"")
            conf = Path(d) / "c.json"
            conf.write_text(json.dumps(cfg))
            for entry in cfg.get("models", []):                  # the launch check wants every model file to exist
                (Path(d) / entry["model"]).write_bytes(b"")
            # port 0: the start's port probe never meets a server already running on the box
            args = ["server", "--config", str(conf), "--engine-bin", str(eng), "--port", "0", *argv]
            if lazy:
                args.append("--lazy")
            tok = {"vocab.json": b"{}", "merges.txt": b"", "token_type.json": b"[]"}
            # Later converter tests fork pool workers that must not inherit the server's SIGTERM handler.
            with mock.patch.object(sys, "argv", args), mock.patch.object(sys, "stderr", err), mock.patch.object(sys, "stdout", sys.stdout), \
                    mock.patch.object(server, "signal"), \
                    mock.patch("serve.engine.modelfile.model_config", side_effect=lambda spec, binary: {
                        "args": [], "engine_bin": str(eng), "log": None, "tokenizer": tok, "model_name": spec.alias or Path(spec.path).name,
                        **({"arch": arch} if arch else {})}), \
                    mock.patch.object(server, "model_plan", side_effect=plan or (lambda *a: {"devices": "0", "cards": [{"smi": 0}]})) as p, \
                    mock.patch.object(server, "flag_refused", side_effect=refused or (lambda *a: False)), \
                    mock.patch.object(server, "engine_flags_of", return_value={"--kv", "--max-context", "--spec", "--pool-workers", "--adapter"}), \
                    mock.patch.object(server, "Registry", Spy), mock.patch.object(server.threading, "Thread", thread), \
                    mock.patch.object(server.time, "sleep", sleep), \
                    mock.patch.object(server, "serve", side_effect=listen or (lambda *a, **k: mock.MagicMock())):
                try:
                    code = server.main()
                except SystemExit as e:
                    code = e.code
        return code, err.getvalue(), p.call_args_list, made[0] if made else None

    def test_open_is_armed_even_if_the_engine_finishes_before_start_load_returns(self):
        events = []

        def fast_load(svc):
            events.append("load")
            svc.on_loaded()
            events.append("return")

        with mock.patch.object(Service, "start_load", fast_load), \
                mock.patch("webbrowser.open", side_effect=lambda url: events.append("open")):
            code, err, _, _ = self.run_main({"models": [{"model": "a.basalt"}]}, argv=("--open",), lazy=False)
        self.assertEqual(code, 0, err)
        self.assertEqual(events, ["load", "open", "return"])

    def test_a_start_removes_the_pictures_of_servers_ended_by_force(self):
        with mock.patch("serve.engine.workdir.sweep_later") as sweep:
            code, err, _, _ = self.run_main({"models": [{"model": "a.basalt"}]})
        self.assertEqual(code, 0, err)
        sweep.assert_called_once_with()

    def test_a_failed_start_tells_no_folder_of_the_configuration(self):
        import tempfile
        from serve.util.short_paths import short

        def plan(engine_bin, path, gpu, words, mode=None, share=None):
            if path.endswith("m.basalt"):
                raise ValueError(f"cannot open {Path(path).as_posix()}")
            return {"devices": "0", "cards": []}
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "Ann Lee" / "My Models"          # a space and slashes: known only when main() names it
            folder.mkdir(parents=True)
            code, err, _, reg = self.run_main({"models": [{"model": (folder / "m.basalt").as_posix()}, {"model": "a.basalt"}]}, plan)
        self.assertEqual(code, 0, err)
        self.assertIn("My Models", err.replace("\\", "/"))   # the start's own window has the whole path
        self.assertEqual(short(reg.slots[0].error), "m.basalt: cannot open m.basalt")

    def test_the_engine_is_told_its_models_architecture(self):
        from serve.engine.read_book import ReadBook
        code, err, _, reg = self.run_main({"models": [{"model": "a.basalt"}]}, arch="museglimmer")
        self.assertEqual(code, 0, err)
        engine = reg.slots[0].svc.engine
        self.assertEqual(engine.arch, "museglimmer")
        args = ["--kv", "int8"]                                 # what it is for: the size of a chat in the cache
        self.assertLess(ReadBook(args, engine.arch).size(300000), ReadBook(args, None).size(300000))

    def test_every_entry_is_checked_with_its_own_words(self):
        code, _, calls, _ = self.run_main({"engine": {"pool-workers": 8},
                                        "models": [{"model": "a.basalt", "gpu": "all", "gpu-mode": "peer", "kv": "int8", "max-context": 262144},
                                                   {"model": "b.basalt", "gpu": "0,1", "gpu-mode": "split", "gpu-share": "3,1", "max-context": 1048576}]})
        self.assertEqual(code, 0)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].args[2], "all")
        self.assertEqual(calls[0].args[4:], ("peer", None))                      # the mode and the shares go with the cards
        self.assertEqual((calls[1].args[2], calls[1].args[4:]), ("0,1", ("split", "3,1")))
        self.assertEqual(calls[0].args[3], ["--serve", "--pool-workers", "8", "--kv", "int8", "--max-context", "262144"])
        self.assertEqual(calls[1].args[3], ["--serve", "--pool-workers", "8", "--max-context", "1048576"])

    def test_a_flag_an_entry_refuses_leaves_that_model_out_and_the_others_serve(self):
        def plan(engine_bin, path, gpu, words, mode=None, share=None):
            if path.endswith("b.basalt"):
                raise ValueError("unknown argument: --spec")
            return {"devices": "0", "cards": []}
        code, err, _, reg = self.run_main({"models": [{"model": "a.basalt", "spec": 7}, {"model": "b.basalt", "spec": 7}]}, plan)
        self.assertEqual(code, 0)
        self.assertIn("b.basalt: unknown argument: --spec", err)
        self.assertEqual([s.state for s in reg.slots], ["ready", "failed"])
        self.assertIn("unknown argument: --spec", reg.slots[1].error)

    def test_a_name_that_cannot_name_a_totals_file_leaves_only_that_model_out(self):
        names = ["Qwen4", "千问", "智谱", "\U0001f642", "千 问"]
        code, err, _, reg = self.run_main({"models": [{"model": f"{i}.basalt", "alias": n} for i, n in enumerate(names)]})
        self.assertEqual(code, 0, err)
        self.assertEqual([s.state for s in reg.slots], ["ready", "ready", "ready", "failed", "failed"])
        self.assertEqual([Path(s.svc.totals_path).name for s in reg.slots[:3]],
                         ["c.totals.qwen4.json", "c.totals.千问.json", "c.totals.智谱.json"])
        self.assertIn("no letters or digits", reg.slots[3].error)
        self.assertIn("would share the totals file", reg.slots[4].error)

    def test_the_counts_of_the_one_model_go_along_when_a_second_is_added_and_back(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            one = Path(d) / "c.totals.json"
            one.write_text(json.dumps({"since": 5, "requests": 12, "model": "Qwen4", "cost_input_per_million": 2.5}))
            two = {"models": [{"model": "a.basalt", "alias": "Muse"}, {"model": "b.basalt", "alias": "Qwen4"}],
                   "server": {"totals-file": str(one)}}
            for models in (two["models"], two["models"][1:], two["models"]):
                code, err, _, reg = self.run_main({**two, "models": models})
                self.assertEqual(code, 0, err)
                self.assertEqual([(s.svc.requests_done, s.svc.cost_input_per_million) for s in reg.slots],
                                 [(0, 0.0), (12, 2.5)][-len(models):])
                self.assertEqual([p.name for p in Path(d).iterdir()], ["c.totals.qwen4.json" if len(models) > 1 else one.name])

    def test_the_kv_formats_in_the_engines_plan_reach_the_models_row(self):
        kv = {"supported": ["fp16", "int8", "k8v5"], "default": "fp16", "experimental": ["k8v5"]}

        def plan(engine_bin, path, gpu, words, mode=None, share=None):
            return {"devices": "0", "cards": [], **({"kv": kv} if path.endswith("a.basalt") else {})}
        code, _, _, reg = self.run_main({"models": [{"model": "a.basalt"}, {"model": "b.basalt"}]}, plan)
        self.assertEqual(code, 0)
        self.assertEqual(reg.slots[0].svc.model_entry()["kv"], kv)
        self.assertNotIn("kv", reg.slots[1].svc.model_entry())      # a model that takes no --kv: the plan names none

    def test_every_model_failing_stops_the_start(self):
        def plan(engine_bin, path, gpu, words, mode=None, share=None):
            raise ValueError("unknown argument: --spec")
        code, err, _, reg = self.run_main({"models": [{"model": "a.basalt", "spec": 7}, {"model": "b.basalt", "spec": 7}]}, plan)
        self.assertEqual(code, 2)
        self.assertRegex(err, "no model passed its checks: .*a.basalt: unknown argument: --spec")

    def named(self, a, b, **server):
        """main() with two models of these aliases: (exit code, stderr, the names that serve)."""
        code, err, _, reg = self.run_main({"version": 2, "server": server, "models": [{"model": "m", "alias": a}, {"model": "n", "alias": b}]})
        return code, err, [s.svc.model for s in reg.slots if s.svc is not None] if reg else []

    def counts(self, folder, *names, hold=None, share=True, argv=()):
        """main() with these models and one request to each: ({file: (requests, model, price)}, what the start said of them).
        `hold`: this file is open in another program during the start; without `share` that one lets nobody read it."""
        import contextlib
        import io
        files = lambda: {p.name[len("c.totals."):-len("json")]: (j.get("requests"), j.get("model"), j.get("cost_input_per_million"))
                         for p in sorted(folder.iterdir()) for j in [json.loads(p.read_text(encoding="utf-8"))]}
        rename, opened, held = os.rename, open, folder / hold if hold else None

        def busy(path):
            if held is not None and Path(path) == held:
                raise PermissionError(13, "in use by another process", str(path))

        def renamed(a, b):
            busy(a)
            return rename(a, b)

        def opens(path, *a, **k):
            if not share:
                busy(path)
            return opened(path, *a, **k)
        with contextlib.redirect_stdout(io.StringIO()) as out, mock.patch("serve.totals.os.rename", renamed), \
                mock.patch("serve.totals.open", opens, create=True), mock.patch("serve.totals.time.sleep"):
            code, err, _, reg = self.run_main({"version": 2, "server": {"totals-file": str(folder / "c.totals.json")},
                                               "models": [{"model": n, "alias": n} for n in names]}, argv=argv)
        self.assertEqual(code, 0, err)
        for slot in reg.slots:
            with slot.svc.status_lock:                   # the other program has closed the file by now
                slot.svc.requests_done += 1
                slot.svc._save_totals()
        return files(), "\n".join(line.replace(str(folder) + os.sep, "") for line in out.getvalue().splitlines() if "count" in line)

    def totals_folder(self, **files):
        """A new folder with these totals files: requests, model (None: written by 1.3.2) and price."""
        import tempfile
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        for name, (requests, model, price) in files.items():
            name = "c.totals.json" if name == "one" else f"c.totals.{name}.json"
            (Path(temp.name) / name).write_text(json.dumps({"since": 5, **({"model": model} if model else {}), "requests": requests,
                                                            "cost_input_per_million": price}))
        return Path(temp.name)

    def test_one_model_in_the_place_of_another_whose_file_is_held(self):
        """It went on with the other's counts and prices, wrote its own name over them, and the start named a file that was not there."""
        d = self.totals_folder(one=(1000, "A", 3))
        for n, share in ((1, True), (2, False)):
            now, said = self.counts(d, "B", hold="c.totals.json", share=share)
            self.assertEqual(now, {"": (1000, "A", 3), "b.": (n, "B", 0)})
            self.assertRegex(said, r"warning +c\.totals\.json.* could not be (renamed|opened): in use by another process\. It stays as it is\. B counts in c\.totals\.b\.json")
        now, said = self.counts(d, "B")
        self.assertEqual(now, {"": (3, "B", 0), "a.": (1000, "A", 3)})
        self.assertIn("c.totals.json held the counts and prices of A: they are kept in c.totals.a.json", said)
        self.assertEqual(self.counts(d, "A", "B")[0], {"a.": (1001, "A", 3), "b.": (4, "B", 0)})
        self.assertEqual(self.counts(d, "A")[0], {"": (1002, "A", 3), "b.": (4, "B", 0)})

    def test_a_models_own_file_that_is_held_is_gone_on_with_where_it_is(self):
        """The run began a new one, and no later start took the old one over it: the user had to."""
        d = self.totals_folder(one=(12, "A", 3))
        now, said = self.counts(d, "A", "B", hold="c.totals.json")                       # one becomes several
        self.assertEqual(now, {"": (13, "A", 3), "b.": (1, "B", 0)})
        self.assertRegex(said, r"warning +c\.totals\.json could not be renamed: in use by another process\. A goes on with its counts and prices in that file")
        self.assertEqual(self.counts(d, "A", "B")[0], {"a.": (14, "A", 3), "b.": (2, "B", 0)})
        now, said = self.counts(d, "A", hold="c.totals.a.json")                          # and several one
        self.assertEqual(now, {"a.": (15, "A", 3), "b.": (2, "B", 0)})
        self.assertRegex(said, r"warning +c\.totals\.a\.json could not be renamed")
        self.assertEqual(self.counts(d, "A")[0], {"": (16, "A", 3), "b.": (2, "B", 0)})

    def test_a_totals_file_that_nobody_can_read_at_the_start_is_not_written_over(self):
        d = self.totals_folder(one=(12, "A", 3))
        now, said = self.counts(d, "A", hold="c.totals.json", share=False)
        self.assertEqual(now, {"": (12, "A", 3), "a.": (1, "A", 0)})
        self.assertIn("If c.totals.json counts A, the next start that can open it goes on with it", said)
        self.assertEqual(self.counts(d, "A")[0], {"": (13, "A", 3), "a.": (1, "A", 0)})
        d = self.totals_folder(a=(12, "A", 3), b=(7, "B", 1))
        now, said = self.counts(d, "A", "B", hold="c.totals.a.json", share=False)        # the single file is for no one of several
        self.assertEqual(now, {"a.": (12, "A", 3), "b.": (8, "B", 1)})
        self.assertIn("A counts only until the server stops", said)
        now, said = self.counts(d, "A", hold="c.totals.a.json", share=False)
        self.assertEqual(now, {"": (1, "A", 0), "a.": (12, "A", 3), "b.": (8, "B", 1)})
        self.assertIn("To go on with c.totals.a.json, stop the server, move c.totals.json away and start again", said)

    def test_a_totals_file_without_a_name_is_gone_on_with(self):
        for hold in (None, "c.totals.json"):                 # written by 1.3.2: nothing is moved
            d = self.totals_folder(one=(12, None, 3))
            self.assertEqual(self.counts(d, "A", hold=hold), ({"": (13, "A", 3)}, ""))
            self.assertEqual(self.counts(d, "B")[0], {"": (1, "B", 0), "a.": (13, "A", 3)})
        d = self.totals_folder(a=(12, None, 3), b=(7, None, 1))
        self.assertEqual(self.counts(d, "A", hold="c.totals.a.json")[0], {"a.": (13, "A", 3), "b.": (7, None, 1)})
        self.assertEqual(self.counts(d, "B")[0], {"": (8, "B", 1), "a.": (13, "A", 3)})

    def test_the_name_the_installer_writes_into_a_totals_file_is_read(self):
        """installer/install-old.ps1, Save-TotalsModel: the first line, with Windows' line end, the rest as 1.3.2 wrote it."""
        d = self.totals_folder()
        written = b'{\r\n  "model": "A",\r\n  "pack": "%s",\n  "since": 5,\n  "requests": 12,\n  "cost_input_per_million": 3\n}'
        (d / "c.totals.json").write_bytes(written % b"A")
        self.assertEqual(self.counts(d, "B", hold="c.totals.json")[0], {"": (12, "A", 3), "b.": (1, "B", 0)})
        self.assertEqual(self.counts(d, "A", "B")[0], {"a.": (13, "A", 3), "b.": (2, "B", 0)})
        d = self.totals_folder()                            # the only model gets another name before it has answered here
        (d / "c.totals.json").write_bytes(written % b"B")
        self.assertEqual(self.counts(d, "B")[0], {"": (13, "B", 3)})

    def test_a_reset_of_counts_that_are_held_does_not_stop_the_start(self):
        d = self.totals_folder(one=(12, "A", 3))
        with mock.patch("serve.totals.totals_reset_file", side_effect=PermissionError(13, "in use")):
            now, said = self.counts(d, "A", argv=("--totals-reset",))
        self.assertEqual(now, {"": (13, "A", 3)})
        self.assertRegex(said, "warning +the counts of A could not be reset")

    def test_a_model_whose_place_is_taken_when_the_other_has_a_file_already(self):
        """1.3.2 had both, then B alone, and moved nothing. A went on with B's counts and prices, its own lay unused beside them."""
        d = self.totals_folder(one=(60, None, 7), a=(500, None, 3), b=(40, None, 7))
        self.assertEqual(self.counts(d, "B")[0], {"": (61, "B", 7), "a.": (500, None, 3), "b.": (40, None, 7)})
        now, said = self.counts(d, "A", hold="c.totals.json")
        self.assertEqual(now, {"": (61, "B", 7), "a.": (501, "A", 3), "b.": (40, None, 7)})
        now, said = self.counts(d, "A")
        self.assertEqual(now, {"": (502, "A", 3), "b.": (40, None, 7), "b-2.": (61, "B", 7)})
        self.assertIn("c.totals.json held the counts and prices of B: they are kept in c.totals.b-2.json (c.totals.b.json was there already)", said)
        (d / "c.totals.json").write_text(json.dumps({"requests": 9, "model": "B"}))      # once more: the next free name
        self.assertEqual(self.counts(d, "C")[0], {"": (1, "C", 0), "b.": (40, None, 7), "b-2.": (61, "B", 7), "b-3.": (9, "B", None)})

    def test_a_file_that_names_another_model_is_not_a_models_own(self):
        """Renamed by hand, say. With several, the other's own name may be the one it is about to write itself."""
        d = self.totals_folder(b=(40, "A", 7))
        self.assertEqual(self.counts(d, "B")[0], {"": (1, "B", 0), "b.": (40, "A", 7)})
        d = self.totals_folder(b=(40, "A", 7))
        now, said = self.counts(d, "A", "B", hold="c.totals.b.json")
        self.assertEqual(now, {"a.": (1, "A", 0), "b.": (40, "A", 7)})
        self.assertIn("B counts only until the server stops", said)
        now, said = self.counts(d, "A", "B")
        self.assertEqual(now, {"a.": (2, "A", 0), "a-2.": (40, "A", 7), "b.": (1, "B", 0)})
        self.assertIn("c.totals.b.json held the counts and prices of A: they are kept in c.totals.a-2.json", said)

    def test_names_of_the_same_letters_and_digits_serve_only_without_a_totals_file(self):
        # each model's lifetime counters are kept in a file named by its letters and digits (config_check says the same)
        for a, b in (("mymodel", "MyModel"), ("qwen4", "qwen-4")):
            code, err, serving = self.named(a, b)
            self.assertEqual((code, serving), (0, [a]), err)
            self.assertIn("would share the totals file", err)
            code, err, serving = self.named(a, b, **{"totals-file": "none"})
            self.assertEqual((code, serving), (0, [a, b]), err)

    def test_a_totals_file_that_names_no_file_stops_the_start(self):
        code, err, serving = self.named("a", "b", **{"totals-file": "."})
        self.assertEqual((code, serving), (2, []), err)
        self.assertIn("--totals-file '.' names no file", err)
        self.assertNotIn("alias", err)

    def test_a_name_without_letters_or_digits_leaves_only_its_own_model_out(self):
        code, err, serving = self.named("!!!", "other")
        self.assertEqual((code, serving), (0, ["other"]), err)
        self.assertIn("has no letters or digits", err)

    def test_removed_kv_in_final_error(self):
        def plan(*args, **kwargs):
            raise ValueError("bad format")
        code, err, _, _ = self.run_main({"models": [{"model": "a.basalt", "kv": "q4_0"}]}, plan)
        self.assertEqual(code, 2)
        self.assertIn("requested --kv q4_0", err.split("no model passed its checks")[-1])
        from serve.config import slots_text
        self.assertIn("requested --max-running 2", slots_text(1, 786432, "full", 2))

    def test_a_model_that_takes_no_adapters_says_so(self):
        def plan(engine_bin, path, gpu, words, mode=None, share=None):
            raise ValueError("unknown argument: --adapter")
        code, err, _, _ = self.run_main({"models": [{"model": "a.basalt", "kv": "fp16", "adapter": "a.basalt"}]}, plan)
        self.assertEqual(code, 2)
        self.assertIn('a.basalt: this model takes no adapters: take the "adapter" out of its entry, and out of the file every entry that has it as its "base"\n', err)

    def test_a_kv_the_entry_cannot_take_fails_it_and_a_top_level_one_is_skipped(self):
        def plan(engine_bin, path, gpu, words, mode=None, share=None):
            if path.endswith("b.basalt") and "--kv" in words:
                raise ValueError("unknown argument: --kv")
            return {"devices": "0", "cards": []}
        code, err, _, reg = self.run_main({"models": [{"model": "a.basalt", "kv": "int8"}, {"model": "b.basalt", "kv": "int8"}]}, plan)
        self.assertEqual(code, 0)
        self.assertIn("b.basalt: unknown argument: --kv", err)
        code, _, calls, _ = self.run_main({"engine": {"kv": "int8"}, "models": [{"model": "a.basalt"}, {"model": "b.basalt"}]}, plan,
                                       refused=lambda bin_, path, group: path.endswith("b.basalt") and group[0] == "--kv")
        self.assertEqual(code, 0)
        self.assertEqual(calls[0].args[3], ["--serve", "--kv", "int8"])
        self.assertEqual(calls[1].args[3], ["--serve"])

    def test_a_context_past_the_maximum_stops_the_start(self):
        def plan(engine_bin, path, gpu, words, mode=None, share=None):
            raise ValueError("--max-context 2097152 is past the model's maximum context of 1048576 tokens")
        code, err, _, reg = self.run_main({"models": [{"model": "b.basalt", "max-context": 2097152}]}, plan)
        self.assertEqual(code, 2)
        self.assertIn("past the model's maximum", err)

    def test_a_top_level_flag_a_model_refuses_is_left_out(self):
        code, _, calls, _ = self.run_main({"engine": {"spec": 7},
                                        "models": [{"model": "a.basalt"}, {"model": "b.basalt"}]},
                                       refused=lambda bin_, path, group: path.endswith("b.basalt") and group[0] == "--spec")
        self.assertEqual(code, 0)
        self.assertEqual(calls[0].args[3], ["--serve", "--spec", "7"])
        self.assertEqual(calls[1].args[3], ["--serve"])

    def test_a_flag_no_model_has_stops_the_start(self):
        code, err, _, reg = self.run_main({"engine": {"spc": 7}, "models": [{"model": "a.basalt"}]})
        self.assertEqual(code, 2)
        self.assertIn("--spc is not an engine flag", err)

    def test_the_models_are_checked_after_the_server_listens(self):
        order = []

        def plan(*a):
            order.append("plan")
            return {"devices": "0", "cards": []}

        def listen(*a, **k):
            order.append("listen")
            return mock.MagicMock()
        code, _, _, _ = self.run_main({"models": [{"model": "a.basalt"}]}, plan, listen=listen)
        self.assertEqual(order, ["listen", "plan"])


class Names(unittest.TestCase):
    def service(self, tok, name, args=(), path=None):
        engine = MockEngine(tok, "x")
        engine.spawn = (None, list(args))
        if path is not None:
            engine.model_path = path
        return Service(engine, tok, ChatTemplate.from_file(TEMPLATE), model_name=name)

    def test_two_entries_cannot_share_a_name_or_a_conversation_folder(self):
        import io
        from serve import server
        tok = ByteTokenizer()
        with self.assertRaisesRegex(server.ModelError, "names two models"):
            server.check_models([self.service(tok, "A"), self.service(tok, "A")])
        shared = ["--conversation-cache-disk-mib", "100", "--conversation-cache-dir", "/x"]
        with self.assertRaisesRegex(server.ModelError, "share the conversation folder"):
            server.check_models([self.service(tok, "A", shared), self.service(tok, "B", shared)])
        server.check_models([self.service(tok, "A", shared), self.service(tok, "B")])

    def test_two_aliases_may_share_one_model_file(self):
        # docs/configuration/models.md: the file's name is a request route, not an identity; two profiles of one
        # file each carry their own alias, so check_models must accept them and only refuse duplicate aliases.
        import io
        from serve import server
        tok = ByteTokenizer()
        one = "models/Qwen3.8-27B.basalt"
        server.check_models([self.service(tok, "qwen3.8-27b", path=one),
                             self.service(tok, "qwen3.8-27b-vision", path=one)])
        with self.assertRaisesRegex(server.ModelError, "names two models"):
            server.check_models([self.service(tok, "same", path=one), self.service(tok, "same", path=one)])


if __name__ == "__main__":
    unittest.main()
