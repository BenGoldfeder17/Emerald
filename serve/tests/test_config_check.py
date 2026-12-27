"""`python -m serve.config_check`: every setting of a --config file the server would refuse, with the place it is about."""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import config, config_check
from serve.engine import suspend
from serve.engine.modelfile import ModelFile  # noqa: F401 - puts tools/ on the path
from model_file import ModelWriter  # noqa: E402

SRC = Path(__file__).resolve().parents[2] / "src" / "models"


class ConfigCheck(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.here = Path(self.dir.name)

    def write(self, text) -> str:
        path = self.here / "basalt_config.json"
        path.write_text(text if isinstance(text, str) else json.dumps(text), encoding="utf-8")
        return str(path)

    def pack(self, name="m", arch="nemotronh", vision=False, **kv) -> str:
        """A small model file of architecture `arch`; its name, as a config beside it names it."""
        w = ModelWriter(str(self.here / name))
        w.add_bytes("meta", json.dumps({"name": f"tiny {arch}", "gguf_kv": {"general.architecture": arch, **kv}}).encode())
        w.add_bytes("experts", b"\1" * 9000)
        if vision:
            w.add_bytes("vision/mmproj", b"MMPROJ")
        w.close()
        return name

    def packs(self, doc):
        """pack_problems of `doc` as ({path: message}, {path: message})."""
        return tuple({p["path"]: p["message"] for p in found} for found in config_check.pack_problems(self.write(doc)))

    def check(self, doc, engine_flags=None):
        with mock.patch.object(config_check, "engine_flags_of", return_value=engine_flags):
            return config_check.problems(self.write(doc), "engine" if engine_flags is not None else None)

    def test_a_good_file_has_no_errors(self):
        self.assertEqual(self.check({"version": 2, "server": {"port": 8081}, "engine": {"kv": "int8"},
                                     "models": [{"model": "m.basalt"}]}, {"--kv"}), [])

    def test_every_unknown_key_is_named_with_its_place(self):
        errors = self.check({"version": 2, "server": {"nope": 1, "also": 2}, "models": [{"model": "m", "gpu-mode": 1,
                                                                                         "x": True}]}, {"--gpu"})
        self.assertEqual([e["path"] for e in errors], ["server.nope", "server.also", "models[0]"])
        self.assertIn("not a server option", errors[0]["message"])
        self.assertIn("--x is not an engine flag", errors[2]["message"])

    def test_an_engine_flag_is_checked_once_however_many_models_have_it(self):
        errors = self.check({"version": 2, "engine": {"nonesuch": 1}, "models": [{"model": "a"}, {"model": "b"}]}, {"--kv"})
        self.assertEqual([(e["path"], e["message"]) for e in errors], [("engine", "--nonesuch is not an engine flag")])

    def test_invalid_values_are_named_with_their_flag(self):
        errors = self.check({"version": 2, "server": {"port": "abc"}, "models": [{"model": "m"}]})
        self.assertEqual(errors, [{"path": "--port", "message": "invalid int value: 'abc'"}])

    def test_a_value_of_the_wrong_kind_in_the_file(self):
        errors = self.check({"version": 2, "server": {"port": [1, 2]}, "models": [{"model": "m"}, {"model": ""}]})
        self.assertEqual([e["path"] for e in errors], ["server.port", "models[1]"])

    def test_an_engine_integer_that_is_not_one_is_named_with_its_flag(self):
        # `--max-context 8k` ends a start in "needs an integer within range"; the check says it before a start
        errors = self.check({"version": 2, "engine": {"max-context": "8k", "kv": "int8"},
                             "models": [{"model": "m"}]})
        self.assertEqual([(e["path"], e["message"]) for e in errors],
                         [("engine", "--max-context needs an integer within range")])
        self.assertEqual(self.check({"version": 2, "engine": {"max-context": 8192, "max-running": 4},
                                     "models": [{"model": "m"}]}), [])

    def test_a_model_entrys_own_integer_is_checked_too(self):
        errors = self.check({"version": 2, "models": [{"model": "m", "max-context": "1.5"}]})
        self.assertEqual([e["path"] for e in errors], ["models[0]"])

    def test_a_negative_int_is_left_to_the_engines_minimum(self):
        # the engine raises a value under the flag's minimum to it; the check must not refuse it
        self.assertEqual(self.check({"version": 2, "engine": {"prompt-cache": -4},
                                     "models": [{"model": "m"}]}), [])

    def test_an_engine_integer_overflow_or_non_decimal_word_is_refused(self):
        for bad in ("999999999999999999999999", "+2", "1_000"):
            errors = self.check({"version": 2, "engine": {"max-new": bad}, "models": [{"model": "m"}]})
            self.assertEqual([(e["path"], e["message"]) for e in errors],
                             [("engine", "--max-new needs an integer within range")], bad)

    def test_an_engine_count_uses_the_nonnegative_message(self):
        for bad in ("8k", -1, 9999999999999):
            errors = self.check({"version": 2, "engine": {"ram-reserve-mib": bad}, "models": [{"model": "m"}]})
            self.assertEqual([(e["path"], e["message"]) for e in errors],
                             [("engine", "--ram-reserve-mib needs a nonnegative integer within range")], bad)
        self.assertEqual(self.check({"version": 2, "engine": {"ram-reserve-mib": 0, "conversation-cache-slots": 4},
                                     "models": [{"model": "m"}]}), [])

    def test_a_value_outside_a_flags_list_is_refused(self):
        errors = self.check({"version": 2, "engine": {"gpu-wait": "lazily"}, "models": [{"model": "m"}]})
        self.assertEqual([(e["path"], e["message"]) for e in errors],
                         [("engine", "--gpu-wait takes auto, spin, yield, block, lazy, not 'lazily'")])
        self.assertEqual(self.check({"version": 2, "engine": {"gpu-wait": "lazy"}, "models": [{"model": "m"}]}), [])

    def test_model_cache_mib_follows_the_starts_rule(self):
        two = {"version": 2, "server": {"model-cache-mib": 4000}, "models": [{"model": "a"}, {"model": "b"}]}
        with mock.patch.object(suspend, "available", return_value=False):
            errors = self.check(two)
        self.assertEqual([e["path"] for e in errors], ["server.model-cache-mib"])
        self.assertIn("Linux only", errors[0]["message"])
        with mock.patch.object(suspend, "available", return_value=True):
            self.assertEqual(self.check(two), [])
            one = self.check({**two, "models": [{"model": "a"}]})
        self.assertIn("two or more models", one[0]["message"])

    def test_a_removed_setting_is_a_note_and_not_an_error(self):
        # releases up to 1.2.0 documented relaxed-drafting: a file that has it must keep starting
        doc = {"version": 2, "engine": {"relaxed-drafting": True, "dump-final-r": "r.f32", "kv": "int8"},
               "models": [{"model": "m", "relaxed_drafting": 0.5}]}
        with mock.patch.object(config_check, "engine_flags_of", return_value={"--kv"}):
            errors, notes, models, _ = config_check._problems_and_models(self.write(doc), "engine")
        self.assertEqual(errors, [])
        self.assertEqual([n["path"] for n in notes], ["engine.relaxed-drafting", "engine.dump-final-r", "models[0].relaxed_drafting"])
        self.assertEqual(models[0].shared_words + models[0].own_words, ["--kv", "int8"])

    def test_two_models_of_one_alias_are_refused(self):
        errors = self.check({"version": 2, "models": [{"model": "m", "alias": "a"}, {"model": "n", "alias": "a"}]})
        self.assertEqual(errors, [{"path": "models[1].alias", "message": "'a' is the alias of models[0] too"}])

    def test_names_that_would_share_a_totals_file_are_refused(self):
        # the start leaves the later model out (test_router_startup): the file is named by a name's letters and digits
        for a, b in (("mymodel", "MyModel"), ("qwen4", "qwen-4")):
            doc = {"version": 2, "models": [{"model": self.pack("m"), "alias": a}, {"model": self.pack("n"), "alias": b}]}
            errors = self.check(doc)
            self.assertEqual([e["path"] for e in errors], ["models[1].alias"])
            self.assertIn("models[0]", errors[0]["message"])
            self.assertIn("totals-file", errors[0]["message"])
            self.assertEqual(self.check({**doc, "server": {"totals-file": "off"}}), [])
        # a model without an alias has its file's name
        doc["models"][0].pop("alias")
        doc["models"][1]["alias"] = "Tiny-NemotronH"
        errors, _ = self.packs(doc)
        self.assertEqual(list(errors), ["models[1]"])
        self.assertIn("totals-file", errors["models[1]"])
        self.assertEqual(self.packs({**doc, "server": {"totals-file": "none"}})[0], {})

    def test_a_control_vector_flag_of_1_3_0_names_what_took_its_place(self):
        for key, value in (("control-vector", "v.gguf"), ("control-vector-layer-range", [1, 4]), ("cvec_mode", "add")):
            for where, doc in (("engine", {"engine": {key: value}, "models": [{"model": "m"}]}),
                               ("models[0]", {"models": [{"model": "m", key: value}]})):
                with self.subTest(doc=doc):
                    doc["version"] = 2
                    self.assertEqual(self.check(doc), [])
                    (note,) = config_check._problems_and_models(self.write(doc))[1]
                    self.assertEqual(note["path"], f"{where}.{key}")
                    self.assertIn('the "adapter" of a model entry', note["message"])
        with self.assertRaisesRegex(ValueError, "--cvec-mode is no longer a setting"):
            config.check_engine_flags(["--cvec-mode", "add"], None, "command line")

    def test_a_name_without_letters_or_digits_names_no_totals_file(self):
        doc = {"version": 2, "models": [{"model": self.pack("m"), "alias": "!!!"}, {"model": self.pack("n"), "alias": "b"}]}
        errors = self.check(doc)
        self.assertEqual([e["path"] for e in errors], ["models[0].alias"])
        self.assertIn("no letters or digits", errors[0]["message"])
        self.assertEqual(self.check({"version": 2, "models": doc["models"][:1]}), [], "one model keeps the config's own file")

    def test_a_totals_file_that_names_no_file_is_the_settings_fault_and_not_the_names(self):
        for count in (1, 2):
            errors = self.check({"version": 2, "server": {"totals-file": "."},
                                 "models": [{"model": "m", "alias": "a"}, {"model": "n", "alias": "b"}][:count]})
            self.assertEqual([(e["path"], e["message"]) for e in errors], [("server.totals-file", "'.' names no file")])

    def test_the_servers_limits_are_the_starts(self):
        errors = self.check({"version": 2, "server": {"max-queue": -1, "queue-timeout": -5, "max-loaded-models": 0, "max-payload-mib": 0},
                             "models": [{"model": "m"}]})
        self.assertEqual([(e["path"], e["message"]) for e in errors],
                         [("server.max-loaded-models", "0 must be at least 1"), ("server.max-queue", "-1 must be 0 (no limit) or more"),
                          ("server.queue-timeout", "-5.0 must be 0 (no limit) or more seconds"),
                          ("server.max-payload-mib", "0 must be at least 1")])

    def test_aliases_that_differ_only_in_case_are_noted_and_not_refused(self):
        # without totals files the server serves both: startup.pick_named takes the exact name first
        path = self.write({"version": 2, "server": {"totals-file": "none"}, "models": [
            {"model": self.pack("m"), "alias": "MyModel"}, {"model": self.pack("n"), "alias": "mymodel"}]})
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(config_check.main([path]), 0)
        self.assertEqual(err.getvalue(), "")
        self.assertEqual(out.getvalue().splitlines(), [
            f"{path}: note: models[1].alias: 'mymodel' and 'MyModel' (models[0]) differ only in case: a request has to spell "
            "the one it wants exactly"])

    def test_a_conversation_folder_shared_by_models_is_refused_when_they_write_to_it(self):
        two = [{"model": "m", "alias": "a"}, {"model": "n", "alias": "b"}]
        shared = {"conversation-cache-dir": "/tmp/shared", "conversation-cache-disk-mib": 8192}
        errors = self.check({"version": 2, "engine": shared, "models": two})
        self.assertEqual([e["path"] for e in errors], ["engine.conversation-cache-dir"])
        # the server starts with a folder nobody writes to (server.check_models)
        for unused in ({"conversation-cache-dir": "/tmp/shared"}, {**shared, "conversation-cache-disk-mib": 0}):
            self.assertEqual(self.check({"version": 2, "engine": unused, "models": two}), [])
        self.assertEqual(self.check({"version": 2, "engine": shared,
                                     "models": [{**two[0], "conversation-cache-dir": "/tmp/a"},
                                                {**two[1], "conversation-cache-dir": "/tmp/b"}]}), [])
        errors = self.check({"version": 2, "engine": {"conversation-cache-disk-mib": 8192},
                             "models": [{**m, "conversation-cache-dir": "/tmp/same"} for m in two]})
        self.assertEqual([e["path"] for e in errors], ["models[1].conversation-cache-dir"])

    def test_two_entries_of_one_file_cannot_share_its_default_conversation_folder(self):
        doc = {"version": 2, "engine": {"conversation-cache-disk-mib": 64},
               "models": [{"model": self.pack("m"), "alias": "a"}, {"model": "m", "alias": "b"}]}
        errors, _ = self.packs(doc)
        self.assertEqual(list(errors), ["models[1]"])
        self.assertIn("conversation-cache-dir", errors["models[1]"])
        doc["models"][1]["conversation-cache-dir"] = "D:/other"
        self.assertEqual(self.packs(doc)[0], {}, "a folder of its own")
        del doc["models"][1]["conversation-cache-dir"], doc["engine"]
        self.assertEqual(self.packs(doc)[0], {}, "nothing is kept on disk")

    def test_two_files_of_one_model_name_need_an_alias(self):
        doc = {"version": 2, "models": [{"model": self.pack("m")}, {"model": self.pack("n", extra=1)}]}
        errors, _ = self.packs(doc)
        self.assertEqual(list(errors), ["models[1]"])
        self.assertIn("alias", errors["models[1]"])
        doc["models"][1]["alias"] = "other"
        self.assertEqual(self.packs(doc)[0], {})

    def test_true_is_refused_where_the_engine_needs_a_value(self):
        errors = self.check({"version": 2, "engine": {"max-context": True, "stop-eos": True, "drift-guard": True},
                             "models": [{"model": "m", "kv": True}]}, {"--max-context", "--stop-eos", "--drift-guard", "--kv"})
        self.assertEqual([(e["path"], e["message"]) for e in errors],
                         [("engine", "--max-context needs a value"), ("models[0]", "--kv needs a value")])

    def test_a_model_file_that_is_missing_or_no_pack_is_an_error(self):
        self.pack("cut")
        whole = (self.here / "cut").read_bytes()
        (self.here / "cut").write_bytes(whole[:-9000])
        at, size, _ = ModelFile(self.pack_path("damaged")).sections["meta"]
        with open(self.here / "damaged", "r+b") as f:
            f.seek(at + size - 3)
            f.write(b"?")
        (self.here / "zeros").write_bytes(b"BASALTMF" + b"\0" * 9000)
        (self.here / "short").write_bytes(b"BASALTMF")
        (self.here / "other").write_bytes(b"GGUF" + b"\3" * 9000)
        self.pack("nameless", arch="")
        names = ["gone", "cut", "damaged", "zeros", "short", "other", "nameless"]
        errors, notes = self.packs({"version": 2, "models": [{"model": n} for n in names]})
        for i, said in enumerate(["does not exist", "truncated", "does not match its checksum", "its header is empty",
                                  "", "not a .basalt model file", "names no architecture"]):
            self.assertIn(said, errors[f"models[{i}].model"])
        self.assertEqual((len(errors), notes), (len(names), {}))

    def pack_path(self, name):
        return str(self.here / self.pack(name))

    def test_an_entry_may_hold_only_settings_its_model_takes(self):
        self.pack()
        errors, notes = self.packs({"version": 2, "models": [
            {"model": "m", "kv": "nonsense", "ple-io": "vram", "prompt_a16": "global", "spec": 64, "max-context": 8192,
             "max-running": 4, "conversation-cache-mib": 1}]})
        self.assertEqual(sorted(errors), ["models[0].kv", "models[0].ple-io", "models[0].prompt-a16"])
        self.assertIn("tiny nemotronh (nemotronh) does not take this setting", errors["models[0].ple-io"])
        self.assertIn("taken by museglimmer", errors["models[0].prompt-a16"])
        self.assertEqual(errors["models[0].kv"], "'nonsense' is not a KV format of tiny nemotronh (nemotronh): fp16, int8, fp8")
        self.assertEqual(notes, {})

    def test_an_engine_setting_a_model_lacks_is_a_note_and_not_an_error(self):
        self.pack("cascade")
        self.pack("qwen", arch="qwen4exp")
        doc = {"version": 2, "engine": {"ple-io": "auto", "embedding-gpu": True, "gpu-wait": "lazy"},
               "models": [{"model": "cascade"}, {"model": "qwen"}]}
        errors, notes = self.packs(doc)
        self.assertEqual(errors, {})
        self.assertEqual(notes, {"models[0]": "tiny nemotronh (nemotronh) does not take engine.ple-io, engine.embedding-gpu: "
                                              "left out for this model"})
        out, err = io.StringIO(), io.StringIO()
        path = self.write(doc)
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(config_check.main([path]), 0)
        self.assertTrue(out.getvalue().startswith(f"{path}: note: models[0]: tiny nemotronh"))
        self.assertEqual(err.getvalue(), "")

    def test_kv_is_checked_where_it_is_set_and_an_entrys_own_wins(self):
        self.pack("cascade")
        self.pack("mistral", arch="mistral5")
        errors, _ = self.packs({"version": 2, "engine": {"kv": "fp16"}, "models": [{"model": "cascade"}, {"model": "mistral"}]})
        self.assertEqual(errors, {"engine.kv": "'fp16' is not a KV format of tiny mistral5 (mistral5): fp8, int8"})
        self.assertEqual(self.packs({"version": 2, "engine": {"kv": "fp16"}, "models": [
            {"model": "cascade"}, {"model": "mistral", "kv": "fp8"}]}), ({}, {}))

    def test_a_kv_format_no_model_has_is_named_without_the_file(self):
        errors, _ = self.packs({"version": 2, "models": [{"model": "gone", "kv": "nonsense"}, {"model": "gone", "kv": "nvfp4"}]})
        self.assertEqual(sorted(errors), ["models[0].kv", "models[0].model", "models[1].model"])

    def test_the_kv_formats_are_the_engines(self):
        if not SRC.is_dir():
            self.skipTest("no engine sources in this tree")
        found = {}
        for path in SRC.glob("*/*.cpp"):
            text = path.read_text(encoding="utf-8")
            m = re.search(r"kv_formats\(\) (?:const override )?\{\s*(?:return|static const model::KvFormats formats =) "
                          r"\{(\{.*?\})\};", text)
            if m:
                found[path.parent.name] = tuple(re.findall(r'\{"(\w+)"', m[1]))
        found["qwen35moe"] = found["qwen35"]
        self.assertEqual(found, config_check.KV_FORMATS)

    def test_image_input_needs_an_encoder_in_the_file(self):
        self.pack("cascade")
        self.pack("qwen", arch="qwen4exp", vision=True)
        self.pack("muse", arch="museglimmer", vision=True)
        errors, _ = self.packs({"version": 2, "models": [{"model": "cascade", "vision": "dynamic"},
                                                         {"model": "qwen", "vision": "dynamic"},
                                                         {"model": "muse", "vision": "cpu"}]})
        self.assertEqual(sorted(errors), ["models[0].vision", "models[2].vision"])
        self.assertIn("no vision projector", errors["models[0].vision"])
        self.assertIn("encoded in the engine", errors["models[2].vision"])

    def test_image_input_turned_off_needs_no_encoder(self):
        doc = {"version": 2, "engine": {"vision": "dynamic"},
               "models": [{"model": self.pack("q", "qwen4exp", vision=True)},
                          {"model": self.pack("c", "nemotronh"), "vision": "off"},
                          {"model": self.pack("m", "museglimmer"), "vision": None}]}
        self.assertEqual(self.packs(doc)[0], {})
        doc["models"][1].pop("vision")                          # the engine's setting then holds for it too
        self.assertEqual(list(self.packs(doc)[0]), ["models[1].vision"])

    def test_a_path_outside_the_consoles_code_page_does_not_end_the_check(self):
        folder = self.here / "\u0141\u00f3d\u017a"
        folder.mkdir()
        self.here = folder
        path = self.write({"version": 2, "engine": {"ple-io": "direct"}, "models": [{"model": self.pack("m", "museglimmer")}]})
        env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}
        r = subprocess.run([sys.executable, "-B", "-m", "serve.config_check", path], capture_output=True, env=env,
                           cwd=str(Path(config_check.__file__).resolve().parents[1]))
        self.assertEqual((r.returncode, r.stderr), (0, b""))
        self.assertIn(b"note: ", r.stdout)

    def test_a_file_that_cannot_be_read(self):
        self.assertEqual(self.check("{")[0]["path"], None)
        self.assertIn("not valid JSON", self.check("{")[0]["message"])
        self.assertIn("cannot read", config_check.problems(str(self.here / "gone.json"))[0]["message"])
        (self.here / "basalt_config.json").unlink()
        (self.here / "basalt_config.qwen4.json").write_text("{}")
        self.assertIn("copy a preset to that name: basalt_config.qwen4.json", config_check.problems(str(self.here / "basalt_config.json"))[0]["message"])

    def test_the_server_still_refuses_at_the_first_error(self):
        path = self.write({"version": 2, "server": {"nope": 1, "also": 2}, "models": [{"model": "m"}]})
        with self.assertRaisesRegex(ValueError, "server.nope"):
            config.load_config_file(path, config.build_parser())

    def test_json_output_and_exit_codes(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = config_check.main([self.write({"version": 2, "server": {"nope": 1}, "models": [{"model": "m"}]}), "--json"])
        doc = json.loads(out.getvalue())
        self.assertEqual((code, doc["ok"], err.getvalue()), (1, False, ""))
        self.assertEqual([e["path"] for e in doc["errors"]], ["server.nope", "models[0].model"])
        self.assertEqual(doc["notes"], [])
        self.pack()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(config_check.main([self.write({"version": 2, "models": [{"model": "m"}]}), "--json"]), 0)

    def test_text_output_is_one_line_per_error(self):
        err = io.StringIO()
        path = self.write({"version": 2, "server": {"nope": 1}, "models": [{"model": self.pack()}]})
        with contextlib.redirect_stderr(err):
            self.assertEqual(config_check.main([path]), 1)
        self.assertEqual(err.getvalue().splitlines(), [f'{path}: server.nope: not a server option (engine flags go under "engine")'])


if __name__ == "__main__":
    unittest.main()
