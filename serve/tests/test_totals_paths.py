import json
import math
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve import totals
from serve.totals import totals_add_saved, totals_load_file, totals_path_for_model, totals_path_of, totals_take_over, totals_write_file


class TotalsPaths(unittest.TestCase):
    def test_each_model_gets_a_lowercase_file_without_spaces(self):
        base = totals_path_of("", "/m/basalt_config.json")
        # serve/totals.py builds the paths with Path, whose separators follow the platform, so compare through Path too.
        self.assertEqual(totals_path_for_model(base, "Qwen 3.8 FN"), str(Path("/m/basalt_config.totals.qwen3.8fn.json")))
        self.assertEqual(totals_path_for_model(base, "DeepSeek V4.1 Flash"), str(Path("/m/basalt_config.totals.deepseekv4.1flash.json")))
        self.assertEqual(totals_path_for_model(base, "Inkling 2 Mini"), str(Path("/m/basalt_config.totals.inkling2mini.json")))

    def test_a_name_without_ascii_letters_or_digits_keeps_its_own(self):
        for name, slug in (("Квен Макс", "квенмакс"), ("千问", "千问"), ("千.问", "千问"), ("千问３", "千问３")):
            self.assertEqual(totals_path_for_model("/m/c.totals.json", name), str(Path(f"/m/c.totals.{slug}.json")))

    def test_a_name_with_both_keeps_the_ascii_ones_only(self):
        self.assertEqual(totals_path_for_model("/m/c.totals.json", "千问 3.8"), str(Path("/m/c.totals.3.8.json")))

    def test_a_name_with_nothing_to_keep_fails(self):
        for name in (" / ", "..", "\U0001f642"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                totals_path_for_model("/m/c.totals.json", name)

    def test_totals_add_saved_ignores_oversized_saved_integers(self):
        live = {"since": 1000, "requests": 5, "written": 30}
        saved = {"since": -(10**400), "requests": 10**400, "written": 2}
        self.assertEqual(
            totals_add_saved(live, saved),
            {"since": 1000, "requests": 5, "written": 32},
        )

    def test_totals_add_saved_ignores_bool_and_non_finite_values(self):
        base = {"since": 1000, "requests": 5, "prompt": 100, "reused": 20, "written": 30,
                "prompt_ms": 10.0, "decode_ms": 20.0}
        saved = {
            "since": float("-inf"),
            "requests": True,
            "prompt": float("nan"),
            "reused": float("inf"),
            "written": False,
            "prompt_ms": 2.5,
            "decode_ms": float("-inf"),
        }
        out = totals_add_saved(dict(base), saved)
        self.assertEqual(out["since"], 1000)
        self.assertEqual(out["requests"], 5)
        self.assertEqual(out["prompt"], 100)
        self.assertEqual(out["reused"], 20)
        self.assertEqual(out["written"], 30)
        self.assertEqual(out["prompt_ms"], 12.5)
        self.assertEqual(out["decode_ms"], 20.0)
        # bool since is ignored; finite earlier since is applied
        self.assertEqual(totals_add_saved({"since": 1000}, {"since": False})["since"], 1000)
        self.assertEqual(totals_add_saved({"since": 1000}, {"since": float("nan")})["since"], 1000)
        self.assertEqual(totals_add_saved({"since": 1000}, {"since": 500})["since"], 500)
        self.assertTrue(all(math.isfinite(v) for v in out.values()))


class OneAndSeveral(unittest.TestCase):
    """One model keeps its counts in c.totals.json, each of several in c.totals.<model>.json. The counts go along when one
    becomes several, or several one: the file is moved, so none is lost and none counts twice."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.one = str(self.dir / "c.totals.json")

    def write(self, name, requests, model=None, pack=None):
        totals_write_file(self.dir / name, {"since": 5, "requests": requests, "cost_input_per_million": 2.5,
                                            **({"model": model} if model else {}), **({"pack": pack} if pack else {})})

    def files(self):
        return {p.name: totals_load_file(p)["requests"] for p in self.dir.iterdir()}

    def start(self, *models, pack=None):
        """What each model's file holds after a start with these models; `pack` is the model file of all of them."""
        got = {}
        for m in models:
            own, said = totals_take_over(self.one, m, len(models) > 1, pack)
            self.assertEqual(own, self.one if len(models) == 1 else totals_path_for_model(self.one, m))
            self.said = " / ".join(text for _, text in said)
            got[m] = totals_load_file(own).get("requests", 0)
        return got

    def test_one_model_becomes_several(self):
        self.write("c.totals.json", 12, "Qwen 4")
        self.assertEqual(self.start("Muse", "Qwen 4"), {"Muse": 0, "Qwen 4": 12})
        self.assertEqual(self.files(), {"c.totals.qwen4.json": 12})
        self.assertEqual(totals_load_file(self.dir / "c.totals.qwen4.json")["cost_input_per_million"], 2.5)

    def test_several_become_one_and_change_places(self):
        self.write("c.totals.qwen4.json", 12, "Qwen 4")
        self.write("c.totals.muse.json", 7)                  # written by 1.3.2, or renamed by hand: the name tells the model
        self.assertEqual(self.start("Muse"), {"Muse": 7})
        self.assertEqual(self.files(), {"c.totals.json": 7, "c.totals.qwen4.json": 12})
        self.write("c.totals.json", 8, "Muse")               # as the server saves it
        self.assertEqual(self.start("Qwen 4"), {"Qwen 4": 12})
        self.assertEqual(self.files(), {"c.totals.json": 12, "c.totals.muse.json": 8})
        self.assertEqual(self.start("Muse", "Qwen 4"), {"Muse": 8, "Qwen 4": 12})

    def test_a_file_that_is_another_models_or_nobodys_stays(self):
        self.write("c.totals.json", 12, "Qwen 4")
        self.assertEqual(self.start("Muse", "Mistral"), {"Muse": 0, "Mistral": 0})
        self.write("c.totals.json", 12)                      # 1.3.2 wrote no name into it
        self.assertEqual(self.start("Muse", "Qwen 4"), {"Muse": 0, "Qwen 4": 0})
        self.assertEqual(self.files(), {"c.totals.json": 12})

    def test_a_model_with_a_file_of_its_own_keeps_it(self):
        """The file was renamed by hand, as the notes of 1.3.2 say, or the older one was left where it was."""
        self.write("c.totals.json", 12, "Qwen 4")
        self.write("c.totals.qwen4.json", 30)
        self.assertEqual(self.start("Muse", "Qwen 4"), {"Muse": 0, "Qwen 4": 30})
        self.assertEqual(self.start("Qwen 4"), {"Qwen 4": 12})
        self.assertEqual(self.files(), {"c.totals.json": 12, "c.totals.qwen4.json": 30})

    def test_one_model_in_the_place_of_another_begins_its_own(self):
        """It went on with the other one's counts and prices under its own name, and kept them when both ran later."""
        self.write("c.totals.json", 1000, "Qwen 4")
        self.assertEqual(self.start("Muse"), {"Muse": 0})
        self.assertEqual((self.said, self.files()), ("c.totals.json held the counts and prices of Qwen 4: they are kept in c.totals.qwen4.json",
                                                     {"c.totals.qwen4.json": 1000}))
        self.write("c.totals.json", 1, "Muse")               # as the server saves it
        self.assertEqual(self.start("Muse", "Qwen 4"), {"Muse": 1, "Qwen 4": 1000})
        self.assertEqual(self.start("Qwen 4"), {"Qwen 4": 1000})
        self.assertEqual(self.said, "Qwen 4: the counts and prices go on from c.totals.qwen4.json")
        self.write("c.totals.json", 1000, "Qwen 4")
        self.assertEqual(self.start("\U0001f642"), {"\U0001f642": 0})     # a name that can name no file of its own

    def test_one_model_with_another_name_goes_on(self):
        """Its counts started at zero and its prices were gone when its `alias` changed, or when the installer gave it one."""
        self.write("c.totals.json", 812, "Muse-Glimmer-1.5-30B", "muse.basalt")
        self.assertEqual(self.start("my-model", pack="Muse.basalt"), {"my-model": 812})
        self.assertEqual(self.files(), {"c.totals.json": 812})
        # another file, or a file that does not say which it was, is another model
        self.assertEqual(self.start("other", pack="qwen4.basalt"), {"other": 0})
        self.assertEqual(self.files(), {"c.totals.museglimmer1.530b.json": 812})
        self.write("c.totals.json", 3, "other")
        self.assertEqual(self.start("third", pack="qwen4.basalt"), {"third": 0})

    def test_two_models_of_one_file_keep_their_own_counts(self):
        self.write("c.totals.fast.json", 12, "Fast", "qwen4.basalt")
        self.write("c.totals.smart.json", 7, "Smart", "qwen4.basalt")
        self.assertEqual(self.start("Fast", pack="qwen4.basalt"), {"Fast": 12})
        self.assertEqual(self.start("Smart", pack="qwen4.basalt"), {"Smart": 7})
        self.assertEqual(self.start("Fast", "Smart", pack="qwen4.basalt"), {"Fast": 12, "Smart": 7})
        self.write("c.totals.json", 5, "Third", "qwen4.basalt")
        self.assertEqual(self.start("Fast", "Fourth", pack="qwen4.basalt"), {"Fast": 12, "Fourth": 0})

    def test_a_file_whose_model_is_not_known_is_gone_on_with(self):
        self.write("c.totals.json", 12)                      # 1.3.2 wrote no name into it
        self.assertEqual(self.start("Muse"), {"Muse": 12})
        self.assertEqual(self.files(), {"c.totals.json": 12})

    def test_a_file_whose_model_can_name_none_goes_aside_too(self):
        self.write("c.totals.json", 12, "\U0001f642")
        self.assertEqual(self.start("\U0001f642"), {"\U0001f642": 12})
        self.assertEqual(self.start("Muse"), {"Muse": 0})
        self.assertEqual(self.files(), {"c.totals.other-2.json": 12})

    def test_two_servers_that_put_the_same_file_aside(self):
        """The second must not take the model's own file, just moved into that place, for the other's."""
        for _ in range(40):
            for p in self.dir.iterdir():
                p.unlink()
            self.write("c.totals.json", 60, "Qwen 4")
            self.write("c.totals.qwen4.json", 40)
            self.write("c.totals.muse.json", 7, "Muse")
            gate, got = threading.Barrier(3), []

            def server():
                gate.wait()
                got.append(self.start("Muse"))
            threads = [threading.Thread(target=server) for _ in range(3)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(20)
            self.assertEqual(got, [{"Muse": 7}] * 3)
            self.assertEqual(self.files(), {"c.totals.json": 7, "c.totals.qwen4.json": 40, "c.totals.qwen4-2.json": 60})

    def test_two_servers_that_start_at_the_same_moment(self):
        for _ in range(40):
            for p in self.dir.iterdir():
                p.unlink()
            self.write("c.totals.json", 8, "Muse")
            self.write("c.totals.qwen4.json", 12, "Qwen 4")
            for models, want in ((["Qwen 4"], {"Qwen 4": 12}), (["Muse", "Qwen 4"], {"Muse": 8, "Qwen 4": 12})):
                gate, got = threading.Barrier(3), []

                def server():
                    gate.wait()
                    got.append(self.start(*models))
                threads = [threading.Thread(target=server) for _ in range(3)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(20)
                self.assertEqual(got, [want] * 3)
                self.assertEqual(sum(self.files().values()), 20)

    def test_a_file_another_program_holds_is_asked_for_again_for_a_second(self):
        self.write("c.totals.json", 12, "Qwen 4")
        with mock.patch.object(totals.os, "rename", side_effect=PermissionError(13, "in use", self.one)) as rename, \
                mock.patch.object(totals.time, "sleep"):
            path, said = totals_take_over(self.one, "Qwen 4", True)
        self.assertGreater(rename.call_count, 5)
        self.assertEqual((path, [kind for kind, _ in said], self.files()), (self.one, ["warning"], {"c.totals.json": 12}))


if __name__ == "__main__":
    unittest.main()
