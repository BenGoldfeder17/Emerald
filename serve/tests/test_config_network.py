"""Paths on another computer in the config: neither Salty's changes nor the config editor take a new one, and nothing looks at it
(a look alone tells that computer who asks, and Windows signs in to it). One the file already names stays. The docs route, open to
every device, builds no path from what it is asked for."""
import builtins
import contextlib
import io
import json
import ntpath
import os
import tempfile
import unittest
import urllib.parse
from pathlib import Path
from unittest import mock

from serve import flag_table
from serve.config import read_config
from serve.config_edit import BY_HAND, NETWORK_KEYS, ConfigEditor, network_path
from serve.config_text import ConfigText
from serve.docs_api import INDEX
from serve.tests import test_private_reads, test_salty_api

HOST = "files.example"
FORMS = (rf"\\{HOST}\share\x", f"//{HOST}/share/x", rf"\/{HOST}/share\x", rf"\\?\UNC\{HOST}\share\x", rf"\\.\UNC\{HOST}\share\x",
         rf"\??\UNC\{HOST}\share\x", f"file://{HOST}/share/x", f"FILE:////{HOST}/share/x", rf" \\{HOST}\share\x")
LOCAL = (r"C:\packs\x", "C:/packs/x", "packs/x", r"packs\x", "../x", "~/x", "/srv/x", r"\srv\x", "Z:/on a mapped drive/x", "x//y", "C://x",
         "files/x", "auto", "off")
SAYS = "set a network path by hand"
TEXT = """{
  "version": 2, // two
  "server": { "port": 8080 },
  "engine": {
    "kv": "fp8"
  },
  "models": [
    { "model": "m.basalt", "alias": "a" }
  ]
}
"""


@contextlib.contextmanager
def looks():
    """The paths on HOST that anything asks the disk for, none of which gets there."""
    seen = []

    def watched(name, real, answer):
        def call(path, *a, **k):
            if HOST in str(path):
                seen.append(f"{name}({path})")
                if answer is None:
                    raise FileNotFoundError(2, "no such file", str(path))
                return answer
            return real(path, *a, **k)
        return call
    places = [(os.path, n, False) for n in ("exists", "lexists", "isfile", "isdir", "islink")]
    places += [(os, n, None) for n in ("stat", "lstat", "listdir", "scandir", "open", "mkdir", "readlink")]
    places += [(builtins, "open", None), (io, "open", None)]
    places += [(ntpath, n, None) for n in ("_getfinalpathname", "_nt_readlink") if hasattr(ntpath, n)]        # Path.resolve on Windows
    with contextlib.ExitStack() as stack:
        for module, name, answer in places:
            stack.enter_context(mock.patch.object(module, name, watched(name, getattr(module, name), answer)))
        yield seen


def entry_with(key: str, path: str, base: str = '"alias": "a"') -> str:
    return TEXT.replace(base, f"{base}, {json.dumps(key)}: {json.dumps(path)}")


class Paths(unittest.TestCase):
    def test_what_is_a_network_path(self):
        for path in FORMS:
            self.assertTrue(network_path(path), path)
        for path in LOCAL:
            self.assertFalse(network_path(path), path)
            self.assertNotIn(ntpath.splitdrive(path)[0][:2], (r"\\", "//"), path)

    def test_every_setting_that_takes_a_path_is_checked(self):
        """A setting with its own `by_hand = false` in data/flags.toml looks like a path or an address and is open to the page."""
        table = flag_table.load()
        marked = {k for section in ("engine", "server") for k, e in table[section].items() if flag_table.facts(e).get("by_hand") is False}
        self.assertEqual(marked - {"port", "web-port", "network-control"}, set(NETWORK_KEYS), "a new path setting belongs into config_edit.NETWORK_KEYS")


class Config(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)
        self.path = self.dir / "basalt_config.json"
        self.write(TEXT)
        (self.dir / "m.basalt").touch()
        self.exe = self.dir / "engine.exe"
        self.exe.touch()
        for name, answer in (("serve.config_edit.flag_refused", False), ("serve.config_check.engine_flags_of", None)):
            patch = mock.patch(name, return_value=answer)
            patch.start()
            self.addCleanup(patch.stop)
        cli = ["--config", str(self.path), "--engine-bin", str(self.exe)]
        self.editor = ConfigEditor(str(self.path), cli, str(self.exe))
        self.tab = ConfigText(self.editor)

    def write(self, text):
        self.path.write_text(text)

    def test_a_change_of_saltys(self):
        for key in NETWORK_KEYS:
            for path in FORMS:
                for target in ("a", *(() if key in ("model", "adapter") else ("engine",))):
                    with self.subTest(key=key, path=path, target=target), looks() as seen:
                        for call in (lambda: self.editor.propose(target, {key: path}, True), lambda: self.editor.propose(target, {key: path}, False),
                                     lambda: self.editor.save(target, {key: path}, self.editor._read()[1]),
                                     lambda: self.tab.preview(target, {key: path}, False, True),
                                     lambda: self.tab.merge(TEXT, TEXT, [], True, (target, {key: path}, False))):
                            with self.assertRaisesRegex(ValueError, f"^{key}: {SAYS} in the file"):
                                call()
                        self.assertEqual(seen, [])
        with looks() as seen, self.assertRaisesRegex(ValueError, SAYS):
            self.editor.propose("new", {"model": FORMS[0], "alias": "n"}, True)
        with looks() as other, self.assertRaisesRegex(ValueError, SAYS):
            self.editor.propose("a", {"adapter": ["one.gguf", FORMS[1]]}, True)
        self.assertEqual((seen, other, self.path.read_text()), ([], [], TEXT))

    def test_an_edited_text(self):
        revision = self.tab.read(None, True)["revision"]
        for key in NETWORK_KEYS:
            for path in FORMS:
                for name, old, line in ((key, '"alias": "a"', 8), ("--" + key.title().replace("-", "_"), '"kv": "fp8"', 5)):
                    text = TEXT.replace('"m.basalt"', json.dumps(path)) if key == "model" and line == 8 else entry_with(name, path, old)
                    with self.subTest(key=key, path=path, line=line), looks() as seen:
                        self.assertEqual([(p["line"], p["message"].partition(" by hand")[0]) for p in self.tab.check(text, True)["problems"]],
                                         [(line, f"{key}: set a network path")])
                        with self.assertRaisesRegex(ValueError, f"^line {line}: {key}: {SAYS} in the file"):
                            self.tab.save(text, revision)
                        self.assertEqual(seen, [])
        self.assertEqual(self.path.read_text(), TEXT)

    def test_an_adapters_file_in_every_shape(self):
        for value in (FORMS[0], {"file": FORMS[0], "scale": 0.5}, ["one.gguf", {"file": FORMS[0]}]):
            text = TEXT.replace('"alias": "a"', f'"alias": "a", "adapter": {json.dumps(value)}')
            with self.subTest(value=value), looks() as seen:
                self.assertRegex(self.tab.check(text, True)["problems"][0]["message"], f"^adapter: {SAYS}")
                self.assertEqual(seen, [])

    def test_a_setting_no_page_changes_is_not_looked_at_either(self):
        self.assertLessEqual({"image-dir", "tokenizer", "totals-file", "vision-exe", "trace-dir"}, BY_HAND)
        for key in sorted(BY_HAND):
            for base in ('"port": 8080', '"kv": "fp8"', '"alias": "a"'):
                with self.subTest(key=key, base=base), looks() as seen:
                    found = self.tab.check(entry_with(key, FORMS[0], base), True)["problems"]
                    self.assertIn(key, [p.get("by_hand") for p in found])
                    self.assertEqual(seen, [])

    def test_a_merge_opens_no_file(self):
        text = entry_with("kv-disk", FORMS[0])
        with looks() as seen:
            self.assertEqual(self.tab.merge(TEXT, text, [], True)["text"], text)
            self.assertEqual(seen, [])

    def test_a_network_path_in_the_file_stays(self):
        """The rest of such a file can be edited, and the path can be used again or go. The file's own model is looked at, as by a start."""
        there, other = FORMS[0], FORMS[1]
        text = entry_with("conversation-cache-dir", there).replace('"alias": "a"', f'"alias": "a", "adapter": [{json.dumps(there)}, "one.gguf"]')
        self.write(text)
        self.editor.cli, self.editor.engine_bin = ["--mock-engine", "--config", str(self.path)], None
        got = self.tab.read(None, True)
        self.assertEqual(self.tab.check(text.replace("8080", "8081"), True)["problems"], [])
        changed = self.editor.propose("engine", {"kv": "int8"}, True)["changes"]
        self.assertEqual(changed, [{"key": "kv", "from": "fp8", "to": "int8"}])
        # one of the adapter's files goes, its scale changes, the folder moves to "engine"
        self.assertEqual(self.editor.propose("a", {"adapter": there}, True)["changes"][0]["to"], there)
        self.assertEqual(self.tab.check(text.replace(f'[{json.dumps(there)}', f'[{{"file": {json.dumps(there)}, "scale": 0.5}}'), True)["problems"], [])
        moved = TEXT.replace('"kv": "fp8"', f'"kv": "fp8", "conversation-cache-dir": {json.dumps(there)}')
        self.assertEqual(self.tab.check(moved, True)["problems"], [])
        # another path, or the same one for another setting, is new
        for new in (text.replace(json.dumps(there), json.dumps(other), 1), text.replace('"alias": "a"', f'"alias": "a", "kv-disk": {json.dumps(there)}')):
            self.assertRegex(self.tab.check(new, True)["problems"][0]["message"], SAYS)
        for changes in ({"conversation-cache-dir": other}, {"kv-disk": there}, {"adapter": [there, other]}):
            with self.assertRaisesRegex(ValueError, SAYS):
                self.editor.propose("a", changes, True)
        self.tab.save(text.replace("8080", "8081"), got["revision"])
        self.editor.save("a", {"conversation-cache-dir": None}, self.editor._read()[1])
        self.assertNotIn("conversation-cache-dir", read_config(str(self.path))["models"][0])

    def test_repairing_a_file_that_names_one(self):
        """The file broke after the start: what the server started with says which paths it had."""
        self.write(entry_with("kv-disk", FORMS[0]))
        self.editor.cli, self.editor.engine_bin = ["--mock-engine", "--config", str(self.path)], None
        self.tab, good = ConfigText(self.editor), self.path.read_text()
        self.write(good.replace('"version": 2,', '"version": 2'))
        self.assertEqual(self.tab.check(good, True)["problems"], [])
        found = self.tab.check(good.replace(json.dumps(FORMS[0]), json.dumps(FORMS[1])), True)["problems"]
        self.assertRegex(found[0]["message"], f"^kv-disk: {SAYS}")

    def test_a_pack_found_beside_a_network_model_is_a_new_path(self):
        """The name alone of a pack in a folder the file already names: what goes into the file is its whole path, and Save in the
        editor would refuse that."""
        self.write(TEXT.replace('"m.basalt"', json.dumps(rf"\\{HOST}\share\m.basalt")))
        pack = rf"\\{HOST}\share\n.basalt"
        with mock.patch.object(ConfigEditor, "packs", return_value=[pack]), self.assertRaisesRegex(ValueError, SAYS):
            self.editor.propose("new", {"model": "n.basalt"}, True)

    def test_paths_on_this_computer_are_taken(self):
        self.editor.cli, self.editor.engine_bin = ["--mock-engine", "--config", str(self.path)], None
        for key in NETWORK_KEYS:
            for path in LOCAL:
                with self.subTest(key=key, path=path):
                    self.assertEqual(self.editor.propose("a", {key: path}, True)["changes"][-1]["to"], path)
                    text = TEXT.replace('"m.basalt"', json.dumps(path)) if key == "model" else entry_with(key, path)
                    self.assertEqual(self.tab.check(text, True)["problems"], [])

    def test_a_server_without_a_file(self):
        editor = ConfigEditor(None, ["--model", str(self.dir / "m.basalt"), "--engine-bin", str(self.exe)])
        for key in ("conversation-cache-dir", "kv-disk", "model"):
            with self.subTest(key=key), looks() as seen, self.assertRaisesRegex(ValueError, f"^{key}: {SAYS} on the command line"):
                editor.propose("m", {key: FORMS[0]}, True)
            self.assertEqual(seen, [])


class Routes(unittest.TestCase):
    post, start = test_salty_api.Changes.post, test_salty_api.Changes.start

    def test_the_routes_refuse_it(self):
        test_salty_api.Changes.setUp(self)
        self.start()
        shared = self.httpd.router.shared
        shared.config_text = ConfigText(shared.config_editor)
        before, mine = self.path.read_text(), self.post("/api/config/read", {})[1]
        folder = {"target": "engine", "changes": {"conversation-cache-dir": FORMS[0], "conversation-cache-disk-mib": 8192}}
        text = mine["text"].replace('"alias": "a"', f'"alias": "a", "kv-disk": {json.dumps(FORMS[1])}')
        self.assertNotEqual(text, mine["text"])
        with looks() as seen:
            for path, body in (("/api/salty/propose", folder), ("/api/salty/save", {**folder, "revision": mine["revision"].partition(".")[0]}),
                               ("/api/salty/propose", {"target": "new", "changes": {"model": FORMS[0]}}), ("/api/config/check", folder),
                               ("/api/config/merge", {"base": mine["text"], "text": mine["text"], **folder}),
                               ("/api/config/save", {"text": text, "revision": mine["revision"]})):
                with self.subTest(path=path):
                    code, got = self.post(path, body)
                    self.assertEqual(code, 400, got)
                    self.assertIn(SAYS, got["error"]["message"])
            code, got = self.post("/api/config/check", {"text": text})
            self.assertEqual((code, len(got["problems"])), (200, 1))
            self.assertIn(SAYS, got["problems"][0]["message"])
            self.assertEqual(self.post("/api/config/merge", {"base": mine["text"], "text": text})[1]["text"], text)
        self.assertEqual((seen, self.path.read_text()), ([], before))


class Docs(test_private_reads.Server):
    """GET /api/docs/read answers every device without a key, and Salty's read_doc passes on what a model wrote."""

    def test_a_page_on_another_computer_is_not_looked_for(self):
        self.start()
        here = str(INDEX.base / "api.md")                                    # a whole path is no page's name either
        for path in (*(f + ".md" for f in FORMS), rf"\\{HOST}@80\dav\x.md", rf"sub/../\\{HOST}\x.md", f"../../{HOST}/x.md", here, "/" + here, "C:api.md"):
            for peer in (None, test_private_reads.PHONE):
                with self.subTest(path=path, peer=peer), looks() as seen:
                    code, text = self.call("GET", "/api/docs/read?path=" + urllib.parse.quote(path), peer=peer)
                    self.assertEqual((code, json.loads(text).get("error", {}).get("message"), seen), (400, "path must be a .md file under docs/", []))
        for path, name in (("api.md", "api.md"), ("./configuration/gpus.md", "configuration/gpus.md"), ("configuration/../api.md", "api.md")):
            with self.subTest(path=path):
                code, text = self.call("GET", "/api/docs/read?path=" + path, peer=test_private_reads.PHONE)
                self.assertEqual((code, json.loads(text)["path"]), (200, name))


if __name__ == "__main__":
    unittest.main()
