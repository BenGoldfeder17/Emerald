"""Checks a --config file without starting the server: every setting the server would refuse, as its message and the place in
the file it is about.

    python -m serve.config_check FILE [--engine-bin BINARY] [--json]

The file is read by the server's own reader (serve/config.py), so what this accepts is what `basalt serve --config` accepts,
apart from what only a start finds out (the port, the GPUs, whether the memory suffices). With --engine-bin the engine flags
under "engine" and in the model entries are checked against the flags that binary lists.

Each model file must exist and be a whole pack: its header, its `meta` section (against its checksum) and the sizes of its
parts are read, never the weights. The architecture it names then decides which settings its entry may have, by the flag
table. Nothing here touches a GPU.

Exit code 0 when the file is fine, 1 when it has errors, 2 when this module was not asked a question it can answer.

--json writes {"file": PATH, "ok": BOOL, "errors": [{"path": "server.port" | null, "message": TEXT}], "notes": [the same]} to
standard output; without it each error is one line `FILE: PATH: MESSAGE` on standard error and each note one line
`FILE: note: PATH: MESSAGE` on standard output. A note is no error: a setting under "engine" that a model leaves out.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
from pathlib import Path

from serve import flag_table
from serve.config import (ENGINE_FLAGS, ModelEntry, build_parser, check_engine_flags, check_engine_values, engine_flags_of,
                          engine_groups, home_model_refusal, limit_problems, load_config_file, model_cache_refusal, model_settings,
                          removed_settings)
from serve.engine.flags import conversation_folder, flag_value
from serve.engine.modelfile import ModelFile, cache_dir, vision_refusal, with_conversation_dir
from serve.models.kv_formats import KV_FORMATS
from serve.totals import totals_path_for_model, totals_path_of

# a message that starts with the setting it is about: server.port, engine.kv, models[1].gpu, models[0]
# or an option the command-line parser refused: argument --port: invalid int value: 'abc'
WHERE = re.compile(r"((?:server|engine|models\[\d+\])(?:\.[^\s:]+)?): |argument (--[\w-]+): ")


def read_pack(path: str) -> tuple[ModelFile, dict]:
    """The pack at `path` and its metadata, from its header and its `meta` section alone; ValueError says what is wrong."""
    if not os.path.isfile(path):
        raise ValueError(f"the model file does not exist: {path}")
    try:
        with open(path, "rb") as f:
            head = f.read(4096)
        if head.startswith(b"BASALTMF") and not any(head[8:]):
            raise ValueError(f"{path}: its header is empty: a placeholder or an unfinished download, not a model")
        pack = ModelFile(path)
        if "meta" not in pack.sections:
            raise ValueError(f"{path}: no meta section, not a model this engine can load")
        if not pack.verify("meta"):
            raise ValueError(f"{path}: its meta section does not match its checksum: the file is damaged or incomplete")
        meta = json.loads(pack.read("meta"))
    except OSError as e:
        raise ValueError(f"{path}: cannot read: {e.strerror or e}") from None
    except (struct.error, UnicodeDecodeError, json.JSONDecodeError):
        raise ValueError(f"{path}: not a .basalt model file") from None
    arch = (meta.get("gguf_kv") or {}).get("general.architecture") if isinstance(meta, dict) else None
    if not isinstance(arch, str) or not arch:
        raise ValueError(f"{path}: its metadata names no architecture")
    return pack, meta


def takes_flag(arch: str, key: str) -> bool:
    """Whether models of this architecture take the engine flag, by the flag table; a key that is no engine flag is another
    check's to name."""
    facts = flag_table.facts(ENGINE_FLAGS.get(key, {}))
    return arch in facts["models"] if "models" in facts else arch not in facts.get("except", ())


def entry_problems(i: int, entry: ModelEntry) -> tuple[list[str], list[str]]:
    """(errors, notes) of one model entry against the pack it names."""
    where, errors, notes = f"models[{i}]", [], []
    own, shared = engine_groups(entry.own_words), engine_groups(entry.shared_words)
    kv = flag_value(entry.shared_words + entry.own_words, "--kv")
    kv_at = f"{where}.kv" if flag_value(entry.own_words, "--kv") is not None else "engine.kv"
    try:
        pack, meta = read_pack(entry.path)
    except ValueError as e:
        errors.append(f"{where}.model: {e}")
        every = list(dict.fromkeys(v for formats in KV_FORMATS.values() for v in formats))
        if kv is not None and kv not in every:              # wrong whatever the model is
            errors.append(f"{kv_at}: {kv!r} is no model's KV format ({', '.join(every)})")
        return errors, notes
    arch = meta["gguf_kv"]["general.architecture"]
    name = f"{meta.get('name') or Path(entry.path).name} ({arch})"
    for flag in dict.fromkeys(g[0][2:] for g in own):
        if not takes_flag(arch, flag):
            takers = flag_table.facts(ENGINE_FLAGS[flag]).get("models")
            errors.append(f"{where}.{flag}: {name} does not take this setting, which stops its start"
                          + (f" (taken by {', '.join(takers)})" if takers else ""))
    left_out = [f for f in dict.fromkeys(g[0][2:] for g in shared) if not takes_flag(arch, f)]
    if left_out:
        notes.append(f"{where}: {name} does not take {', '.join('engine.' + f for f in left_out)}: left out for this model")
    formats = KV_FORMATS.get(arch, ())
    if kv is not None and formats and kv not in formats:    # a family without the flag was named above
        errors.append(f"{kv_at}: {kv!r} is not a KV format of {name}: {', '.join(formats)}")
    vision = flag_value(entry.argv, "--vision")
    why = vision_refusal(pack, meta, vision) if vision and vision != "off" else None
    if why:
        errors.append(f"{where}.vision: {why}")
    return errors, notes


class CounterFiles:
    """The rule of the lifetime counters' files (server.py, register): with several models each has one, named by the letters and digits
    of the model's name. A name without any, or with those of an earlier model's, leaves its model out. `path`: the config's own
    file (totals_path_of), None when no counters are kept or one model is served."""

    def __init__(self, path: str | None):
        self.path, self.first = path, {}                    # {file: (entry, whether its name is an alias)}

    def problem(self, i: int, name: str, aliased: bool) -> str | None:
        if self.path is None:
            return None
        try:
            where = totals_path_for_model(self.path, name)
        except ValueError as e:
            return None if aliased else f"{e}: give it an alias with some, or set server.totals-file to \"none\""     # (as below)
        j, other = self.first.setdefault(where, (i, aliased))
        if j == i or aliased and other:                     # name_problems has two aliases
            return None
        return self.clash(name, j)

    @staticmethod
    def clash(name: str, j: int) -> str:
        return (f"{name!r} has the letters and digits of the name of models[{j}], so both would keep their lifetime counters in one file: "
                "rename one of them, or set server.totals-file to \"none\"")


def pack_clashes(models: list[ModelEntry], counters: str | None = None) -> list[str]:
    """What the files tell of the server's rules for the entries together: two models of one name without an alias to tell them apart,
    two names that give one counters' file (`counters`: CounterFiles.path), and two entries of one file whose conversations would go to its
    one default folder. The start leaves the later entry out."""
    out: list[str] = []
    files = CounterFiles(counters)
    names: dict[str, tuple[int, bool]] = {}
    folders: dict[str, int] = {}
    for i, entry in ((m.index, m) for m in models):
        try:
            pack, meta = read_pack(entry.path)
        except ValueError:                                  # entry_problems says why
            continue
        alias = flag_value(entry.argv, "--alias")
        name = alias or meta.get("name") or "basalt"
        j, aliased = names.setdefault(name, (i, bool(alias)))
        if j != i and not (alias and aliased):              # name_problems has two aliases that are the same
            out.append(f"models[{i}]: its name is {name!r}, as that of models[{j}]: give each its own \"alias\"")
        elif why := files.problem(i, name, bool(alias)):
            out.append(f"models[{i}]: {why}")
        words = entry.shared_words + entry.own_words
        where = conversation_folder(with_conversation_dir(words, cache_dir(pack)))
        if where and not flag_value(words, "--conversation-cache-dir") and (j := folders.setdefault(where, i)) != i:
            out.append(f"models[{i}]: the same model file as models[{j}], so both would keep their conversations in one folder: give "
                       "one of them a conversation-cache-dir")
    return out


def _pack_problems(models: list[ModelEntry], counters: str | None = None) -> tuple[list[dict], list[dict]]:
    errors, notes = pack_clashes(models, counters), []
    for i, entry in ((m.index, m) for m in models):
        if Path(entry.path).name == "?":                    # an entry that names no file: `problems` says so
            continue
        found = entry_problems(i, entry)
        errors += found[0]
        notes += found[1]
    return placed(errors), placed(notes)


def pack_problems(path: str) -> tuple[list[dict], list[dict]]:
    """(errors, notes) of the model files a config file names and of the settings their architectures decide; nothing for a
    config whose structure cannot be read (`problems` says why)."""
    _, _, models, counters = _problems_and_models(path)
    return _pack_problems(models, counters)


def changed_entry_problems(path: str, text: str, old: str) -> list[dict]:
    """What the packs say against the model entries that `text`, a config that `problems` has nothing against, sets otherwise than
    `old`: each {"path", "message"}. Reading a pack's meta takes 0.1 s, so an entry that did not change is not looked at."""
    def entries(t: str) -> list[tuple]:
        try:
            return [((m.path, m.argv, m.shared_words, m.own_words), m) for m in load_config_file(path, raising_parser(), [], t).models]
        except ValueError:
            return []
    before = [words for words, _ in entries(old)]
    return placed([e for words, m in entries(text) if words not in before for e in entry_problems(m.index, m)[0]])


def placed(messages: list[str]) -> list[dict]:
    """Each distinct message as {"path", "message"}: the place it starts with, taken off it."""
    out = []
    for text in dict.fromkeys(messages):
        m = WHERE.match(text)
        out.append({"path": (m[1] or m[2]) if m else None, "message": text[m.end():] if m else text})
    return out


def check_choice(group: list[str], where: str) -> None:
    """ValueError for an engine flag of fixed values given another one; `group` is one [flag, value, ...]."""
    facts = flag_table.facts(ENGINE_FLAGS.get(group[0][2:], {})) if group else {}
    if facts.get("type") == "choice" and len(group) == 2 and group[1] not in facts["choices"]:
        raise ValueError(f"{where}: {group[0]} takes {', '.join(facts['choices'])}, not {group[1]!r}")


def counters_file(settings) -> str | None:
    """CounterFiles.path of a start with these settings (None also for a path that names no file: limit_problems says so)."""
    path = totals_path_of(settings[0][0].totals_file, settings[0][0].config) if len(settings) > 1 else None
    return path if path and Path(path).name else None


def name_problems(settings) -> tuple[list[str], list[str]]:
    """(errors, notes) of the models' aliases: one alias for two models stops the start, and two that give one counters' file
    (CounterFiles) leave the later model out. Two that differ only in case are served where no counters are kept, but a request that
    spells neither exactly reaches neither (startup.pick_named)."""
    errors, notes = [], []
    first: dict[str, int] = {}
    folded: dict[str, int] = {}
    counters = counters_file(settings)
    files: dict[str, int] = {}
    aliases = {m.entry_index: m.alias for m, *_ in settings}
    for i, alias in aliases.items():
        if not alias:
            continue
        if (j := first.setdefault(alias, i)) != i:
            errors.append(f"models[{i}].alias: {alias!r} is the alias of models[{j}] too")
            continue
        if counters is not None:
            try:
                j = files.setdefault(totals_path_for_model(counters, alias), i)
            except ValueError as e:
                errors.append(f"models[{i}].alias: {e}: give it one with some, or set server.totals-file to \"none\"")
                continue
            if j != i:
                errors.append(f"models[{i}].alias: {CounterFiles.clash(alias, j)}")
                continue
        if (j := folded.setdefault(alias.casefold(), i)) != i:
            notes.append(f"models[{i}].alias: {alias!r} and {aliases[j]!r} (models[{j}]) differ only in case: a request has to spell "
                         "the one it wants exactly")
    return errors, notes


def folder_problems(models: list[ModelEntry]) -> list[str]:
    """One folder that two models would keep their conversations in, which stops the start (server.check_models)."""
    out, first = [], {}
    for i, entry in ((m.index, m) for m in models):
        where = conversation_folder(entry.shared_words + entry.own_words)
        if not where:
            continue
        j = first.setdefault(where, i)                      # as it is spelled: so the server compares them
        if j == i:
            continue
        if flag_value(entry.own_words, "--conversation-cache-dir") is None:
            out.append(f"engine.conversation-cache-dir: {where!r} is shared by models[{j}] and models[{i}] (give each model its own "
                       "folder, or leave the setting out: each model file then has one of its own)")
        else:
            out.append(f"models[{i}].conversation-cache-dir: {where!r} is the conversation-cache-dir of models[{j}] too")
    return out


def raising_parser() -> argparse.ArgumentParser:
    """The server's parser, whose own exit on a bad value is a ValueError with the message."""
    ap = build_parser()

    def error(message: str) -> None:
        raise ValueError(message)
    ap.error = error                        # type: ignore[method-assign]
    return ap


def _problems_and_models(path: str, engine_bin: str | None = None,
                         text: str | None = None) -> tuple[list[dict], list[dict], list[ModelEntry], str | None]:
    """(errors, notes, model entries, CounterFiles.path) of the settings of the config file at `path`. `text` stands for what
    the file holds."""
    messages: list[str] = []
    notes: list[str] = []
    models: list[ModelEntry] = []
    counters: str | None = None
    ap = raising_parser()
    try:
        cfg = load_config_file(path, ap, messages, text)
        models = cfg.models
        if not messages:
            try:
                settings = model_settings(ap, ["--config", path], text=text)  # the values, as the command-line parser reads them
                why = home_model_refusal(settings)
                if why:
                    messages.append(why)
                messages += [f"server.{option}: {why}" for option, why in limit_problems(settings[0][0])]
                of_names, notes = name_problems(settings)
                messages += of_names
                if why := model_cache_refusal(settings[0][0], len(settings)):
                    messages.append(f"server.model-cache-mib: {why}")
                counters = counters_file(settings)
            except ValueError as e:
                messages.append(str(e))
        messages += folder_problems(cfg.models)
        notes += removed_settings(path, text)
        known = engine_flags_of(engine_bin) if engine_bin else None
        # the "engine" flags are the same in every entry: say each unknown one once
        shared = list(dict.fromkeys(tuple(g) for entry in cfg.models for g in engine_groups(entry.shared_words)))
        own = [(f"models[{entry.index}]", g) for entry in cfg.models for g in engine_groups(entry.own_words)]
        for where, group in [("engine", list(g)) for g in shared] + own:
            try:
                check_engine_flags(group, known, where)
                check_engine_values(group, where)
                check_choice(group, where)
            except ValueError as e:
                messages.append(str(e))
    except ValueError as e:
        messages.append(str(e))
    return placed(messages), placed(notes), models, counters


def problems(path: str, engine_bin: str | None = None, text: str | None = None) -> list[dict]:
    """The errors in the settings of the config file at `path`, each {"path", "message"}; empty when they are fine. `text`
    stands for what the file holds. The model files are `pack_problems`' to read."""
    return _problems_and_models(path, engine_bin, text)[0]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m serve.config_check", description=__doc__.split("\n")[0])
    ap.add_argument("file")
    ap.add_argument("--engine-bin")
    ap.add_argument("--json", action="store_true")
    try:
        a = ap.parse_args(argv)
    except SystemExit:
        return 2
    if hasattr(sys.stdout, "reconfigure"):          # a path outside the console's code page must not end the check
        sys.stdout.reconfigure(errors="backslashreplace")
    errors, notes, models, counters = _problems_and_models(a.file, a.engine_bin)
    of_packs, pack_notes = _pack_problems(models, counters)
    errors, notes = errors + of_packs, notes + pack_notes
    if a.json:
        print(json.dumps({"file": a.file, "ok": not errors, "errors": errors, "notes": notes}, indent=2))
    else:
        for n in notes:
            print(f"{a.file}: note: {n['path'] + ': ' if n['path'] else ''}{n['message']}", flush=True)
        for e in errors:
            print(f"{a.file}: {e['path'] + ': ' if e['path'] else ''}{e['message']}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
