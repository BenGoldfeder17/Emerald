# `basalt config check`

`basalt config check FILE` reads a `--config` file the way `basalt serve --config FILE` does and names every setting the server would
refuse, without starting the server, loading a model or touching a GPU. It also reads the head of each model file the config names
(never the weights) and refuses settings that model does not take. It uses the server's own reader (`serve/config.py`), so
what it accepts is what the server accepts.

```sh
bin/basalt config check basalt_config.json [--json] [--python PY]
```

The exit code is 0 when the file is fine, 1 when it has errors and 2 when it could not be checked (no Python, no such command line).

Each error is one line on standard error, `FILE: PLACE: MESSAGE`. A note, one line `FILE: note: PLACE: MESSAGE` on standard output, is
no error: it names the settings under `engine` that a model leaves out because it does not take them. With `--json` one object is written to standard output instead:

```json
{
  "file": "/path/basalt_config.json",
  "ok": false,
  "errors": [
    {"path": "server.bogus", "message": "not a server option (engine flags go under \"engine\")"},
    {"path": "engine", "message": "--nonesuch is not an engine flag"},
    {"path": "models[0].model", "message": "the model file does not exist: /path/models/pack.basalt"}
  ],
  "notes": []
}
```

`path` says what the error is about: `server.KEY`, `engine.KEY`, `models[N]` or `models[N].KEY` for a place in the file, `engine` or
`models[N]` for an engine flag this binary does not have, `--FLAG` for a value the option's own parser refused (`--port`), and
`null` for the file as a whole (it cannot be read, it is not JSON, it is not a v2 config).

## What it checks

- The structure: the file reads, it is a v2 config, `server` and `engine` are objects and `models` lists at least one `{"model": FILE}`.
- [Adapter entries](adapters.md): `base` names a model entry with that alias, and nothing in the entry belongs to the engine.
- Every key under `server`, `engine` and in a model entry: a key in the wrong section, a key that is not a server option, a value of the
  wrong kind. Every such error in the file is listed, not only the first.
- The values, as the command-line parser reads them. This runs only when the keys above are all right.
- The engine flags under `engine` and in the model entries against the flags this binary lists (`--list-flags`), and the values of
  those that take one of a fixed list.
- Each model file: it exists, its header is a pack's, its `meta` section matches its checksum, no part is missing or cut short. The
  weights are not read, so a pack whose weights are damaged passes; the installer's `-Verify` reads them.
- Each model entry against the architecture its file names: a setting that architecture does not take, a `kv` it has no format of,
  image input (`vision`) with no encoder in the file. The same settings under `engine` are left out for that model, as a start does,
  and named in a note; a `kv` there that one of the models refuses is an error.
- The model entries against each other. Errors, as the server would not start or would leave a model out: two entries with the same
  `alias`, two files of one name without an `alias` to tell them apart, two names of the same letters and digits (`qwen4` and `Qwen-4`:
  both would keep their lifetime counters in one file, unless `totals-file` is `none`), a name without any letter from a to z or digit, and two
  entries that keep conversations on disk in the same folder (one `conversation-cache-dir` for both, or one file twice without any).
  A note: two aliases that differ only in case and are served because no counters are kept.
- The limits of `max-loaded-models`, `max-queue`, `queue-timeout` and `max-payload-mib`.

What only a start finds out is not checked: that this build holds the engine for a file's architecture, that the port is free, which
GPUs are there, whether the context fits in memory, limits inside a value a model does take (`max-context` past its maximum).
`basalt doctor --config FILE` checks those.
