# `basalt doctor --report`

`basalt doctor --report` prints a short text about one computer: what it is, how Emerald is set up on it, and what the engine makes of
that. It is meant to be pasted into [Discussions](https://github.com/BenGoldfeder17/Emerald/discussions), so that settings for laptops
with another share of memory can be judged by more than arithmetic.

```sh
bin/basalt doctor --report [--config FILE | MODEL.basalt]
```

On Windows, in Emerald's folder: `.\bin\basalt.exe doctor --report`. Without `--config` or a model file it reads `basalt_config.json` in
Emerald's folder; with a model's file it reports on that model alone using the engine's default settings. It takes about two seconds a model.
No model is loaded, and the server can run or not. The report goes to standard output (a short progress line goes to standard error), and the
exit code is 0 when the arguments are valid. Read it before you paste it.

## What is in it

- Emerald's version and commit, the laptop's maker and model, the GPU's name and its share of the memory, the RAM left for Windows, the page
  file and how far it can grow, the NVIDIA driver.
- One line with what is free at the moment. This and the plans change a little from run to run; the rest is the same each time.
- For each model of the config, at most six:
  - its settings that matter for memory, those under `engine` included: `gpu`, `gpu-mode`, `max-context`, `kv`, `kv-resident`, `max-running`, `kv-pool`,
    `spec`, `embedding-gpu`, `ple-io`, `vision`, `prompt-a16`, `expert-cache`, `mmap-experts`, `resident-experts`,
    `resident-cpu-experts`, `resident-budget-gib`, `vram-reserve-mib`, `ram-reserve-mib`, `conversation-cache-mib`,
    `conversation-cache-disk-mib`, `conversation-cache-disk-queue-mib`, `gpu-wait`, `idle-unload`;
  - the names of the engine's other settings that are on, such as `kv-disk` or `adapter`. They can take memory too, and the plan is asked without them;
  - the engine's plan of a start (`--gpu-plan`): whether it fits, and what of the GPU's memory and the RAM goes to what. GB are 1,024 MB.
    A start that will not work is put down to too little memory or to a setting the engine refuses, which the start itself then names;
  - its last start, from the engine's log: how many experts lay on the GPU, counted as in the plan, where the others have their place, and
    what was free when it was ready. It can be of an older version, or from before the settings were changed.

If programs hold more than 3 GB of the GPU's memory, a running Emerald among them, the plans count what they hold as free, less 1 GB for
Windows, and the text says so. The RAM is counted as it is, so the plan of Mistral 5 is best asked while the server is stopped.

A part that cannot be read is `not known`, and the rest goes on.

## What is never in it

The user's and the computer's name, serial numbers, paths, keys, hosts, addresses, prompts and the titles of conversations. The report does not
search for these and strike them out; it never passes on a text it has read:

- a setting is printed only when its name is in the list above, and its value only as a number or as one of a fixed list of words. Another
  value is `not known`. Another setting of the engine is only named, any other key is left out;
- a plan, a log and an error message give numbers, never their words;
- a model is named only when its file has the name of one the installer offers. Another one is `another model` (or `another model of the kind <arch>` when its architecture is known); its alias is not printed;
- what the firmware and the driver call the hardware is printed when it is a plain name of at most 80 letters, digits and signs, and the names of the
  user and the computer are not in it.
