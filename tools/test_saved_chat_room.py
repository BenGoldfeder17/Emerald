"""Every preset and everything the installer writes can keep the longest chat it allows on disk.

A chat that leaves memory (an unload, a model change, a restart) is written to the SSD, or it is read again from the start:
minutes for a very long one. Two settings can stand in the way, and both failed once at 1M of context:

* the disk budget (`conversation-cache-disk-mib`) holds for every way of writing: it has to hold one whole chat;
* the write queue (`conversation-cache-disk-queue-mib`) is the RAM an image on its way to the disk may take. It has to hold one
  whole chat too, except where the engine writes from the session (`streams_cells`). And it is never smaller than the RAM tier
  (`conversation-cache-mib`): what is parked there goes through the queue.
"""
import json
import os
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = (ROOT / "include/basalt/model/flag_defaults.hpp").read_text(encoding="utf-8")
QUEUE = "conversation-cache-disk-queue-mib"
DISK = "conversation-cache-disk-mib"
RAM = "conversation-cache-mib"

# The engine of each pack (src/models/<name>), the bytes one token of a saved chat takes with each K/V format, and the MiB of
# running state one checkpoint takes. A chat holds one state of its own and six checkpoints (`prompt-cache`).
# Qwen4: what the installer counts for a full chat (3,095 MiB for 262,144 tokens, the draft layer included), 7.0 KB with nvfp4.
# Muse: 13 global layers, K and V, 256 values and their scales; its 39 window layers are the state.
# Mistral 5 and Cascade-3: their GPU memory for one chat of 262,144 tokens.
PACKS = {
    "Qwen4": ("qwen4exp", {"int8": 12380, "nvfp4": 7168}, 64),
    "Muse": ("museglimmer", {"int8": 13 * 2 * 272, "nvfp4": 13 * 2 * 144}, 42),
    "Mistral-5": ("mistral5", {"fp8": 6554}, 201),
    "Nemotron-Labs-Cascade-3": ("nemotronh", {"fp16": 7080}, 48),
}
CHECKPOINTS = 6


def pack_of(entry: dict):
    name = entry["model"].replace("\\", "/").rsplit("/", 1)[-1]
    return next(v for k, v in PACKS.items() if name.startswith(k))


def streams(engine: str) -> bool:
    """Whether this engine writes a chat from its session, a piece at a time (ModelSession::streams_cells)."""
    folder = ROOT / "src/models" / engine
    return any("::streams_cells() const" in p.read_text(encoding="utf-8", errors="replace") or
               "bool streams_cells() const override" in p.read_text(encoding="utf-8", errors="replace")
               for p in folder.rglob("*.[ch]pp"))


def chat_mib(entry: dict) -> int:
    """One saved chat of the entry's whole context: its cells, its states, its tokens (4 bytes each, once a checkpoint)."""
    _, per_token, state = pack_of(entry)
    tokens = entry["max-context"]
    cells = tokens * per_token[entry["kv"]]
    ids = tokens * 4 * (CHECKPOINTS + 2)
    return -(-(cells + ids) // (1 << 20)) + state * (CHECKPOINTS + 1)


def problems(entry: dict, engine: dict) -> list[str]:
    """What keeps this entry's longest chat off the disk, or a chat in RAM; an entry's own setting wins over the engine's."""
    default = int(re.search(r"conversation_cache_disk_queue_mib = (\d+);", DEFAULTS)[1])
    has = {**engine, **entry}
    chat, disk, ram, queue = chat_mib(entry), has[DISK], has[RAM], has.get(QUEUE, default)
    found = []
    if disk < chat:
        found.append(f"a whole chat takes {chat} MiB and the disk budget is {disk}")
    if queue < chat and not streams(pack_of(entry)[0]):
        found.append(f"a whole chat takes {chat} MiB and the write queue holds {queue}")
    if queue < ram:
        found.append(f"{ram} MiB of chats may wait in RAM and the write queue holds {queue}")
    return found


class Presets(unittest.TestCase):
    def test_one_engine_writes_from_the_session(self):
        """When another one learns it, its presets no longer need the queue."""
        self.assertEqual([e for e, _, _ in PACKS.values() if streams(e)], ["qwen4exp"])

    def test_every_preset_keeps_its_longest_chat(self):
        files = sorted(ROOT.glob("basalt_config*.json")) + [ROOT / "installer/basalt_config.shipped.json"]
        self.assertGreaterEqual(len(files), 10)
        for path in files:
            config = json.loads(path.read_text(encoding="utf-8"))
            for entry in config["models"]:
                with self.subTest(preset=path.name, model=entry["alias"]):
                    self.assertEqual(problems(entry, config["engine"]), [])


# What install.ps1 puts together for one model, with the installer's own functions. In: laptops as "share GiB, RAM GiB".
INSTALLER = r"""
. '{root}\installer\common.ps1'; . '{root}\installer\install-lib.ps1'; . '{root}\installer\install-fit.ps1'; . '{root}\installer\install-cache.ps1'
$idle = @{ Minutes = 30 }; $deskDiveItem = $null; $current = $null; $generated = $null; $state = $null; $targets = @(); $Context = ''
foreach ($laptop in @(@(36.5, 26), @(36.5, 48), @(36.5, 90), @(48, 80), @(96, 32), @(64, 64))) {
    $facts = @{ RamBytes = [int64]($laptop[1] * 1GB); Gpus = @(); CacheFreeBytes = $null }
    $script:gpu = @{ Index = 0; MemoryMiB = [int64]($laptop[0] * 1024) }
    foreach ($m in $script:ModelCatalog) { foreach ($length in '262k', '1m') {
        if ($length -eq '1m' -and -not $script:LongContext.ContainsKey($m.Key)) { continue }
        $item = @{ Model = $m; Context = $length; Vision = $false }
        $served = @($item)
        $engine = [ordered]@{ 'conversation-cache-mib' = (Get-CacheMiB); 'conversation-cache-disk-mib' = (Get-DiskFloorGiB) * 1024 }
        if ((Get-Command Get-DiskQueueMiB -ErrorAction SilentlyContinue) -and (Get-DiskQueueMiB) -gt 0) { $engine['conversation-cache-disk-queue-mib'] = Get-DiskQueueMiB }
        Write-Output ('ENTRY ' + (ConvertTo-Json -Compress @{ laptop = "$($laptop[0]) GB for the GPU, $($laptop[1]) GB for Windows"; length = $length; entry = (New-Entry $item $true); engine = $engine }))
    } }
}
"""


@unittest.skipUnless(os.name == "nt", "the installer runs on Windows")
class Installer(unittest.TestCase):
    # The installer gets these sizes in a commit of its own, which takes this decorator away.
    @unittest.expectedFailure
    def test_every_entry_of_the_installer_keeps_its_longest_chat(self):
        powershell = Path(os.environ["SystemRoot"], "System32/WindowsPowerShell/v1.0/powershell.exe")
        p = subprocess.run([str(powershell), "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", INSTALLER.replace("{root}", str(ROOT))],
                           capture_output=True, text=True, timeout=120)
        found = [json.loads(x[6:]) for x in p.stdout.splitlines() if x.startswith("ENTRY ")]
        self.assertEqual(len(found), 6 * (5 + 3), p.stdout + p.stderr)
        wrong = [f"{x['laptop']}, {x['entry']['alias']} at {x['length']}: {w}" for x in found for w in problems(x["entry"], x["engine"])]
        self.assertEqual(wrong, [])
        body = (ROOT / "installer/install.ps1").read_text(encoding="utf-8")
        self.assertTrue(f'$newEngine["{QUEUE}"] = Get-DiskQueueMiB' in body, "install.ps1 does not write the queue")


if __name__ == "__main__":
    unittest.main()
