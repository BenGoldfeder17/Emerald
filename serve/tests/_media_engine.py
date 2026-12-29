"""An engine in this process that reads pictures and videos, for tests of the server's waits and locks. The real ProcessEngine
talks to it as to its child; a reply says what the request held: `r<N>:` for the last `<<N>>` of the prompt, then eight digits
of each picture and video, in order."""
import hashlib
import itertools

import queue
import random
import re
import shlex
import struct
import threading
import time
from pathlib import Path

from serve.engine.media_file import MEDIA_HEAD
from serve.engine.process import ProcessEngine

END = 257                       # <|im_end|> of the ByteTokenizer
pids = itertools.count(1 << 20)


def mark(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:8]


def rows_of(data: bytes) -> bytes:
    """What the encoder writes for a picture or video: its length, then the digits a reply shows, many times."""
    body = mark(data).encode() * 50
    return struct.pack("<I", len(body)) + body


class World:
    """What all engines of a test share, and what they saw go wrong. `picture_s`: an encode's time for each picture; `stops`:
    it looks for a STOP between two pictures; `forgets`: how often a request's named media are asked for again;
    `reply_s`: the time of a reply without slots."""

    def __init__(self, slots=4, picture_s=0.01, stops=True, forgets=0.0, seed=1, reply_s=0.0):
        self.slots, self.picture_s, self.stops, self.forgets, self.random = slots, picture_s, stops, forgets, random.Random(seed)
        self.reply_s, self.pictures = reply_s, 0                # pictures: how many an engine has finished
        self.children, self.faults, self.log = [], [], []       # log: (time, command) of what the main loop began
        self.vision_lock = None                                 # an Owned lock: no command may be sent under it

    def popen(self, *a, **kw):
        self.children.append(Child(self))
        return self.children[-1]

    def engine(self) -> ProcessEngine:
        return ProcessEngine("scripted", ["--max-running", str(self.slots)] if self.slots else [])


class Owned:
    """A lock that knows its holder."""

    def __init__(self):
        self.lock, self.owner = threading.Lock(), None

    def acquire(self, *a, **kw):
        got = self.lock.acquire(*a, **kw)
        if got:
            self.owner = threading.get_ident()
        return got

    def release(self):
        self.owner = None
        self.lock.release()

    def locked(self):
        return self.lock.locked()

    def __enter__(self):
        self.acquire()

    def __exit__(self, *exc):
        self.release()


class Child:
    """subprocess.Popen of the scripted engine: its input is read as it is written, one main loop runs the commands."""

    def __init__(self, world):
        self.world, self.pid, self.code, self.ended = world, next(pids), None, threading.Event()
        self.out, self.commands, self.stop = queue.Queue(), queue.Queue(), threading.Event()
        self.prompts, self.handles, self.media, self.active = {}, itertools.count(1), {}, {}
        self.stdin, self.stdout, self.stderr = self, iter(self.out.get, None), None
        self.answering = None                                   # the command whose answer the control lines still owe
        threading.Thread(target=self.process, daemon=True).start()

    # ---- the process

    def process(self):
        try:
            self.run()
        except OSError:                                         # killed while it read a file that is gone by now
            if self.code is None:
                raise
        finally:
            self.code = 1 if self.code is None else self.code
            self.ended.set()                                    # as of now it holds no file
            self.out.put(None)

    def poll(self):
        return self.code if self.ended.is_set() else None

    def kill(self):
        self.code = 1 if self.code is None else self.code
        self.commands.put("")
    terminate = kill

    def wait(self, timeout=None):
        if not self.ended.wait(timeout):
            raise __import__("subprocess").TimeoutExpired("scripted", timeout)
        return self.code

    def close(self):
        pass

    def flush(self):
        pass

    # ---- the input thread

    def write(self, text):
        if self.code is not None:
            raise OSError("the engine is gone")
        w = self.world
        if w.vision_lock is not None and w.vision_lock.owner == threading.get_ident():
            w.faults.append(f"{text[:20]!r} was sent with the vision lock held")
        if text.startswith("PROMPT "):
            return self.hold(text.partition("\n")[2].encode())
        for line in text.splitlines():
            word = line.split()[0]
            if word == "STOP":
                self.stop.set()
            elif word == "PROMPTI":
                self.hold(bytes(int(t) for t in line.split()[-1].split(",") if int(t) < 256))
            elif word == "PFREE":
                self.prompts.pop(int(line.split()[1]), None)
            elif word not in ("STATS", "BYIELD"):
                if word != "BSTOP" and word != "QUIT":
                    if self.answering is not None:
                        w.faults.append(f"{word} was sent while {self.answering} was not answered")
                    self.answering = word
                if word.startswith("ENC"):
                    self.stop.clear()
                self.commands.put(line)
        return None

    def hold(self, prompt):
        handle = next(self.handles)
        self.prompts[handle] = prompt
        self.say(f"PROMPT {handle} {max(1, len(prompt))}")

    def say(self, *lines):
        if self.code:
            raise OSError("killed: it says nothing any more")
        for line in lines:
            self.out.put(line + "\n")

    def answer(self, *lines):
        """The last lines of a command's answer."""
        self.answering = None
        self.say(*lines)

    # ---- the main loop

    def run(self):
        slots = self.world.slots
        self.say("VIDEO on FFmpeg 9", f"INFO engine=0 text_prompt=1 continuous=1 batch_slots={slots}" if slots else "INFO engine=0", "READY 100000 stop")
        while self.code is None:
            try:
                line = self.commands.get(timeout=0.002 if self.active else 0.05)
            except queue.Empty:
                self.window()
                continue
            if line == "QUIT":
                self.code = 0
            if self.code is not None:
                break
            word = line.split()[0]
            self.world.log.append((time.monotonic(), word))
            getattr(self, "do_" + word.lower(), self.do_vram)(line)

    def window(self):
        for slot, (left, sent) in list(self.active.items()):
            got = [left.pop(0) for _ in range(min(2, len(left)))]
            self.say(f"BT {slot} " + " ".join(map(str, got)))
            self.active[slot][1] = sent = sent + len(got)
            if not left:
                del self.active[slot]
                self.say(f"BDONE {slot} {sent} {'stop' if got[-1] == END else 'length'} 1.0")

    def do_bstop(self, line):
        slot = int(line.split()[1])
        if slot in self.active:
            self.say(f"BDONE {slot} {self.active.pop(slot)[1]} cancel 1.0")

    def do_vram(self, line):
        if self.active and line.startswith("VRAM"):
            return self.answer("ERR VRAM: not while batch slots are decoding")
        return self.answer("VRAM expert_slots=5 vram_free_mib=900")

    def do_pmatch(self, line):
        self.answer(f"PMATCH {line.split()[1]} " + " ".join("0:0" for _ in range(self.world.slots)))

    def rest(self, seconds) -> bool:
        """The time of one step of an encode, after a sign that it moves and a window of the slots; False when it is told to stop."""
        self.say("ENC AT 1 0")
        self.window()
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            if self.code is not None:
                raise OSError("killed")
            if self.world.stops and self.stop.is_set():
                return False
            time.sleep(min(left, 0.005))
        return True

    def do_enc(self, line):
        words, said = shlex.split(line.replace("\\", "/")), []
        for img, part in zip(words[1::2], words[2::2]):
            if not self.rest(self.world.picture_s):
                return self.answer(*said, "ENC ERR stopped")            # what is finished stays
            data = Path(img).read_bytes()
            if data.endswith(b"bad"):
                return self.answer("ENC ERR bad PNG")
            Path(part).write_bytes(rows_of(data))
            self.world.pictures += 1
            said.append("ENC OK 4 2 2 5 fit=64x64")
        return self.answer(*said)

    def do_encv(self, line):
        words = shlex.split(line.replace("\\", "/"))
        if not all(self.rest(self.world.picture_s) for _ in range(5)):
            return self.answer("ENC ERR stopped")
        Path(words[2]).write_bytes(rows_of(Path(words[1]).read_bytes()))
        return self.answer("ENC OK 2 2 1 5 0.5,1.5")

    def reply(self, prompt: bytes, path: str | None):
        """The tokens of a reply; a refusal as text."""
        shown = ""
        if path is not None:
            data, at, media = Path(path).read_bytes(), 0, []
            while at < len(data):
                _, _, rows, _, identity = MEDIA_HEAD.unpack_from(data, at)
                at += MEDIA_HEAD.size
                if rows:
                    known = None if self.world.random.random() < self.world.forgets else self.media.get(identity)
                    media.append(known)
                else:
                    size, = struct.unpack_from("<I", data, at)
                    media.append(data[at + 4:at + 12].decode())
                    if data[at + 4:at + 4 + size] != data[at + 4:at + 12] * 50:
                        self.world.faults.append("a request's file does not hold one picture's rows")
                    self.media[identity] = media[-1]
                    at += 4 + size
            if None in media:
                return "ERR media rows needed " + ",".join(str(i) for i, m in enumerate(media) if m is None)
            shown = "".join(media)
        found = re.findall(rb"<<(\d+)>>", prompt)
        return list(f"r{found[-1].decode() if found else ''}:{shown}.".encode()) + [END]

    def do_bgen(self, line):
        words = line.split()
        slot, most, handle = int(words[1]), int(words[2]), int(words[-1][1:].partition("+")[0])
        if handle not in self.prompts:
            return self.answer("ERR no such prompt")
        tokens = self.reply(self.prompts[handle], words[-2] if words[0] == "BGENI" else None)
        if isinstance(tokens, str):
            return self.answer(tokens)
        if slot in self.active:
            self.world.faults.append(f"slot {slot} was given to two requests")
        tokens = tokens[:most]
        self.say(f"T {tokens[0]}", f"DONE 1 {max(1, len(self.prompts[handle]))} 1.0 0.0 length 0 0 0")
        if len(tokens) > 1:
            self.active[slot] = [tokens[1:], 1]
        return self.answer(f"BADM {slot} {int(len(tokens) > 1)}")
    do_bgeni = do_bgen

    def do_gen(self, line):
        words = line.split()
        ids = [int(t) for t in words[-1].split(",")]
        self.stop.clear()
        tokens = self.reply(bytes(t for t in ids if t < 256), words[-2] if words[0] == "GENI" else None)
        if isinstance(tokens, str):
            return self.answer(tokens)
        sent, finish = 0, "length"
        time.sleep(self.world.reply_s)
        for t in tokens[:int(words[1])]:
            if self.stop.is_set():
                finish = "cancel"
                break
            self.say(f"T {t}")
            sent, finish = sent + 1, "stop" if t == END else "length"
            time.sleep(0.001)
        return self.answer(f"DONE {sent} {len(ids)} 1.0 1.0 {finish} 0 0 0")
    do_geni = do_gen
