# Known issues in Emerald 1.3.0

What we know does not work, or not well, in version 1.3.0 of @@RELEASE_DATE@@. Most of it was found by our own tests and reviews; entries that were only read in the code say so.
Each entry leaves this list when a release fixes it. The same list is on the [website](https://bengoldfeder17.github.io/Emerald/known-issues/).
Something is missing? [Report a problem](https://github.com/BenGoldfeder17/Emerald/issues), or ask in [Discussions](https://github.com/BenGoldfeder17/Emerald/discussions).

## Fixed next
Faults with a clear next step.

### <a id="memory-limit"></a>Emerald can still stop when Windows runs out of RAM plus page file
- **Affects:** all models, most on laptops with a small or switched-off page file
- **What happens:** Windows counts GPU memory against RAM plus page file. When both are used up it refuses new memory, even while RAM still looks free. A model may then not load. A refusal while Emerald saves a conversation or reads a picture no longer stops it, but one in the reply's own work still ends the engine, which is then started again. We tested this with simulated refusals only.
- **Until then:** let Windows manage the size of the page file and keep space free on that drive (it was 52 GB on our laptop). The installer warns when the page file is too small.

### <a id="cascade3-booleans"></a>Cascade-3 sends yes and no to a tool as text
- **Affects:** Cascade-3 with tools that have a true-or-false parameter
- **What happens:** the model writes `True` and `False`, and the server passes them on as the texts `"True"` and `"False"` instead of `true` and `false`. A program that checks the arguments can refuse the call.
- **Until then:** let your tool accept these two texts, or use another model.

### <a id="old-picture"></a>An unreadable video or document earlier in a chat makes every later message fail
- **Affects:** chats that hold a video or a PDF as a link or a file path; also chats with pictures that go on with a text-only model
- **What happens:** an old picture that can no longer be read is now left out with a note. For videos and documents the server still refuses every new message (read in the code). A model without image input refuses every message of a chat that holds a picture.
- **Until then:** remove the video, document or picture from the conversation, or start a new chat.

### <a id="qwen38-27b-conversations"></a>Qwen3.8-27B reads a very long conversation again when it had to leave GPU memory
- **Affects:** Qwen3.8-27B with conversations of more than about 115,000 tokens
- **What happens:** a conversation of that size is too large for the queue that writes to the disk, so it is dropped when another one needs its place. The next question reads all of it again: 241 seconds for 246,000 tokens.
- **Until then:** keep one long conversation at a time with this model, or use Qwen4 for them.

### <a id="mtp-drafter"></a>Qwen4 with `"drafter": "mtp"` is slow on new text at the installed settings
- **Affects:** Qwen4, only if you set `drafter` to `mtp` by hand
- **What happens:** with `"spec": 64`, which the installer writes, this drafter's proposals are not used. New text ran at 71 to 72 tokens a second, against 187 to 189 with `"spec": 32`. Version 1.2.0 does the same.
- **Until then:** set `"spec": 32` beside `"drafter": "mtp"`, or leave `drafter` out.

## Limits for now
How this version works. Some of it will get better, some comes with the model or the laptop.

### <a id="lid"></a>Closing the lid or putting the laptop to sleep with a model loaded interrupts Emerald
- **Affects:** all models
- **What happens:** when the display goes off, the NVIDIA driver moves the model out of GPU memory. Emerald keeps the display on while a model is loaded, but cannot do that when you close the lid. The first request afterwards took 16 to 43 seconds. In a week of November, before Emerald kept the display on, 5 of 55 display switch-offs on our laptop ended in a freeze or a blue screen; none of the five came from closing the lid. Qwen4 now holds up to 10.7 GiB more GPU memory; whether that changes anything here was not tested.
- **Until then:** click Stop Emerald before you close the lid or put the laptop to sleep. In a new configuration a model that was idle for 30 minutes is unloaded already.

### <a id="screen-stays-on"></a>The screen stays on while a model is loaded
- **Affects:** all models, also on battery
- **What happens:** with the screen off, the driver moves GPU memory away and a running engine stalls, so Emerald asks Windows to keep the screen on. A new configuration unloads the model after 30 minutes without a request, so that the screen can turn off; that it then does was not tested. The next request loads the model again: with Muse the first word then took 7 to 10 seconds, and Qwen4 needed 15.7 seconds to load.
- **Until then:** to change the time, open Terminal in the Emerald folder, run `powershell -ExecutionPolicy Bypass -File installer\install.ps1 -SkipModel -IdleMinutes 30` with your number of minutes (0 keeps the model loaded), then stop and start Emerald.

### <a id="qwen4-document-reread"></a>Qwen4 sometimes reads a document again when a new chat asks about it
- **Affects:** both Qwen4 models
- **What happens:** a new chat about the same document normally goes on from a point near its end. Two things prevent that: a first question after the document of more than about 2,000 tokens (about 240 when the whole message has fewer than 8,192), and pictures in the last part of the message. A message of fewer than 2,048 tokens is always read again, which takes less than half a second.
- **Until then:** ask the short questions first, or ask in the same chat.

### <a id="qwen4-free-memory"></a>Qwen4 fills GPU memory that nobody else uses
- **Affects:** both Qwen4 models beside games and other programs that use the GPU
- **What happens:** while GPU memory is free, Qwen4 keeps its lookup table there and reads new text faster. `nvidia-smi` shows up to 10.7 GiB more in use, and Windows' page file can grow by as much. Another program finds 2 to 3 GiB free at first. When it takes memory, the table makes more room within a second and stays away for at least five minutes. What a program takes at once beyond the free part goes to slower memory first.
- **Until then:** `"ple-io": "direct"` in the model's entry keeps the table on the SSD, as in 1.2.0.

### <a id="mistral5-new-text"></a>Mistral 5 needs some seconds before it answers new text
- **Affects:** Mistral 5 on 64 GB laptops
- **What happens:** the first word comes after about @@M5_FIRST_620@@ seconds for 600 to 1,000 tokens, @@M5_FIRST_2000@@ for 2,000, @@M5_FIRST_8400@@ for 9,000 and @@M5_FIRST_57000@@ for 57,000, because about half of the model is read from RAM and the SSD. Another question about the same document in a new chat takes @@M5_SECOND@@ seconds when it is short (under 64 tokens), and about 3 when it is longer.
- **Until then:** ask further questions in the same chat. For prompts that change often, use another model.

### <a id="mistral5-pictures"></a>Mistral 5 needs some seconds for each picture
- **Affects:** Mistral 5 with image input or DeskDive
- **What happens:** a new picture of 1,024 x 640 takes @@M5_PICTURE_SMALL@@ seconds to the first word, one of 1,920 x 1,200 takes @@M5_PICTURE_LARGE@@. The first request after a start, with a long system prompt and a picture, takes @@M5_PICTURE_FIRST@@.
- **Until then:** use Qwen4 for pictures and for DeskDive (`-DeskDiveModel qwen4`).

### <a id="mistral5-pauses"></a>Mistral 5: running replies slow down while another prompt is read
- **Affects:** Mistral 5 with several requests at once
- **What happens:** while a prompt is read, the other replies write at a tenth to a third of their speed, with pauses of up to about a second. In a test with 62,000 tokens and two replies, the prompt's own answer began after 44 seconds instead of 29 alone. A new short request waits until a part of up to 32,768 tokens is read, about 20 seconds.
- **Until then:** send long prompts when nothing else is running, or use Qwen4 for several requests at once.

### <a id="mistral5-repeat"></a>Mistral 5 can word an answer differently when it has read part of the prompt before
- **Affects:** Mistral 5 at temperature 0
- **What happens:** the engine keeps what it has read and goes on from there. The rest is then calculated in other pieces than in one read of the whole, and rounds differently. So the answer can differ when the start of the prompt (a document or a long system prompt) was read before for another request, or when a chat goes on after a restart.
- **Until then:** for questions about a document, set `"prompt-cache-tail": 0` in the model's entry; each new question then reads the document again. `"prompt-cache": 0` covers chats and system prompts too, but every turn then waits for the whole chat: 14 seconds instead of 3 in our test with 1,800 tokens.

### <a id="mistral5-cpu"></a>Mistral 5 leaves little memory free
- **Affects:** Mistral 5 on 64 GB laptops
- **What happens:** free Windows memory fell to a little over 5 GiB in our tests, and another large program can make a request wait. While it writes, Mistral 5 uses about @@M5_CORES@@ CPU cores; the other models use less than one.
- **Until then:** close large programs first, and leave image input off if you do not need it.

### <a id="cascade3-edits"></a>Cascade-3 does not always return an edited file exactly
- **Affects:** Cascade-3, most of all with thinking off
- **What happens:** asked for three one-line edits in each of two files with thinking off, it changed one line too many in the first, and in the second made one of the three edits and changed a comment. This is the model itself: NVIDIA's original goes wrong at the same places. With thinking on it made all requested edits in four test tasks, but in two of them it also changed a comment or a help text.
- **Until then:** leave thinking on for edits and compare the result with the original, or edit files with another model.

### <a id="cascade3-tools"></a>Cascade-3 thinks before it uses a tool, even when you turn thinking off
- **Affects:** Cascade-3 with requests that offer tools
- **What happens:** without thinking this model makes up the tool's result: it left out the call in 27 of 47 test requests that needed one, with thinking in 2. So the server keeps thinking on, which takes about 60 more tokens. With `max_tokens` below 128 a short ready-made thought takes its place; it then called a tool that was not needed in 4 of 67 requests, with its own thinking in 1.
- **Until then:** leave 128 tokens or more in `max_tokens`. A call that does not fit gives an empty reply whose `finish_reason` is `length`.

### <a id="cascade3-copy"></a>Requests slow each other down while one copies a file
- **Affects:** Cascade-3 and Qwen4 with several requests at once
- **What happens:** the requests share the GPU. With Cascade-3, three replies ran at 33 to 35 tokens a second each instead of 44 to 46 while a fourth request returned a file. Replies that are done before the file finish sooner than in 1.2.0; longer ones finish at the same time, and the file takes about twice as long (16 seconds instead of 7.5 for 2,309 tokens). With Qwen4 the file took 10.5 to 11.3 seconds instead of 7.1 to 7.5.
- **Until then:** send the request for the file alone when it has to be quick.

### <a id="muse-long-reads"></a>Muse needs minutes to read very long documents
- **Affects:** Muse, above all with 1M context
- **What happens:** a first read of 66,000 tokens takes 27 seconds and one of 190,000 takes 112, or 138 with the 1M setup, which reads more precisely. @@MUSE_900K@@ A follow-up in the same conversation starts after less than a second at 190,000 tokens.
- **Until then:** use Qwen4 for very long documents: 949,417 tokens in 204 seconds, measured with 1.2.0.

### <a id="muse-off"></a>Muse without thinking is weaker on problems with several steps
- **Affects:** Muse with thinking turned off in the request
- **What happens:** "off" now really is off. Short questions and tool calls came out as well as before. When the answer may hold only the result, it had 9 of 16 word problems right without thinking, and all 16 with `reasoning_effort` `low`, which is also what the installer sets for requests that do not name a level.
- **Until then:** ask for `low` or more when a task needs several steps, or let the answer show the steps.

### <a id="qwen38-27b"></a>Qwen3.8-27B needs a large GPU share
- **Affects:** Qwen3.8-27B on laptops that give the GPU less than 34.5 GB
- **What happens:** the whole model has to fit in GPU memory. From a share of 30 GB the installer sets 131,072 tokens of context, from 34.5 GB 262,144. With less it does not start, and the installer says so before the download. DeskDive and video were not tested with this model.
- **Until then:** give the GPU a larger share in the BIOS or the NVIDIA Control Panel, or take Qwen4.

### <a id="one-model"></a>With several models installed, one is loaded at a time
- **Affects:** servers with more than one model
- **What happens:** a request for another model waits @@SWAP@@ seconds for the change, and for replies that still run. Up to eight later requests for the loaded model go first in the first 15 seconds of that wait, if it has just given short replies; one that turns out long is finished all the same. Conversations shorter than 2,048 tokens are read again after a change.
- **Until then:** make the model you use most the home model (`-HomeModel qwen4`) and send requests for one model together.

### <a id="port-8080"></a>If another program takes Emerald's port after the installation, Emerald does not start
- **Affects:** computers where another program uses the port in `basalt_config.json`
- **What happens:** the Start Emerald window names the program and says what to do. Emerald does not move to another port by itself.
- **Until then:** close that program, or change `"port"` under `"server"` in `basalt_config.json`. The installer keeps the change.

### <a id="video"></a>Video input is a separate download, and upright phone clips arrive on their side
- **Affects:** both Qwen4 models, Muse and Qwen3.8-27B
- **What happens:** the installer fetches FFmpeg (57 MB) only when you ask for it with `-WithVideo` or in the advanced settings. The rotation that a phone writes into a clip is not read. We tested MP4 clips of up to 60 seconds.
- **Until then:** turn a clip before you send it, or send single frames as pictures.

### <a id="benchmark"></a>No community benchmark row for Mistral 5 on a 64 GB laptop
- **Affects:** `basalt-bench --community` with Mistral 5
- **What happens:** a row needs the whole model in memory, so that rows can be compared. On a 64 GB laptop part of Mistral 5 stays on the SSD, so the benchmark stops after loading and prints the command that works instead.
- **Until then:** run that command and post its table with your hardware in a [Benchmarks discussion](https://github.com/BenGoldfeder17/Emerald/discussions/categories/benchmarks).

### <a id="second-gpu"></a>Only the N1X's own GPU is supported
- **Affects:** computers with a second NVIDIA GPU
- **What happens:** a separate RTX card cannot run Emerald. The installer looks for the N1X's own GPU and writes its number into the configuration. We had no computer with two GPUs to try this on.
- **Until then:** if it picked the wrong one, set `gpu` in each model's entry to the number `nvidia-smi` shows for the N1X.

### <a id="english-only"></a>The installer is in English only
- **Affects:** people who do not read English
- **What happens:** its questions and messages are in English. Yes and no can also be typed in several other languages. It was not tried on Windows in another language.
- **Until then:** answer with y or n, or give everything on the command line with `-NonInteractive`.

## Not tested yet
It may work. We have not seen it.

### <a id="deskdive"></a>DeskDive controlling a desktop
- **Affects:** DeskDive with every model
- **What happens:** its self-check and its connection to Emerald were tested, but no click or keystroke. What each mode asks you to confirm was read in its source; in the mode `standard` it does not ask before a click aimed by position on the screen.@@DESKDIVE_RESULT@@
- **Until then:** keep the mode the installer sets (`step_confirm`: every action waits for you), and try it first where nothing important is open. Esc twice stops it.

### <a id="long-contexts"></a>Very long conversations on Cascade-3 and Mistral 5, and two near 1M tokens at once
- **Affects:** Cascade-3 beyond @@LONG_CASCADE3@@ tokens, Mistral 5 beyond @@LONG_MISTRAL5@@, two conversations near 1M on Qwen4 or Muse
- **What happens:** both models are set up for 262,144 tokens. @@LONG_TWO_1M@@
- **Until then:** for very long documents use Qwen4 with `-Context 1m`, one at a time.

### <a id="other-laptops"></a>Laptops other than our test laptop
- **Affects:** N1X laptops with 32, 96 or 128 GB, and other GPU shares
- **What happens:** all figures of 1.3.0 come from one HP OmniBook X 14 with 64 GB. Smaller GPU shares, down to 12 GB, were only imitated on it. From a share of 48 GB, or 40 GB of RAM beside it, the installer sets more conversations at once and larger caches; these numbers were worked out, not tried.@@OTHER_LAPTOPS_RESULT@@
- **Until then:** if a model does not start or Windows runs short of RAM, lower `max-running` or `conversation-cache-mib` in `basalt_config.json`; the installer keeps your changes. Your [benchmark run](https://github.com/BenGoldfeder17/Emerald/discussions/categories/benchmarks) helps.

### <a id="company-networks"></a>Installing on a company network
- **Affects:** networks with a proxy that needs a sign-in, or that replace website certificates with their own
- **What happens:** the installer now signs in to a proxy and uses the certificates installed in Windows. Both were tested with a stand-in on our laptop, not on a real company network. A proxy that is reached by `https://` or `socks://`, or that accepts only Digest sign-in, is not supported.
- **Until then:** if it fails, install over another network, or follow "set it up by hand" in the README and pass your downloaded models with `-Source`.

### <a id="unsigned"></a>Computers that block unsigned programs
- **Affects:** Smart App Control, company application control and Group Policy
- **What happens:** Emerald's programs and scripts are not code-signed. "More info", then "Run anyway" works where Windows only warns. Smart App Control, when on, blocks the downloaded `Install Emerald.cmd`, and can block the programs. The installer says when it sees such a block, but this was not tried on a protected computer.
- **Until then:** on your own computer you can turn Smart App Control off (Windows Security, App & browser control), which protects every program less, or not use Emerald with it on. On a company computer, ask the IT department.

### <a id="muse-mistral-downloads"></a>Full downloads of Muse, Mistral 5 and Qwen3.8-27B
- **Affects:** the installer
- **What happens:** Qwen4, its abliterated version and Cascade-3 were downloaded and installed for real with 1.2.0; these three were installed from files already on the laptop. They use the same download code, and every file is checked against its SHA-256.@@DOWNLOADS_RESULT@@
- **Until then:** if a download stops, run the installer again: it goes on where it stopped.

### <a id="accuracy"></a>Accuracy on very long texts, and of tool calls
- **Affects:** all models; most of all Cascade-3
- **What happens:** the published accuracy comes from conversations of up to about 31,000 tokens, Cascade-3's from 13 texts of up to 16,384. Its figures do not compare with those of the other models, which come from a larger test. @@TOOL_CALLS@@
