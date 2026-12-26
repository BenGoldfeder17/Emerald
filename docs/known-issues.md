# Known issues in Emerald 1.3.0

What we know does not work, or not well, in version 1.3.0. Most of it was found by our own tests and reviews; entries that were only read in the code say so.
Each entry leaves this list when a release fixes it. The same list is on the [website](https://bengoldfeder17.github.io/Emerald/known-issues/).
Something is missing? [Report a problem](https://github.com/BenGoldfeder17/Emerald/issues), or ask in [Discussions](https://github.com/BenGoldfeder17/Emerald/discussions).

## Fixed next
Faults with a clear next step.

### <a id="memory-limit"></a>Emerald can still stop when Windows runs out of RAM plus page file
- **Affects:** all models, most on laptops with a small or switched-off page file
- **What happens:** Windows counts GPU memory against RAM plus page file. When both are used up it refuses new memory, even while RAM still looks free. A model may then not load. A refusal while Emerald saves a conversation or reads a picture no longer stops it, but one in the reply's own work still ends the engine, which is then started again. We tested this with simulated refusals only.
- **Until then:** let Windows manage the size of the page file and keep space free on that drive (it was 52 GB on our laptop). The installer warns when the page file is too small.

### <a id="thinking-temperature"></a>`thinking_temperature` also reaches the first words of the answer
- **Affects:** requests that set `thinking_temperature`, on Muse and Mistral 5; on Cascade-3 only read in the code
- **What happens:** this setting gives the thinking a temperature of its own. The change to the answer's temperature comes some words late. A one-line answer of Mistral 5 was the same for six seeds at an answer temperature of 2.5, because all of it still had the temperature of the thinking.
- **Until then:** leave `thinking_temperature` out, or give it the same value as `temperature`.

### <a id="streamed-arguments"></a>A streamed tool call can end with other arguments than it showed
- **Affects:** both Qwen4 models and Cascade-3, in programs that take tool calls while they are being written
- **What happens:** these models write a call between tags. When a model leaves a tag out, the arguments that were already sent can differ from those of the finished call. We saw this only in made-up replies from which one line in ten had been removed; how often a model leaves a tag out was not measured.
- **Until then:** when a tool changes files or sends something, ask for the reply in one piece (`"stream": false`).

## Limits for now
How this version works. Some of it will get better, some comes with the model or the laptop.

### <a id="lid"></a>Closing the lid or putting the laptop to sleep with a model loaded interrupts Emerald
- **Affects:** all models
- **What happens:** when the display goes off, the NVIDIA driver moves the model out of GPU memory. Emerald keeps the display on while a model is loaded, but cannot do that when you close the lid. The first request afterwards took 16 to 43 seconds. In a week of November, before Emerald kept the display on, 5 of 55 display switch-offs on our laptop ended in a freeze or a blue screen; none of the five came from closing the lid. Until it has been idle for five minutes, Qwen4 now holds up to 10.7 GiB more GPU memory; whether that changes anything here was not tested.
- **Until then:** click Stop Emerald before you close the lid or put the laptop to sleep. In a new configuration a model that was idle for 30 minutes is unloaded already.

### <a id="screen-stays-on"></a>The screen stays on while a model is loaded
- **Affects:** all models, also on battery
- **What happens:** with the screen off, the driver moves GPU memory away and a running engine stalls, so Emerald asks Windows to keep the screen on. A new configuration unloads the model after 30 minutes without a request, so that the screen can turn off; that it then does was not tested. If you unzip this version over the folder of 1.2.0, the installer keeps your configuration, and the model stays loaded. The next request loads the model again: with Muse the first word then took 6 seconds, and Qwen4 needed 9 seconds to load.
- **Until then:** to change the time, open Terminal in the Emerald folder, run `powershell -ExecutionPolicy Bypass -File installer\install.ps1 -SkipModel -IdleMinutes 30` with your number of minutes (0 keeps the model loaded), then stop and start Emerald.

### <a id="qwen4-document-reread"></a>Qwen4 sometimes reads a document again when a new chat asks about it
- **Affects:** both Qwen4 models
- **What happens:** a new chat about the same document normally goes on from a point near its end. Two things prevent that: a first question after the document of more than about 2,000 tokens (about 240 when the whole message has fewer than 8,192), and pictures in the last part of the message. A message of fewer than 2,048 tokens is always read again, which takes less than half a second.
- **Until then:** ask the short questions first, or ask in the same chat.

### <a id="qwen4-free-memory"></a>Qwen4 fills GPU memory that nobody else uses
- **Affects:** both Qwen4 models beside games and other programs that use the GPU
- **What happens:** while GPU memory is free, Qwen4 keeps its lookup table there and reads new text faster. `nvidia-smi` shows up to 10.7 GiB more in use, and Windows' page file can grow by as much. After five minutes without a request the table leaves GPU memory. Another program finds 2 to 3 GiB free at first. When it takes memory, the table makes more room within a second and takes none back for five minutes. What a program takes at once beyond the free part goes to slower memory first. Where the page file cannot grow, the table leaves 8 GiB of RAM plus page file to other programs; one that asks for more than that at once can be refused.
- **Until then:** `"ple-io": "direct"` in the model's entry keeps the table on the SSD, as in 1.2.0. On a 64 GB laptop the installer sets this with the 1M context.

### <a id="mistral5-new-text"></a>Mistral 5 needs some seconds before it answers new text
- **Affects:** Mistral 5 on 64 GB laptops
- **What happens:** the first word comes after about 3.9 seconds for 600 to 1,000 tokens, 4.6 for 2,000, 6.2 for 8,500 and 17.6 for 57,000, because a large part of the model is read from RAM and the SSD. Another question about the same document in a new chat takes 0.6 to 1.2 seconds when it is short (under 64 tokens); a longer one took about 3 seconds during development.
- **Until then:** ask further questions in the same chat. For prompts that change often, use another model.

### <a id="mistral5-pictures"></a>Mistral 5 needs some seconds for each picture
- **Affects:** Mistral 5 with image input or DeskDive
- **What happens:** a new picture of 1,024 x 640 takes 3.5 seconds to the first word, one of 1,920 x 1,200 takes 5.1 to 5.5. The first request after a start, with a long system prompt and a picture, takes 7.5 to 7.6.
- **Until then:** use Qwen4 for pictures and for DeskDive (`-DeskDiveModel qwen4`).

### <a id="mistral5-pauses"></a>Mistral 5: running replies slow down while another prompt is read
- **Affects:** Mistral 5 with several requests at once
- **What happens:** while a prompt is read, the other replies write at a tenth to a third of their speed, with pauses of up to about a second. In a test during development, with 62,000 tokens and two replies, the prompt's own answer began after 44 to 54 seconds instead of 29 alone. A new short request waits until a part of up to 32,768 tokens is read, about 20 seconds.
- **Until then:** send long prompts when nothing else is running, or use Qwen4 for several requests at once.

### <a id="mistral5-tool-stream"></a>Mistral 5 sends a tool call only when it is complete
- **Affects:** Mistral 5 in programs that show a tool call while it is being written
- **What happens:** the server checks the arguments first and then sends the whole call, so a call with faulty arguments is never sent. With 1.2.0 the arguments arrived while the model wrote them. While it writes a long file through a tool, your program now shows nothing new until the file is done.
- **Until then:** wait, or look at the request in Emerald's console under Requests, which shows the end of the unfinished call. The other models send the arguments as they write them.

### <a id="mistral5-repeat"></a>Mistral 5 can word an answer differently when it has read part of the prompt before
- **Affects:** Mistral 5 at temperature 0
- **What happens:** the engine keeps what it has read and goes on from there. The rest is then calculated in other pieces than in one read of the whole, and rounds differently. So the answer can differ when the start of the prompt (a document or a long system prompt) was read before for another request, or when a chat goes on after a restart. A program that holds much of the GPU's memory can have the same effect: the prompt is then read in smaller pieces.
- **Until then:** for questions about a document, set `"prompt-cache-tail": 0` in the model's entry; each new question then reads the document again. `"prompt-cache": 0` covers chats and system prompts too, but every turn then waits for the whole chat: 14 seconds instead of 3 in our test with 1,800 tokens.

### <a id="mistral5-cpu"></a>Mistral 5 leaves little memory free
- **Affects:** Mistral 5 on 64 GB laptops
- **What happens:** free Windows memory fell to 5.1 GiB in our tests, and another large program can make a request wait. While it writes, and for a minute after the last request, Mistral 5 also fills nearly all of the GPU's memory (up to 34.9 of 36.5 GiB) with experts, which makes it faster. It makes room when another program wants some, but not always at once: in a test a program took 4.5 GB in that minute, about 1.8 GiB of it went to Windows' RAM until that program ended, and one request had to wait 3 seconds. While it writes, Mistral 5 uses 2 to 3 CPU cores; the other models use less than one.
- **Until then:** close large programs first, and leave image input off if you do not need it. Wait a minute after the last answer, or stop Emerald, before you start a game or another program that needs much GPU memory.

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
- **What happens:** the requests share the GPU. During development, three replies of Cascade-3 ran at 33 to 35 tokens a second each instead of 44 to 46 while a fourth request returned a file. Replies that are done before the file end sooner than in 1.2.0; longer ones end at the same time, and the file takes about twice as long (16 seconds instead of 7.5 for 2,309 tokens). With Qwen4 the file took 10.5 to 11.3 seconds instead of 7.1 to 7.5.
- **Until then:** send the request for the file alone when it has to be quick.

### <a id="muse-long-reads"></a>Muse needs minutes to read very long documents
- **Affects:** Muse, above all with 1M context
- **What happens:** a first read of 66,000 tokens takes 24.0 seconds and one of 190,000 takes 102.2, or 127.2 with the 1M setup, which reads more precisely. One of 840,905 tokens took 21 minutes. A follow-up in the same conversation starts after 0.5 seconds at 190,000 tokens.
- **Until then:** use Qwen4 for very long documents: 949,417 tokens in 194 seconds.

### <a id="long-contexts"></a>Two conversations near 1M tokens fill the GPU memory
- **Affects:** Qwen4 with the 1M setting on a 64 GB laptop
- **What happens:** we read two conversations of 949,417 tokens, and both answered at once, together with a third request. GPU memory was full then, so a small part of the model moved to Windows' memory, where the CPU calculates it. The CPU rounds differently: a reply at temperature 0 had other words than without the two long conversations. On Muse two conversations of 840,905 tokens fitted: each took 21 minutes to read, and both answers named the code hidden in the text.
- **Until then:** nothing fails, so nothing has to be done. For the same words every time, keep one such conversation at a time.

### <a id="muse-off"></a>Muse without thinking is weaker on problems with several steps
- **Affects:** Muse with thinking turned off in the request
- **What happens:** "off" now really is off. Short questions and tool calls came out as well as before. When the answer may hold only the result, it had 9 of 16 word problems right without thinking, and all 16 with `reasoning_effort` `low`, which is also what the installer sets for requests that do not name a level.
- **Until then:** ask for `low` or more when a task needs several steps, or let the answer show the steps.

### <a id="qwen38-27b"></a>Qwen3.8-27B is not part of Emerald
- **Affects:** people who used this model with versions 0.1.0 to 0.5.68
- **What happens:** Emerald left it out with version 1.0.0, and it will not come back. The download does not load its file.
- **Until then:** keep version 0.5.68 in a folder of its own for it, or use Basalt.

### <a id="cascade3-helper"></a>Cascade-3's helper model is one more download, from another author's page
- **Affects:** Cascade-3
- **What happens:** a small second model, made by the Hugging Face user leventct, proposes the next words, and Cascade-3 checks them. That makes most new text faster and does not change it. In our tests a returned Python file came up to 5% slower than without it, questions about a document up to 3%, and four different requests at once 1 to 2%: the helper proposes nothing while several run. It takes about 0.7 GiB more GPU memory. The installer fetches it from its author's page (1.06 GB, OpenMDW-1.1 license) and adds it to the model's file; it is not part of Emerald's download, and Emerald keeps no copy of it elsewhere. If the download fails, Cascade-3 runs without the helper. A model file that another folder shares by a hard link is copied first (22.1 GB free). Two cases differ: a `models` folder that is itself a link to another folder is left alone, unless you pick Cascade-3 again there, and the installer does not notice another Emerald whose configuration names this model file from its own folder. An Emerald 1.2.0 there keeps working, but reads its saved Cascade-3 chats again.
- **Until then:** nothing has to be done. If the helper is missing, run the installer again: it goes on from there. To leave it out, use `-NoHelper`.

### <a id="changed-replies"></a>Some requests get other replies than with 1.2.0
- **Affects:** all models: requests with `tool_choice` set to `none`, with documents, or with video
- **What happens:** with `tool_choice: "none"` the model now still sees the tools, followed by the sentence "Do not call tools on this turn. Answer directly."; a call it writes all the same arrives as text. From PDF, Word and Excel files it now gets more: filled-in form fields, text boxes, tables inside tables, and empty cells in their place. A video gives the picture that was on the screen at each moment, so a recording with uneven frames, as phones and screen recorders make them, gives other pictures.
- **Until then:** nothing has to be done. If you compare replies with stored ones, store them again. The [release notes](https://github.com/BenGoldfeder17/Emerald/releases/tag/v1.3.0) list the other changes.

### <a id="pictures-read-again"></a>Saved chats with pictures are read again once after an update from 1.2.0
- **Affects:** chats with pictures that 1.2.0 saved on the disk
- **What happens:** 1.3.0 recognizes a picture in another way. A saved chat goes on up to its first picture, and the rest is read again with your next message. This happens once, and once more if you go back to 1.2.0. Chats without pictures go on as they are.
- **Until then:** nothing has to be done; the first answer in such a chat takes longer.

### <a id="settings-by-hand"></a>Some settings can only be changed in the file
- **Affects:** people who change settings on Emerald's web page
- **What happens:** the page can now change `basalt_config.json`, by hand or through its assistant Salty. It cannot change who may use the server (its address, allowed hosts, folders for pictures), which programs it starts, and switches for finding faults, not even with an API key. Without an API key only a browser on this computer that opens the page as `localhost` or `127.0.0.1` can read or change the file. A change takes effect at the next start.
- **Until then:** open `basalt_config.json` with a text editor for these settings, then stop and start Emerald.

### <a id="open-network"></a>Without an API key, other devices can read Emerald's log and requests
- **Affects:** people who open Emerald to their network (`"host": "0.0.0.0"`) or put it behind a proxy or a port forward, without an API key
- **What happens:** everybody who reaches the server can then use the models, and read the log, the recent requests with their texts, and the settings without their secrets. Behind some proxies a visitor even looks like this computer and can change settings. The configuration the installer writes answers only on this computer.
- **Until then:** start the server with a key when you open it (`bin\basalt.exe serve --config basalt_config.json --api-key-file FILE`, with the key in the first line of the file).

### <a id="one-model"></a>With several models installed, one is loaded at a time
- **Affects:** servers with more than one model
- **What happens:** a request for another model waits 6 to 11 seconds for the change, to Mistral 5 about 17 (measured on 25 December 2026 with the build of 1.3.1), and for replies that still run. Up to eight later requests for the loaded model go first in the first 15 seconds of that wait, if it has just given short replies; one that turns out long still runs to its end. Conversations shorter than 2,048 tokens are read again after a change.
- **Until then:** make the model you use most the home model (`-HomeModel qwen4`) and send requests for one model together.

### <a id="port-8080"></a>If another program takes Emerald's port after the installation, Emerald does not start
- **Affects:** computers where another program uses the port in `basalt_config.json`
- **What happens:** the Start Emerald window names the program and says what to do. Emerald does not move to another port by itself.
- **Until then:** close that program, or change `"port"` under `"server"` in `basalt_config.json`. The installer keeps the change.

### <a id="video"></a>Video input is a separate download
- **Affects:** both Qwen4 models and Muse
- **What happens:** the installer fetches FFmpeg (57 MB) only when you ask for it with `-WithVideo` or in the advanced settings. We tested MP4 clips of up to 60 seconds and recordings made in a browser (WebM). Muse needs long for them: 52 seconds to the first word about a clip of one minute, where Qwen4 took 6.
- **Until then:** run the installer again with `-WithVideo`, or send single frames as pictures.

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
- **What happens:** its self-check and its connection to Emerald were tested, but no click or keystroke. What each mode asks you to confirm was read in its source; in the mode `standard` it does not ask before a click aimed by position on the screen.
- **Until then:** keep the mode the installer sets (`step_confirm`: every action waits for you), and try it first where nothing important is open. Esc twice stops it.

### <a id="other-laptops"></a>Laptops other than our test laptop
- **Affects:** N1X laptops with 32, 96 or 128 GB, and other GPU shares
- **What happens:** all figures of 1.3.0 come from one HP OmniBook X 14 with 64 GB. Smaller GPU shares, down to 12 GB, were only imitated on it. From a share of 48 GB, or 40 GB of RAM beside it, the installer sets more conversations at once and larger caches; these numbers were worked out, not tried. Where the GPU's share does not hold all of Qwen4, its wording at temperature 0 can differ from ours, because the CPU rounds differently; over Basalt's test the accuracy is the same.
- **Until then:** if a model does not start or Windows runs short of RAM, lower `max-running` or `conversation-cache-mib` in `basalt_config.json`; the installer keeps your changes. Your [benchmark run](https://github.com/BenGoldfeder17/Emerald/discussions/categories/benchmarks) helps.

### <a id="company-networks"></a>Installing on a company network
- **Affects:** networks with a proxy that needs a sign-in, or that replace website certificates with their own
- **What happens:** the installer now signs in to a proxy and uses the certificates installed in Windows. Both were tested with a stand-in on our laptop, not on a real company network. A proxy that is reached by `https://` or `socks://`, or that accepts only Digest sign-in, is not supported.
- **Until then:** if it fails, install over another network, or follow "set it up by hand" in the README and pass your downloaded models with `-Source`.

### <a id="unsigned"></a>Computers that block unsigned programs
- **Affects:** Smart App Control, company application control and Group Policy
- **What happens:** Emerald's programs and scripts are not code-signed. "More info", then "Run anyway" works where Windows only warns. Smart App Control, when on, blocks the downloaded `Install Emerald.cmd`, and can block the programs. The installer says when it sees such a block, but this was not tried on a protected computer.
- **Until then:** on your own computer you can turn Smart App Control off (Windows Security, App & browser control), which protects every program less, or not use Emerald with it on. On a company computer, ask the IT department.

### <a id="accuracy"></a>Accuracy on very long texts, and of tool calls
- **Affects:** all models; most of all Cascade-3
- **What happens:** the published accuracy comes from conversations of up to about 31,000 tokens, Cascade-3's from 13 texts of up to 16,384. Its figures do not compare with those of the other models, which come from a larger test. We sent 58 requests with tools to each of the five models, once with its usual thinking and once with thinking turned off. Every call was valid, and 55 to 58 of the 58 requests got exactly the right calls. Longer work with many tool calls in a row was not measured.
