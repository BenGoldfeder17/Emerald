# Known issues in Emerald 1.2.0

What we know does not work, or not well, in version 1.2.0 of 22 December 2026. Most of it was found by our own tests and reviews; entries that were only read in the code say so.
Each entry leaves this list when a release fixes it. The same list is on the [website](https://bengoldfeder17.github.io/Emerald/known-issues/).
Something is missing? [Report a problem](https://github.com/BenGoldfeder17/Emerald/issues), or ask in [Discussions](https://github.com/BenGoldfeder17/Emerald/discussions).

## Fixed next
Faults with a clear next step. We work through them in the coming days, roughly in this order.

### <a id="memory-limit"></a>Emerald can fail to load, or stop, when Windows runs out of RAM plus page file
- **Affects:** all models, most on laptops with a small or switched-off page file
- **What happens:** Windows counts GPU memory against RAM plus page file. When both are used up it refuses new memory, even while RAM still looks free. A model may then not load, or the engine may stop while it reads a saved conversation from the SSD. The installer does not check the page file. The stop was found by reading the code.
- **Until then:** let Windows manage the size of the page file and keep space free on that drive (it was 52 GB on our laptop).

### <a id="installed-despite-failure"></a>The installer says "Emerald is installed" even when its own checks failed
- **Affects:** the installer
- **What happens:** the check of driver, GPU and configuration runs after the models are downloaded. If it fails you get a yellow warning, and then still the green last line. A driver that is too old is found only at that point.
- **Until then:** scroll up to step 6 and look for `[WARN]`. To check first, run `bin\basalt.exe doctor` in the unzipped folder: messages about cuBLAS and Python are normal before the installation, the driver and GPU lines must be fine.

### <a id="small-gpu-share"></a>The installer does not say whether a model fits your GPU's share of memory
- **Affects:** laptops that give the GPU less than about 24 GB
- **What happens:** Muse and Cascade-3 have to fit into GPU memory whole (19.0 and 20.0 GiB on our laptop). With a 16 GB share both would be refused, but only at the first start, after the download.
- **Until then:** `nvidia-smi` shows your GPU's memory. For those two it should be a few GB above these figures. Qwen4 and Mistral 5 can keep parts in RAM or on the SSD.

### <a id="cut-tool-call"></a>A tool call cut off by the token limit can arrive as raw text or without its arguments
- **Affects:** Mistral 5; Muse when the reply is not streamed
- **What happens:** when `max_tokens` ends a reply inside a tool call, the unfinished call is sent as answer text, or with empty arguments. The reply's `finish_reason` is `length`.
- **Until then:** give requests with tools a larger `max_tokens`, and do not run a tool call when `finish_reason` is `length`.

### <a id="old-picture"></a>One unreadable picture earlier in a chat makes every later message fail
- **Affects:** models with image input on
- **What happens:** chat programs send the whole conversation again each time. If an old picture was a link that has expired, or a file that is gone, the server refuses every new message.
- **Until then:** remove the picture from the conversation, or start a new chat.

### <a id="empty-properties"></a>In a JSON schema, an object with `"properties": {}` can only be answered with `{}`
- **Affects:** JSON schema output and tool parameters, all models
- **What happens:** some schema generators write an empty `properties` to mean "any object". Emerald holds the answer to an empty one. Found by reading the code.
- **Until then:** leave `properties` out of that object, or add `"additionalProperties": true`.

### <a id="muse-schema"></a>Muse is held to a JSON schema it has not been shown
- **Affects:** Muse with `response_format: json_schema`
- **What happens:** the answer has the right form, but descriptions, units and formats written in the schema do not reach the model, so values can miss what you meant.
- **Until then:** describe the fields in your message as well.

### <a id="late-system-message"></a>System messages in the middle of a conversation reach the model as user messages
- **Affects:** agent programs that change their instructions during a conversation
- **What happens:** only the first system message keeps its role. The model may give later ones less weight.
- **Until then:** put all instructions in the first system message.

### <a id="muse-markers"></a>Muse sees `<|`, `<image>` and `<video>` in your text with an extra space
- **Affects:** Muse, for example when it edits a web page with a video tag
- **What happens:** the three texts reach the model as `< |`, `< image>` and `< video>`, and it may write them back like that. Closing tags are not changed.
- **Until then:** check these places in files Muse returns, or use Qwen4 for them.

### <a id="port-8080"></a>If another program uses port 8080, Emerald does not start and names an option you cannot use
- **Affects:** computers with another server on that port
- **What happens:** the message says `--port N`, but the Start Menu entry takes no option.
- **Until then:** change `"port": 8080` under `"server"` in `basalt_config.json`, for example to 8081. The installer keeps the change, and DeskDive follows it at its next start.

### <a id="long-read-timeout"></a>A prompt that takes over five minutes to read can end the engine
- **Affects:** mostly Muse at 1M context, when other replies had to pause for the long prompt
- **What happens:** replies that need the same GPU memory are paused while a very long prompt is read. After 300 seconds the server takes the engine for hung and ends it. Muse read 899,809 tokens in 35 minutes; Qwen4 needs 204 seconds for 949,417.
- **Until then:** let running replies finish first, or use Qwen4 for prompts near 1M tokens.

### <a id="saved-conversation-dropped"></a>A saved conversation can be thrown away and read again when GPU memory is full
- **Affects:** several long conversations at once
- **What happens:** if there is no room at the moment a conversation comes back from RAM, its saved state is dropped and the whole prompt is read again. Found by reading the code, not seen in our tests.
- **Until then:** run fewer long conversations at once, or lower `max-running` in the model's entry (4 as installed).

### <a id="proxy"></a>Installing can fail behind a proxy that needs a sign-in
- **Affects:** company networks; also a proxy that is set only in `HTTPS_PROXY`
- **What happens:** the installer uses the proxy set in Windows but cannot sign in to it. The first download then stops with a raw error. Read in the code; not tried behind such a proxy.
- **Until then:** install over another network, or follow "set it up by hand" in the README and pass your downloaded models with `-Source`.

### <a id="https-inspection"></a>On networks that inspect HTTPS, the installer's Python step is expected to fail
- **Affects:** company networks and security programs that replace website certificates
- **What happens:** `uv`, which builds the Python environment, does not use the certificates installed in Windows. The message only says to check the connection. Read in the code; not tried on such a network.
- **Until then:** in a command prompt in the Emerald folder run `set UV_SYSTEM_CERTS=true`, then `"installer\Install Emerald.cmd"` in the same window.

### <a id="driver-version"></a>The driver check names a version that is too old
- **Affects:** laptops with an older NVIDIA driver
- **What happens:** when `basalt doctor` finds no driver, or one that is too old, it asks for "release 580 or newer". Windows on Arm needs 616.41 or newer. The installer shows your version without judging it. We tested with 621.24.
- **Until then:** install the current NVIDIA driver for your laptop. `nvidia-smi` shows the version.

### <a id="ram-warning"></a>The low-RAM warning suggests the wrong setting
- **Affects:** laptops where Windows has less than 20 GB
- **What happens:** the installer says to lower `max-context`, which mostly saves GPU memory.
- **Until then:** turn image input off with `-NoVision`, lower `conversation-cache-mib`, and for Mistral 5 `resident-budget-gib`. Or give the GPU a smaller share.

### <a id="own-uv"></a>If uv is already installed, the installer uses it whatever its version
- **Affects:** computers with an older or x64 `uv`
- **What happens:** only the version the installer brings (0.13.8 for Arm) was tested.
- **Until then:** `powershell -ExecutionPolicy Bypass -File installer\install.ps1 -ForceDownloadUv`

### <a id="muse-seed"></a>Muse does not always repeat a reply when you send the same seed
- **Affects:** Muse at temperature 1.0
- **What happens:** in three of four test runs one or two of six seeded requests gave another text the second time. At temperature 0 the text repeated.
- **Until then:** use temperature 0 when a reply has to repeat.

### <a id="benchmark"></a>The benchmark does not run with Cascade-3, and its community rows show the wrong memory
- **Affects:** `basalt-bench`
- **What happens:** there are no test texts for Cascade-3's vocabulary, so it stops after loading. For all models a `--community` row holds total memory instead of the GPU's share, and Basalt's version instead of Emerald's; on a 64 GB laptop Mistral 5 gets no row at all. Speeds are right. Read in the code.
- **Until then:** fill in "Hardware & GPU share" and "Emerald build" in the Benchmarks form; typed fields win. Post each run as a new discussion: replies do not reach the table.

### <a id="cascade3-403"></a>One refused request ends the Cascade-3 download
- **Affects:** the installer, Cascade-3
- **What happens:** when a server or proxy answers HTTP 403, the installer asks once more for the other models, but not for this one. What has arrived is kept. Read in the code.
- **Until then:** run the installer again; the download goes on where it stopped.

### <a id="dead-settings"></a>Some documented settings do nothing
- **Affects:** Qwen4: `relaxed-drafting`, `prompt-cache-every`
- **What happens:** the first is described as faster but changing the output; in fact neither is used. `model-cache-mib` passes the configuration check, and Windows then refuses it at the start.
- **Until then:** leave these settings out.

## Limits for now
How this version works. Some of it will get better, some comes with the model or the laptop.

### <a id="lid"></a>Closing the lid or putting the laptop to sleep with a model loaded interrupts Emerald
- **Affects:** all models
- **What happens:** when the display goes off, the NVIDIA driver moves the model out of GPU memory. Emerald keeps the display on while a model is loaded, but cannot do that when you close the lid. The first request afterwards took 16 to 43 seconds. In a week of November, before Emerald kept the display on, 5 of 55 display switch-offs on our laptop ended in a freeze or a blue screen; none of the five came from closing the lid.
- **Until then:** click Stop Emerald before you close the lid or put the laptop to sleep.

### <a id="qwen4-document-reread"></a>Qwen4 reads a document again when a new chat asks about it
- **Affects:** both Qwen4 models
- **What happens:** the other three models keep a point near the end of a document, so a new chat reads little more than the question. Qwen4 does not: a second question about 8,843 tokens takes 1.2 to 1.5 seconds, and longer documents take as long as the first time (9.8 seconds at 70,000 tokens).
- **Until then:** ask further questions in the same chat.

### <a id="mistral5-new-text"></a>Mistral 5 starts slowly on new text
- **Affects:** Mistral 5 on 64 GB laptops
- **What happens:** the first word comes after 7 to 12 seconds for 600 to 750 tokens, 15 for 8,400, 39 for 51,000, because about half of the model is read from RAM and the SSD. With a busy browser beside it, the short ones took 12 to 22 seconds. A long system prompt or tool list can add a second pass of about 15 seconds the first time.
- **Until then:** put the document first and keep later questions short. For prompts that change often, use another model.

### <a id="mistral5-repeat"></a>Mistral 5 can word the same request differently, even at temperature 0
- **Affects:** Mistral 5 on 64 GB laptops
- **What happens:** parts of the model move between GPU and CPU while it runs, and the two round differently.
- **Until then:** use another model when text has to repeat.

### <a id="mistral5-pictures"></a>Mistral 5 needs 15 to 19 seconds for each picture
- **Affects:** Mistral 5 with image input or DeskDive
- **What happens:** each new picture takes one pass over the parts outside GPU memory. The first one after a start took 31 to 35 seconds.
- **Until then:** use Qwen4 for pictures and for DeskDive (`-DeskDiveModel qwen4`).

### <a id="mistral5-pauses"></a>Mistral 5: one long prompt pauses every other running reply
- **Affects:** Mistral 5 with several requests at once
- **What happens:** other replies stand still until the prompt, or a part of up to 32,768 tokens, is read. In a test with 57,000 tokens a second request waited 19 seconds after its first words.
- **Until then:** send long prompts when nothing else is running, or use Qwen4 for several requests at once.

### <a id="mistral5-cpu"></a>Mistral 5 keeps about 12 CPU cores busy and leaves little memory free
- **Affects:** Mistral 5 on 64 GB laptops
- **What happens:** the CPU computes what does not fit in GPU memory; the other models use less than one core. Free Windows memory fell to 4.8 GiB in our test, and another large program can make a request wait.
- **Until then:** close large programs first, and leave image input off if you do not need it.

### <a id="cascade3-edits"></a>Cascade-3 does not always return an edited file exactly
- **Affects:** Cascade-3
- **What happens:** asked for three one-line edits in each of two files, it changed one line too many in the first, and in the second made one of the three edits and changed a comment. It is the model's own editing: without fast copying it does the same.
- **Until then:** edit files with another model, or compare the result with the original.

### <a id="cascade3-copy"></a>Cascade-3: replies run at half speed while another request copies a file
- **Affects:** Cascade-3 with several requests at once
- **What happens:** three replies ran at 21 to 22 tokens a second each instead of 44 while a fourth request returned a file at 312.
- **Until then:** `"suffix-draft": 0` in Cascade-3's entry gives even speed; a returned file then comes at about 77 tokens a second.

### <a id="muse-thinks"></a>Muse still thinks briefly when thinking is turned off
- **Affects:** Muse
- **What happens:** the model has no off switch, so "off" becomes its lowest effort. With `max_tokens` below 32 the whole reply can be thinking.
- **Until then:** set `max_tokens` to a few hundred or more.

### <a id="cascade3-tools"></a>Cascade-3 thinks before it uses a tool, even when you turn thinking off
- **Affects:** Cascade-3 with requests that offer tools
- **What happens:** without thinking this model makes up the tool's result (it called the tool in 3 of 12 test prompts, against 12 of 12 with thinking). So the server keeps thinking on; such replies take about 40 to 60 more tokens.
- **Until then:** leave room for it in `max_tokens`.

### <a id="muse-long-reads"></a>Muse needs minutes to read very long documents
- **Affects:** Muse, above all with 1M context
- **What happens:** a first read takes 3 seconds at 8,400 tokens, 142 at 193,000 and 35 minutes at 900,000. A follow-up in the same conversation starts after about 2 seconds.
- **Until then:** use Qwen4 for very long documents: 949,417 tokens in 204 seconds.

### <a id="thinking-limit"></a>Long thinking that the server stops can end at a different word each time
- **Affects:** requests whose thinking reaches the limit made from `max_tokens`; seen on Cascade-3 and Mistral 5
- **What happens:** the cut falls where the engine happens to be, up to 128 tokens past the limit, and the answer after it can differ at temperature 0.
- **Until then:** send a larger `max_tokens`, or `"reasoning_budget_tokens": -1` for no limit.

### <a id="qwen38-27b"></a>Qwen3.8-27B is not in this version
- **Affects:** users of the 27B model of versions 0.1.0 to 0.5.68
- **What happens:** the download runs its five models only.
- **Until then:** keep version 0.5.68 in a folder of its own for it. A build from source with `qwen35` added to `-DBASALT_MODELS` contains the model's code; we have not tested that.

### <a id="one-model"></a>With several models installed, one is loaded at a time
- **Affects:** servers with more than one model
- **What happens:** a request for another model waits 7 to 17 seconds for the change, and requests for the loaded one queue behind it. Conversations shorter than 2,048 tokens are read again after a change.
- **Until then:** make the model you use most the home model (`-HomeModel qwen4`) and send requests for one model together.

### <a id="qwen4-read-pauses"></a>While Qwen4 reads a long new prompt, other replies pause for a second or more
- **Affects:** Qwen4 with several requests at once
- **What happens:** a prompt is read in parts of 8,192 tokens, and running replies go on between two parts. Worked out from the reading speed, about 1.1 to 1.7 seconds a part.

### <a id="screen-stays-on"></a>The screen stays on while a model is loaded
- **Affects:** all models, also on battery
- **What happens:** with the screen off, the driver moves GPU memory away and a running engine stalls, so Emerald asks Windows to keep the screen on.
- **Until then:** click Stop Emerald when you are done, or add `"idle-unload": 600` to the model's entry to unload it after ten minutes without a request.

### <a id="locked-memory"></a>Emerald keeps 0.8 to 2.8 GiB of Windows' memory for itself from the start
- **Affects:** all models; most with Qwen4
- **What happens:** memory for restart points and for reading is locked when a model loads, used or not. Image input adds 0.8 GiB with Qwen4, 1.6 with Muse and 3.1 with Mistral 5, also when no picture is sent.
- **Until then:** turn image input off if you do not need it (`-NoVision`).

### <a id="qwen4-new-text"></a>Qwen4 is slower on text it has not seen since the start
- **Affects:** both Qwen4 models
- **What happens:** their large lookup table stays on the SSD, so that long conversations have room in GPU memory. The first word of a new 8,843-token document comes after 1.6 seconds, against 1.3 with version 1.0.0, and new subjects are written about 3.5% more slowly.
- **Until then:** `"ple-io": "vram"` in the model's entry keeps the table in GPU memory. It takes 10.8 GiB, and several very long conversations at once then slow down.

### <a id="qwen4-table-twice"></a>Installing both Qwen4 models stores the same 11.5 GB table twice
- **Affects:** Qwen4 together with its abliterated version
- **What happens:** each writes its own copy at its first start.
- **Until then:** set `"ple-file": "off"` for the one you use less and delete the `.ngram` file beside it. It then reads new text more slowly.

### <a id="disk-cache"></a>The disk cache holds about eight long Qwen4 conversations
- **Affects:** programs that run many agents
- **What happens:** 8 GiB for each model is the default; a conversation of 70,000 tokens takes about 1 GiB. The ones unused for longest are deleted. Waiting requests are ordered by the length of the whole conversation, so a long chat with a short new message can wait behind others.
- **Until then:** run the installer with `-DiskCacheGiB 32`.

### <a id="large-laptops"></a>Laptops with 96 or 128 GB get the settings of a 64 GB laptop
- **Affects:** laptops with more memory
- **What happens:** the installer writes the same configuration everywhere. It works, but does not use the extra memory.
- **Until then:** with Qwen4 try `basalt_config.128gb.json` from the download, or raise `max-running` and `max-context` by hand; the installer keeps your changes.

### <a id="video"></a>Video input needs FFmpeg, which is not in the download
- **Affects:** Qwen4 and Muse
- **What happens:** the server refuses a video and says why. Pictures work without it.
- **Until then:** put FFmpeg's shared libraries (version 6 to 9 for Windows on Arm) on the `PATH`, or send single frames as pictures.

### <a id="second-gpu"></a>Only the N1X's own GPU is supported
- **Affects:** computers with a second NVIDIA GPU
- **What happens:** a separate RTX card cannot run Emerald, and the installer looks only at the first GPU.
- **Until then:** if the N1X's GPU is not number 0 in `nvidia-smi`, set `gpu` in each model's entry to its number.

### <a id="bare-defaults"></a>Starting without a shipped configuration uses defaults that do not suit this laptop
- **Affects:** people who start the engine, the server or the benchmark by hand
- **What happens:** the defaults leave Windows 2 GiB of RAM instead of 4, keep one CPU core busy waiting, and copy known text 8 tokens at a time instead of 64.
- **Until then:** start with a configuration from the installer or the download.

### <a id="english-only"></a>The installer is in English and understands only y and n
- **Affects:** everyone who types another word
- **What happens:** "ja" or "oui" counts as no answer, and the default is taken without a message.
- **Until then:** answer with y or n.

## Not tested yet
It may work. We have not seen it.

### <a id="deskdive"></a>DeskDive controlling a desktop
- **Affects:** DeskDive with every model
- **What happens:** its self-check and its connection to Emerald were tested, but no click or keystroke. What each mode asks you to confirm was read in its source; in the mode `standard` it does not ask before a click aimed by position on the screen.
- **Until then:** keep the mode the installer sets (`step_confirm`: every action waits for you), and try it first where nothing important is open. Esc twice stops it.

### <a id="long-contexts"></a>Very long conversations on Cascade-3 and Mistral 5, and two near 1M tokens at once
- **Affects:** Cascade-3 beyond 87,000 tokens, Mistral 5 beyond 68,000, two conversations near 1M on Qwen4 or Muse
- **What happens:** both models are set up for 262,144 tokens. Cascade-3 read 180,000 on a development build with other settings. One conversation of about 950,000 tokens on Qwen4 and one of 900,000 on Muse worked.
- **Until then:** for very long documents use Qwen4 with `-Context 1m`, one at a time.

### <a id="onedrive"></a>Emerald in a folder that OneDrive backs up
- **Affects:** a Desktop or Documents folder that is synchronized
- **What happens:** the models (19 to 59 GB each) are stored inside the Emerald folder, and the installer does not notice OneDrive.
- **Until then:** unzip to a folder outside it, for example `C:\Emerald`.

### <a id="other-laptops"></a>Laptops other than our test laptop
- **Affects:** N1X laptops with 32, 96 or 128 GB, and other GPU shares
- **What happens:** all figures of 1.2.0 come from one HP OmniBook X 14 with 64 GB. Community runs on larger laptops used earlier versions.
- **Until then:** your [benchmark run](https://github.com/BenGoldfeder17/Emerald/discussions/categories/benchmarks) helps.

### <a id="unsigned"></a>Computers that block unsigned programs
- **Affects:** company policies and Smart App Control
- **What happens:** Emerald's programs are not code-signed. "More info", then "Run anyway" works where Windows only warns.

### <a id="muse-mistral-downloads"></a>Full downloads of Muse and Mistral 5
- **Affects:** the installer
- **What happens:** Qwen4, its abliterated version and Cascade-3 were downloaded and installed for real; these two were installed from files already on the laptop. They use the same download code, and every file is checked against its SHA-256.
- **Until then:** if a download stops, run the installer again: it goes on where it stopped.

### <a id="accuracy"></a>Accuracy on very long texts, and of tool calls
- **Affects:** all models; most of all Cascade-3
- **What happens:** the published accuracy comes from conversations of up to about 31,000 tokens, Cascade-3's from 12 texts of at most 161 tokens. How often tool calls are valid was not counted.

### <a id="failing-tests"></a>For developers: tests that fail on Windows on Arm
- **Affects:** people who build Emerald or run its tests
- **What happens:** one C++ check of Muse's drafting model is outside its limit (0.023 against 0.018, the same drafted tokens), 18 server tests fail, 16 of them because they rely on things that work differently on Windows, and ten tests of the tools look for files Emerald leaves out. No wrong reply is known from them.
- **Until then:** set `BASALT_MUSEGLIMMER_PACK` to a Muse model file before you run `ctest`.
