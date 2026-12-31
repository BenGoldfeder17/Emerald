# Known issues in Emerald 1.4.0

What we know does not work, or not well, in version 1.4.0. Most of it was found by our own tests and reviews; what was only read in the code or calculated says so.
Each entry leaves this list when a release fixes it. The same list is on the [website](https://bengoldfeder17.github.io/Emerald/known-issues/).
Something is missing? [Report a problem](https://github.com/BenGoldfeder17/Emerald/issues), or ask in [Discussions](https://github.com/BenGoldfeder17/Emerald/discussions).

## Faults
What goes wrong in this version. We name no date for a repair.

### <a id="memory-limit"></a>Emerald can still stop when Windows runs out of RAM plus page file
- **Affects:** all models, most on laptops with a small or switched-off page file
- **What happens:** Windows counts GPU memory against RAM plus page file. It is built that way. When both are used up it refuses new memory, even while RAM still looks free. A model may then not load. While Emerald runs, a single refusal costs only the one save, picture, video or long prompt that needed the memory, and the other replies go on. A refusal inside a reply's own work ends the engine. It is then started again, and all running replies are lost. When nothing at all is left, that is the usual end: in a test in which we limited the engine's memory from outside, Qwen4's engine ended at all five moments we tried and Muse's at two of five. We have not seen a laptop that had really run out.
- **Until then:** let Windows manage the size of the page file and keep space free on that drive (it was 52 GB on our laptop). The installer warns when the page file is too small. If it still happens, set a larger page file: that is [the advice given on NVIDIA's forum](https://forums.developer.nvidia.com/t/386453).

### <a id="video-holds-others"></a>While Emerald reads a video or many pictures, other replies write more slowly and in jerks
- **Affects:** all models that read images
- **What happens:** before the model can read them, pictures and videos are converted. The replies that run meanwhile get about a third of the time. They stand still for one picture or one second of video at a time: in our tests up to 1.1 seconds beside a video with Muse and 0.5 with Qwen4, and beside scanned pages up to 0.9 seconds with Qwen4, 2.0 with Mistral 5 and 2.3 with Muse. A large picture takes longer: with Qwen4 a reply stands still for 5 to 9 seconds for each A4 page scanned at 300 dpi or photo of about 9 to 10 megapixels, less for smaller ones and longer for larger ones. We estimate up to about 30 seconds for a photo of 17 megapixels or more, as newer phones take them, and for a plan in A1. Over a whole request with four pictures of 10 megapixels the reply kept 27% of its speed. One reply of Mistral 5 stood still for 6.5 seconds, because it used up its thinking budget meanwhile: such a reply waits for the end of the group, or of the whole video. When many requests bring one or a few pictures each, the other replies get less than a third, and a pause can be longer: up to about 3 seconds with Muse and 1.5 with Qwen4 in tests with about 20 of them. A new request gets its first word when the video or the current group of pictures is done. A group is about half a minute of work. A long clip takes longer: one of five minutes in full HD took Muse more than two minutes, with nothing else running. Then the model reads what was converted, and a question that comes in that time waits for it as well: 18 seconds in a test with a clip of one minute on Muse. Streamed requests get a sign of life every ten seconds while they wait, also while their own files are fetched and read. A request that is not streamed, and the one that starts the loading of a model, hear nothing until their answer begins.
- **Until then:** make large photos smaller before you send them, and send long videos and long scans when no other reply is urgent. Give a program that does not stream a time limit of several minutes.

### <a id="web-page-small"></a>Small faults of Emerald's web page
- **Affects:** people who use the page in the browser
- **What happens:** a chat lasts as long as its browser tab: a new tab, or the browser opened again, starts empty. A reload keeps the chat, but ends a reply that is being written. Three windows of the page that are visible side by side can make each other wait; tabs in the background do not. A message with one Arabic or Thai letter repeated 100,000 times without a space can still make the page in Edge stop answering for more than 15 seconds. On the Requests page the keyboard loses its place when you choose a tab such as Tools with Enter. The Sleep button in the model menu works on Linux only; here it says `Sleep failed`.
- **Until then:** save a chat you want to keep with the arrow beside `+`. Keep one or two windows visible. Use Unload instead of Sleep.

### <a id="slower-cases"></a>Some requests run slower than they need to
- **Affects:** the cases named here; their text stays the same
- **What happens:** we found these in the code and did not measure on a model how much time they cost. On Muse a request with a repetition, frequency or presence penalty that runs alone gets little help from the drafts that make writing faster. After Muse has read a very long text, the next prompt can wait longer than it has to: by calculation 2 seconds after 190,000 tokens and 10 after 840,000. When Cascade-3's helper model did not pay off in one answer, the next one starts without it. When three or more requests that share only a part of their start arrive together, one of them can read that part again.
- **Until then:** nothing has to be done. On Muse, leave the penalties out when speed matters.

## Limits for now
How this version works. Some of it will get better, some comes with the model or the laptop.

### <a id="lid"></a>Closing the lid or putting the laptop to sleep with a model loaded interrupts Emerald
- **Affects:** all models
- **What happens:** when the display goes off, the NVIDIA driver moves the model out of GPU memory. Emerald keeps the display on while a model is loaded, but cannot do that when you close the lid. The first request afterwards took 16 to 43 seconds. In a week of November, before Emerald kept the display on, 5 of 55 display switch-offs on our laptop ended in a freeze or a blue screen; none of the five came from closing the lid. A reply that is being written when the laptop sleeps for more than five minutes can be lost; the model is then loaded again. We reproduced this with a stand-in engine, not with a real sleep. Until it has been idle for five minutes, Qwen4 now holds up to 10.7 GiB more GPU memory; whether that changes anything here was not tested.
- **Until then:** click Stop Emerald before you close the lid or put the laptop to sleep. In a new configuration a model that was idle for 30 minutes is unloaded already.

### <a id="slow-gpu-clock"></a>Some N1X laptops suddenly run about ten times slower
- **Affects:** all models; reported on the ASUS ProArt P14
- **What happens:** the GPU's real clock can get stuck at about 208 MHz, about a tenth of its normal speed, while `nvidia-smi` and other tools can show a higher figure. In December 2026 two owners of an ASUS ProArt P14, one with Windows and one with Linux, [reported this on NVIDIA's forum](https://forums.developer.nvidia.com/t/393109). We have not seen it on our laptop. Restarting Emerald is not expected to help: for the Windows owner even a restart of the display driver did not.
- **Until then:** save your work, click Stop Emerald, then hibernate the laptop (type `shutdown /h` in a Terminal window). On Windows this helped 10 of 10 times. Standby was not confirmed to be enough there. Emerald tells you when this has probably happened: one line in its window and on the page, once a reply that ran alone was more than four times slower than usual for ten seconds. It says nothing on battery and in the first minute after the start. It needs some ordinary replies before to compare with, so it cannot tell when the clock was already stuck as the model was loaded, also after a pause of 30 minutes, in which Emerald unloads it, or after a change of the model. We could test this notice with made-up times only.

### <a id="screen-stays-on"></a>The screen stays on while a model is loaded
- **Affects:** all models, also on battery
- **What happens:** with the screen off, the driver moves GPU memory away and a running engine stalls, so Emerald asks Windows to keep the screen on. A new configuration unloads the model after 30 minutes without a request, so that the screen can turn off; that it then does was not tested. The next request loads the model again: with Muse the first word then took 6 seconds, and Qwen4 needed 9 seconds to load. After an update from 1.2.0 the installer keeps your settings and asks once after how many minutes without a request the model is unloaded (Enter: 30, 0: never). With `-NonInteractive` or `-SkipModel` it does not ask, and the model stays loaded.
- **Until then:** to change the time, open Terminal in the Emerald folder, run `powershell -ExecutionPolicy Bypass -File installer\install.ps1 -SkipModel -IdleMinutes 30` with your number of minutes (0 keeps the model loaded), then stop and start Emerald.

### <a id="qwen4-foreign-words"></a>Qwen4 puts single Chinese words into answers in other languages
- **Affects:** both Qwen4 models
- **What happens:** in our test 41 of 99 long answers held at least one word of another script, nearly always a Chinese one: 17 of 34 German, 5 of 33 Spanish and 19 of 32 Russian answers. Usually it is one word in an answer. This is the model's own habit; other people saw it with a larger pack too.
- **Until then:** put `"script-filter": "auto"` into the model's entry in `basalt_config.json` and restart Emerald. Emerald then draws another word: none of 99 answers to the same questions held one, and the speed stayed the same. With thinking turned off this can spoil text you want in another script, for example a translation into Japanese: it damaged 10 of 33 such answers, and none of 44 with thinking on. Send `"script_filter": "off"` with such requests. Latin letters inside Russian words stay.

### <a id="qwen4-document-reread"></a>Qwen4 sometimes reads a document again when a new chat asks about it
- **Affects:** both Qwen4 models
- **What happens:** a new chat about the same document normally goes on from a point near its end. Three things prevent that: a long first question after the document, pictures in the last part of the message, and too little free GPU memory while the document is read, for example because another program uses the GPU. How long the first question may be depends on the whole message: about 8,000 tokens in one of 32,768 tokens or more, about 2,000 in one of 4,096 or more, and about 240 in a shorter one. The document is then read again in full, in our test about 21 seconds for 128,000 tokens and 35 for 204,000. A message of fewer than 2,048 tokens is always read again, which takes less than half a second.
- **Until then:** ask the short questions first, or ask in the same chat.

### <a id="qwen4-free-memory"></a>Qwen4 fills GPU memory that nobody else uses
- **Affects:** both Qwen4 models beside games and other programs that use the GPU
- **What happens:** while GPU memory is free, Qwen4 keeps its lookup table there and reads new text faster. `nvidia-smi` shows up to 10.7 GiB more in use, and Windows' page file can grow by as much. After five minutes without a request the table leaves GPU memory. Another program finds 2 to 3 GiB free at first. When it takes memory, the table makes more room within a second and takes none back for five minutes. What a program takes at once beyond the free part goes to slower memory first. Where the page file cannot grow, the table leaves 8 GiB of RAM plus page file to other programs; one that asks for more than that at once can be refused.
- **Until then:** `"ple-io": "direct"` in the model's entry keeps the table on the SSD, as in 1.2.0. On a 64 GB laptop the installer sets this with the 1M context.

### <a id="full-gpu"></a>Qwen4 with several requests can still stop when another program fills the GPU
- **Affects:** both Qwen4 models with several requests at once, beside games and other programs that use the GPU
- **What happens:** when the GPU has no memory left at the wrong moment, the engine can end. It is then started again, and all running replies are lost. We never saw it beside a game. In the test named under [the first entry](https://bengoldfeder17.github.io/Emerald/known-issues/#memory-limit) it was mostly GPU memory that was refused first, and the engine ended. Since 1.3.2 Muse, Mistral 5 and Cascade-3 go on in this case: writing gets slower, or a chat that finds no room to grow waits or ends alone. We tested that with simulated refusals, not with a game.
- **Until then:** wait until the replies are done, or click Stop Emerald, before you start a program that needs much GPU memory.

### <a id="mistral5-new-text"></a>Mistral 5 needs some seconds before it answers new text
- **Affects:** Mistral 5 on 64 GB laptops
- **What happens:** the first word comes after about 3.9 seconds for 600 to 1,000 tokens, 4.6 for 2,000, 6.3 for 8,500 and 17.6 for 57,000, because a large part of the model is read from RAM and the SSD. Another question about the same document in a new chat takes 0.6 to 1.2 seconds when it is short (under 64 tokens); a longer one took about 3 seconds during development.
- **Until then:** ask further questions in the same chat. For prompts that change often, use another model.

### <a id="mistral5-reread"></a>Mistral 5 can read a document again for each question when RAM was short at its start
- **Affects:** Mistral 5, when little RAM is free before it is loaded (in our test 13.4 GB)
- **What happens:** the engine keeps places in the text it has read, from which it can go on. How many it may keep is decided when the model is loaded, by the RAM that is free then. With 13.4 GB it was 3 instead of the usual 24, too few for the four conversations it holds. Another question about a document of 660 to 8,400 tokens then had all of it read again: the first word came after 3.1 to 5.9 seconds instead of about 1. As we read the code, that stays so until the model is loaded again, also when more RAM is free later. Of our last 193 starts of Mistral 5 three got fewer places than usual. 1.3.2 does the same.
- **Until then:** close large programs, then stop and start Emerald. You can see it on the Logs page: at the start stands a warning such as `3 checkpoints for 4 slots (limited by host RAM)`.

### <a id="mistral5-pictures"></a>Mistral 5 needs some seconds for each picture
- **Affects:** Mistral 5 with image input or DeskDive
- **What happens:** a new picture of 1,024 x 640 takes 3.5 seconds to the first word, one of 1,920 x 1,200 takes 5.1 to 5.5. The first request after a start, with a long system prompt and a picture, takes 7.5 to 7.6.
- **Until then:** use Qwen4 for pictures and for DeskDive (`-DeskDiveModel qwen4`).

### <a id="mistral5-pauses"></a>Mistral 5: running replies slow down while another prompt is read
- **Affects:** Mistral 5 with several requests at once
- **What happens:** while a prompt is read, the other replies write at a tenth to a third of their speed, with pauses of up to about a second. When the thinking of a reply reaches its limit (half of a small `max_tokens`) while another prompt is read, its answer begins when the part that is being read is done. In a test with four prompts of about 17,000 tokens and `max_tokens` 128 the longest such wait was 3.9 seconds. Until 1.3.2 the answer could also wait for the next prompt; with 1.3.0 it was 16 and 28 seconds. In a test during development, with 62,000 tokens and two replies, the prompt's own answer began after 44 to 54 seconds instead of 29 alone. A new short request waits until a part of up to 32,768 tokens is read, about 20 seconds.
- **Until then:** send long prompts when nothing else is running, or use Qwen4 for several requests at once.

### <a id="mistral5-late-system"></a>Mistral 5 follows a system message badly when it comes right after a tool's result
- **Affects:** Mistral 5 in agent programs that send hook output, token counts or new rules as system messages in the middle of a chat
- **What happens:** in our test the model kept to such a rule in 4 of 20 replies; it kept to it in 17 of 20 when the same words were sent as the user's text. When such a message forbade every tool, the model still called one by itself in 12 of 21 replies, and in 5 of 20 after Emerald had asked whether it meant a call it had written as text. The second reply took 8 to 45 seconds in our test, because the model thinks again. In 19 of 60 replies it also skipped its thinking. And when it makes several calls at once, the first one can still arrive as text (2 of 60). Keep the confirmation of your program on for tools that change things: it is the safeguard, not the question.
- **Until then:** put lasting rules into the system prompt at the start of the chat. For one widely used program there is a setting that sends these messages as the user's text: see [the page about Mistral 5](https://github.com/BenGoldfeder17/Emerald/blob/main/docs/models/mistral5.md#chat-format).

### <a id="mistral5-tool-stream"></a>Mistral 5 sends a tool call only when it is complete
- **Affects:** Mistral 5 in programs that show a tool call while it is being written
- **What happens:** the server checks the arguments first and then sends the whole call, so a call with faulty arguments is never sent. With 1.2.0 the arguments arrived while the model wrote them. While it writes a long file through a tool, your program now shows nothing new until the file is done.
- **Until then:** wait, or look at the request in Emerald's console under Requests, which shows the end of the unfinished call. The other models send the arguments as they write them.

### <a id="mistral5-repeat"></a>Mistral 5 and Cascade-3 can word an answer differently when they have read part of the prompt before
- **Affects:** Mistral 5 at temperature 0; Cascade-3 too, where we saw it in requests with a fixed seed
- **What happens:** the engine keeps what it has read and goes on from there. The rest is then calculated in other pieces than in one read of the whole, and rounds differently. So the answer can differ when the start of the prompt (a document or a long system prompt) was read before for another request, or when a chat goes on after a restart. A program that holds much of the GPU's memory can have the same effect: the prompt is then read in smaller pieces. On Cascade-3 we saw it in 3 test requests, when the start of the same prompt had been read before. One case on Mistral 5 gives wrong answers, not only other words: chats that 1.3.0 or older saved with `"kv": "int8"`, if the setting is `fp8` again now. The installer always sets `fp8`.
- **Until then:** for questions about a document, set `"prompt-cache-tail": 0` in the model's entry; each new question then reads the document again. `"prompt-cache": 0` covers chats and system prompts too, but every turn then waits for the whole chat: 6 seconds instead of 2 in our test with 1,800 tokens on Mistral 5. Cascade-3 has both settings too; we did not try them there for this. If you ever had `int8` on Mistral 5, empty the saved chats once with Mistral 5 loaded, in PowerShell: `Invoke-RestMethod -Method Post -ContentType application/json -Body '{}' http://127.0.0.1:8080/v1/cache/clear`

### <a id="mistral5-cpu"></a>Mistral 5 leaves little memory free
- **Affects:** Mistral 5 on 64 GB laptops
- **What happens:** free Windows memory fell to 5.1 GiB in our tests, and another large program can make a request wait. While it writes, and for a minute after the last request, Mistral 5 also fills nearly all of the GPU's memory (up to 34.9 of 36.5 GiB) with experts, which makes it faster. It makes room when another program wants some, but not always at once: in a test a program took 4.5 GB in that minute, about 1.8 GiB of it went to Windows' RAM until that program ended, and one request had to wait 3 seconds. When a program took 6 GB while Mistral 5 was writing, the reply stood still for up to 2 seconds, was back at its usual speed after about 10 seconds and kept it; no restart was needed. What Windows moved to its RAM was the other program's memory, not the model (one run each while writing and between two replies). While it writes, Mistral 5 uses 2 to 3 CPU cores; the other models use less than one.
- **Until then:** close large programs first, and leave image input off if you do not need it. Wait a minute after the last answer, or stop Emerald, before you start a game or another program that needs much GPU memory.

### <a id="cascade3-edits"></a>Cascade-3 does not always return an edited file exactly
- **Affects:** Cascade-3, most of all with thinking off
- **What happens:** asked for three one-line edits in each of two files with thinking off, it changed one line too many in the first, and in the second made one of the three edits and changed a comment. This is the model itself: NVIDIA's original goes wrong at the same places. With thinking on it made all requested edits in four test tasks, but in two of them it also changed a comment or a help text.
- **Until then:** leave thinking on for edits and compare the result with the original, or edit files with another model.

### <a id="cascade3-tools"></a>Cascade-3 thinks before it uses a tool, even when you turn thinking off
- **Affects:** Cascade-3 with requests that offer tools
- **What happens:** without thinking this model makes up the tool's result: it left out the call in 27 of 47 test requests that needed one, with thinking in 2. (In a chat that already holds a tool's answer it happens with thinking too: see the next entry.) So the server keeps thinking on, which takes about 60 more tokens. With `max_tokens` below 128 a short ready-made thought takes its place; it then called a tool that was not needed in 4 of 67 requests, with its own thinking in 1.
- **Until then:** leave 128 tokens or more in `max_tokens`. A call that does not fit gives an empty reply whose `finish_reason` is `length`.

### <a id="cascade3-follow-up"></a>Cascade-3 can make up an answer instead of calling a tool again
- **Affects:** Cascade-3 in chats that already hold a tool's answer, also with its usual thinking
- **What happens:** you ask for the price of one share, and the model calls the tool and answers. Then you ask "Microsoft?", and it can name a price without a new call. We tested nine such follow-up questions that needed a tool, six times each: 11 of the 54 replies came without a call, most of them with a made-up result, and 5 were empty. The test was made with 1.3.0 and without the chat API; it was not repeated since.
- **Until then:** look whether your program shows a call before you trust such an answer. For chats with several tool calls in a row use another model.

### <a id="cascade3-calls-in-blocks"></a>Cascade-3's tool calls can come as text behind a block that shows other code blocks
- **Affects:** Cascade-3, when it shows a text with code blocks of its own, for example a README, and calls a tool in the same reply
- **What happens:** the model puts such a text into a code block too. When that outer block is marked with three backticks like the ones inside, the first inner block ends it, and its last line opens a new block. By the rules of Markdown the reply is then still inside a code block. Emerald takes the calls behind it for an example: they arrive as text, and your program does not run them. The same happens when the model forgets to close a code block. When the outer block has four backticks or `~~~`, all calls arrive since 1.3.2. We tried this with made-up replies, not with the model.
- **Until then:** ask for the call again without the text, or ask the model to put four backticks around such a text.

### <a id="tool-tags-in-files"></a>A file that shows a complete tool call cannot be written through a tool
- **Affects:** both Qwen4 models and Cascade-3, when a program lets them write files
- **What happens:** these models write a tool call between tags. Emerald knows that a text in the call has ended when `</parameter>` is followed by `</function>` or by `<parameter=`. So the text itself cannot contain these tags one after the other. This matters only for files that show such a call, for example a description of the format. When we asked Qwen4 for such a file, it left out the last character of `</function>` in six of six replies. For Cascade-3 this was only read in the code. When a model leaves out a tag itself, a line such as `<parameter=append>` can also end up in the file. In our test with 6,000 made-up calls that lacked one tag line, this happened in 1,388 (with 1.3.0 in 2,768 to 3,765); none of the 368 real replies of Cascade-3 that we read lacked one. A misspelled tag does the same: in 2 of 130 other test requests Cascade-3 misspelled the tag behind the last value, and the name of the file ended in tag text. A field that a tool accepts without naming it can still get the tag and the text of the next field when Qwen4 leaves it empty. In a request that offers tools, an answer that ends in an example of such a call, on lines of its own and outside a code block, is taken for a broken call, and its end is written again once.
- **Until then:** ask for the example with a word between the two tags, or put it into the file by hand. In an answer, ask for the example in a code block.

### <a id="seven-required"></a>A tool with seven or more required fields has to be filled in the listed order
- **Affects:** all models, with tools that have seven or more required fields, or such an object inside a field
- **What happens:** up to six required fields can be written in any order. From seven on they have to come in the order in which the tool lists them. If the tool also allows other fields, a model that begins with a later one can write on until the token limit.
- **Until then:** mark at most six fields as required, or list them in the order in which a person would fill them in.

### <a id="cascade3-copy"></a>Requests slow each other down while one copies a file
- **Affects:** Cascade-3 and Qwen4 with several requests at once
- **What happens:** the requests share the GPU. During development, three replies of Cascade-3 ran at 33 to 35 tokens a second each instead of 44 to 46 while a fourth request returned a file. Replies that are done before the file end sooner than in 1.2.0; longer ones end at the same time, and the file takes about twice as long (16 seconds instead of 7.5 for 2,309 tokens). With Qwen4 the file took 10.5 to 11.3 seconds instead of 7.1 to 7.5.
- **Until then:** send the request for the file alone when it has to be quick.

### <a id="muse-long-reads"></a>Muse needs minutes to read very long documents
- **Affects:** Muse, above all with 1M context
- **What happens:** a first read of 66,000 tokens takes 24.0 seconds and one of 190,000 takes 102.2, or 127.2 with the 1M setup, which reads more precisely. One of 840,905 tokens took 21 minutes. A follow-up in the same conversation starts after 0.5 seconds at 190,000 tokens. While other replies are written, a long read takes 12 to 18% longer than before 1.3.2, because those replies now go on more evenly. They still slow down: beside a text of 31,000 tokens two replies wrote 8.6 tokens a second each, and 26 when nothing was read. With several long texts at once, a reply that reaches its limit on thinking can stand still before it goes on, because the last part of a text is read in one go: up to 3.1 seconds in our tests with four and six texts of about 17,000 tokens. With 1.3.2 it was up to 4.8 seconds with four texts and 14.9 with six.
- **Until then:** use Qwen4 for very long documents: 949,417 tokens in 194 seconds. Or send a long document to Muse when nothing else is running.

### <a id="long-chat-save"></a>A very long chat is saved only while enough RAM is free
- **Affects:** Muse with the 1M context; in the same way, but with much smaller chats, Mistral 5 and Cascade-3
- **What happens:** Emerald saves a chat on the disk, so that it goes on after the model was unloaded or Emerald was started again. For that these models need free RAM for the whole chat and about 5 GiB more. A Muse chat of 656,000 tokens needs about 9.5 GiB, and one of 1M about 12.5. With Muse loaded, our laptop with 64 GB had 8.4 to 12.8 GiB free, depending on what else was open. So a chat near 1M is often not saved there. Without enough RAM the chat goes on while the model stays loaded, but after an unload the next question reads all of it again, which can take 15 minutes and more. Stop Emerald ends everything at once: a chat that was not saved yet is then read again as well.
- **Until then:** close large programs before a very long chat, and wait some seconds after its last reply before you click Stop Emerald. The Task Manager shows how much RAM is available; what it calls GB is GiB here.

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

### <a id="changed-replies"></a>Some requests get other replies than with an older version
- **Affects:** all models: requests with tools, with documents, pictures or video, with a JSON format, `script-filter` or a `thinking_temperature` at a temperature above 0, about long documents on Qwen4, with shortened tool output on Qwen4 and Mistral 5, with earlier thinking, with `tool_choice` set to `none`, or with the seed -1
- **What happens:** new in 1.4.0: some pages of scanned PDF files are now drawn and read whole: scans in the JBIG2 format, in strips, in layers or with a mask, and pages that hold only drawn lines. Each such page takes about as many tokens as a scan (about 3,000 for an A4 page with Qwen4, 4,000 with Muse). Gray pictures with more than 8 bits a pixel reach the model with their shades, and a Word text no longer has the reading of a Japanese word in front of it. In a chat in which a tool call got no result, or a result came late or apart from the others, the results follow the order of the calls, and Muse sees the right tool names. Over `/v1/responses`, an earlier picture, video or file that a program names only by a `file_id` becomes a note in the prompt instead of an error, so the chat goes on. When Mistral 5 writes a tool call as plain text, Emerald asks it once whether it means the call, and you get the second reply. A tool call of Qwen4 with an empty value arrives whole; before, the next field could end up in that value. Cascade-3 answers a short question that is sent again beside another reply without mixing up its details. Qwen4 and Cascade-3 no longer go on behind an answer that ends in a code span over two lines. With a temperature above 0 and a fixed seed, an answer that is held to a format, or written with `script-filter` switched on, can differ from the first place where a word was refused. So can an answer with a `thinking_temperature` that is not the same as `temperature`. On Qwen4 and Mistral 5 a chat that now goes on from a kept place, where an older version read the text again, can word its answer differently or name another point, also at temperature 0. In our test on Qwen4 this happened in 2 of 4 such chats; the other 34 answers were the same. In 1.3.2 and 1.3.1: Office files saved as "Strict Open XML" reach the model with their text. Stray tabs before some Word paragraphs and Japanese reading hints in Excel cells are gone. An Office file without text says so. Tools that a program sends with `inputSchema` over `/v1/responses` reach the model with their fields. Tool calls of Cascade-3 behind a closed code block arrive as calls and no longer as text. When Muse writes out a tool call inside its thinking, it can no longer put another tag directly behind it, so what follows can differ. With a context of 1M, Muse could word its answer differently when the same question was asked again; now it stays the same. Stray closing tags at the end of a Qwen4 answer are also left out when they come with Windows line ends. Qwen4 reads a picture with a transparent background as on white paper, so white writing on such a background can no longer be read. Earlier thinking that a program sends back as `reasoning` is read by the model. `seed: -1` gives another reply each time. Some scanned pages and some Word, Excel and PowerPoint files reach the model in another form, for example with dates instead of numbers, with formulas, or turned upright. The others came with 1.3.0: with `tool_choice: "none"` the model still sees the tools, followed by the sentence "Do not call tools on this turn. Answer directly."; a call it writes all the same arrives as text. From PDF, Word and Excel files it gets more: filled-in form fields, text boxes, tables inside tables, and empty cells in their place. A video gives the picture that was on the screen at each moment, so a recording with uneven frames, as phones and screen recorders make them, gives other pictures.
- **Until then:** nothing has to be done. If you compare replies with stored ones, store them again. The release notes of [1.4.0](https://github.com/BenGoldfeder17/Emerald/releases/tag/v1.4.0) and [1.3.0](https://github.com/BenGoldfeder17/Emerald/releases/tag/v1.3.0) list the other changes.

### <a id="pictures-read-again"></a>Some saved chats are read again once after an update
- **Affects:** chats on the disk with pictures, scanned pages, documents, tools or earlier thinking
- **What happens:** a saved chat goes on up to the first place that 1.4.0 reads differently than the version before, and the rest is read again with your next message. From 1.3.2 it can be, for example, a PDF page that is drawn now, a gray picture with more than 8 bits a pixel, or a Word text with the reading of Japanese words. It can also be a chat with tools in which a call got no result, a message stands between two results, a result came a round late, or the calls of one turn came in several messages. Chats whose results stand together right behind the one message with their calls stay as they were. From 1.3.0 it can also be a transparent picture on Qwen4, some scanned pages, some Word, Excel and PowerPoint files, or earlier thinking that a program sends as `reasoning`, as well as chats whose program sends its tools with `inputSchema` over `/v1/responses`. From 1.2.0 it is also every picture and more documents: since 1.3.0 Emerald recognizes pictures in another way and gets more text from documents. It happens once, and once more if you go back. That documents, tools and `reasoning` have this effect was read in the code or seen in the prompts, not tried on a model.
- **Until then:** nothing has to be done; the first answer in such a chat takes longer.

### <a id="settings-by-hand"></a>Some settings can only be changed in the file
- **Affects:** people who change settings on Emerald's web page
- **What happens:** the page can now change `basalt_config.json`, by hand or through its assistant Salty. It cannot change who may use the server (its address, allowed hosts, folders for pictures), which programs it starts, and switches for finding faults, not even with an API key. Since 1.3.2 it also takes no new path on another computer (`\\server\share`), for models and for saved chats alike; one that is already in the file keeps working. Without an API key only a browser on this computer that opens the page as `localhost` or `127.0.0.1` can read or change the file. A change takes effect at the next start. When the installer writes the file anew, comments (`//`) you wrote into it are only in the `.bak-` copy beside it. After an update into a new folder they are only in the old folder's file. If you set `vision` in the file to `cpu` or to the number of a graphics card, the image encoder runs as a program of its own. If that program ends and cannot be started again, every request ends without an answer, texts too, until it can. We tested that with a made-up fault only.
- **Until then:** open `basalt_config.json` with a text editor for these settings, then stop and start Emerald. For `vision` write `"dynamic"`, as the installer does. Write each backslash of a path twice: `"\\\\server\\share\\model.basalt"`. A mapped drive such as `Z:` can be set on the page.

### <a id="open-network"></a>Without an API key, other devices can use Emerald
- **Affects:** people who open Emerald to their network (`"host": "0.0.0.0"`) or put it behind a proxy or a port forward, without an API key
- **What happens:** every device that reaches the server can use the models, and a request for another installed model loads it. Since 1.3.2 it can no longer read the log, the recent requests with their texts or the settings. It can no longer pause the server, load or unload models with the controls, clear the request list or the saved chats, change the prices or reset the totals either, unless `"network-control"` is `true`. Behind some proxies and port forwards a visitor looks like this computer, and then can do all of that and change settings too. The configuration the installer writes answers only on this computer.
- **Until then:** start the server with a key when you open it (`bin\basalt.exe serve --config basalt_config.json --api-key-file FILE`, with the key in the first line of the file). To open only the interface for programs, add `--web-port 8081`: other devices then reach the models, but not the page and its controls. If you want other devices to control the server without a key, as in 1.3.0, set `"network-control": true` under `"server"`: on the web page's settings (the cogwheel), on this computer, or in `basalt_config.json`. Then stop and start Emerald.

### <a id="one-model"></a>With several models installed, one is loaded at a time
- **Affects:** servers with more than one model
- **What happens:** a request for another model waits 6 to 11 seconds for the change, to Mistral 5 about 17 (measured on 25 December 2026 with a build of 1.3.1), and for replies that still run. Up to eight later requests for the loaded model go first in the first 15 seconds of that wait, if it has just given short replies; one that turns out long still runs to its end. Conversations shorter than 2,048 tokens are read again after a change.
- **Until then:** make the model you use most the home model (`-HomeModel qwen4`) and send requests for one model together.

### <a id="port-8080"></a>If another program takes Emerald's port after the installation, Emerald does not start
- **Affects:** computers where another program uses the port in `basalt_config.json`
- **What happens:** the Start Emerald window names the program and says what to do. Emerald does not move to another port by itself.
- **Until then:** close that program, or change `"port"` under `"server"` in `basalt_config.json`. The installer keeps the change.

### <a id="pdf-drawings"></a>Drawings beside text on a PDF page, and the later pages of some long scans, do not reach the model
- **Affects:** PDF files, with every model that reads images
- **What happens:** a page that has text gives its text and, when it has under 200 characters, its large picture. Charts and lines drawn on it, and a signature or stamp put over a scan, are not seen. In some flyers and print files the letters themselves are drawn as lines. When such a page also holds a picture of 64 x 64 pixels or more, such as a logo, the model gets only that picture, and nothing says that the text is missing. Some scans, such as those in the JBIG2 format of many office scanners, have to be drawn before the model can see them. Such pages fill at most half of the model's context: with the usual 262,144 tokens these are the first 33 of a request with Qwen4, 31 with Muse and 42 with Mistral 5, and half as many with 131,072. With 1M they are up to four times as many, as far as two minutes of drawing for a file allow. The model is told how many more there are. A picture that is stored in one printing ink can arrive as a negative. We tested all this with files made for the test, not with files from a scanner.
- **Until then:** send such a page as a PNG or JPEG picture. To have later pages of a long scan read, send the file with those pages alone (`pages` in the API, or a shorter PDF).

### <a id="office-files"></a>Some parts of Office files do not reach the model
- **Affects:** Word, PowerPoint and Excel files that are sent to a model
- **What happens:** only text is read, so pictures in these files are left out. Footnotes, endnotes, comments, page headers and footers of a Word file do not reach the model either, and nothing says so. Signs from the fonts Symbol and Wingdings and formulas on slides are lost. Excel values arrive as they are stored: 25% as 0.25, and an amount without its currency.
- **Until then:** where the look matters, send the file as a PDF.

### <a id="video"></a>Video input is a separate download
- **Affects:** both Qwen4 models and Muse
- **What happens:** the installer fetches FFmpeg (57 MB) only when you ask for it with `-WithVideo` or in the advanced settings. We tested MP4 clips of up to 60 seconds with Qwen4 and up to 10 minutes with Muse, and recordings made in a browser (WebM). Muse needs long for them: 49 seconds to the first word about a clip of one minute, where Qwen4 took 6, and 4 minutes about a clip of five minutes in full HD. A clip of ten minutes in 4K took seven and a half minutes beside a running reply. The long clips were made for the test, not recorded with a phone. Emerald refuses clips that are longer than 10 minutes or larger than 1 GiB. A phone that records 4K at 50 Mbit/s fills 1 GiB in about 3 minutes.
- **Until then:** run the installer again with `-WithVideo`, or send single frames as pictures. For a quick answer about a clip use Qwen4. Cut a clip that is too long, or save it with a smaller picture.

### <a id="benchmark"></a>No community benchmark row for Mistral 5 on a 64 GB laptop
- **Affects:** `basalt-bench --community` with Mistral 5
- **What happens:** a row needs the whole model in memory, so that rows can be compared. On a 64 GB laptop part of Mistral 5 stays on the SSD, so the benchmark stops after loading and prints the command that works instead.
- **Until then:** run that command and post its table with your hardware in a [Benchmarks discussion](https://github.com/BenGoldfeder17/Emerald/discussions/categories/benchmarks).

### <a id="second-gpu"></a>Only the N1X's own GPU is supported
- **Affects:** computers with a second NVIDIA GPU
- **What happens:** a separate RTX card cannot run Emerald. The installer looks for the N1X's own GPU and writes its number into the configuration. We had no computer with two GPUs to try this on.
- **Until then:** if it picked the wrong one, set `gpu` in each model's entry to the number `nvidia-smi` shows for the N1X.

### <a id="old-uninstaller"></a>The uninstaller of 1.3.0 or older also removes the new version's shortcuts
- **Affects:** people who updated into a new folder and then uninstall the old one
- **What happens:** the old uninstaller deletes the entries in the Start Menu by their names, and the start with Windows, although they belong to the new version by then. The models and settings of the new version stay. Since 1.3.2 the uninstaller leaves the shortcuts of another folder alone.
- **Until then:** delete the old folder in File Explorer. If it happened already, run the installer of the new version again; with `-Autostart` if Emerald started with Windows.

### <a id="english-only"></a>The installer is in English only
- **Affects:** people who do not read English
- **What happens:** its questions and messages are in English. Yes and no can also be typed in several other languages. It was not tried on Windows in another language.
- **Until then:** answer with y or n, or give everything on the command line with `-NonInteractive`.

## Not tested yet
It may work. We have not seen it.

### <a id="deskdive"></a>DeskDive controlling a desktop
- **Affects:** DeskDive with every model that reads images
- **What happens:** its self-check and its connection to Emerald were tested, but no click or keystroke. What each mode asks you to confirm was read in its source; in the mode `standard` it does not ask before a click aimed by position on the screen.
- **Until then:** keep the mode the installer sets (`step_confirm`: every action waits for you), and try it first where nothing important is open. Esc twice stops it.

### <a id="other-laptops"></a>Laptops other than our test laptop
- **Affects:** N1X laptops with 32, 96 or 128 GB, and other GPU shares
- **What happens:** all our figures come from one HP OmniBook X 14 with 64 GB. Smaller GPU shares, down to 12 GB, were only imitated on it. For shares of 12, 16 and 24 GB the engine's own plan says that every setting the installer chooses starts. From a share of 48 GB, or 40 GB of RAM beside it, the installer sets more conversations at once and larger caches; these numbers were worked out, not tried. Where the GPU's share does not hold all of Qwen4, its wording at temperature 0 can differ from ours, because the CPU rounds differently; over Basalt's test the accuracy is the same.
- **Until then:** if a model does not start or Windows runs short of RAM, lower `max-running` or `conversation-cache-mib` in `basalt_config.json`; the installer keeps your changes. You can help: `bin\basalt.exe doctor --report` prints what we need to know from such a laptop, without private data, as a short text for [Discussions](https://github.com/BenGoldfeder17/Emerald/discussions). Your [benchmark run](https://github.com/BenGoldfeder17/Emerald/discussions/categories/benchmarks) helps too.

### <a id="company-networks"></a>Installing on a company network
- **Affects:** networks with a proxy that needs a sign-in, or that replace website certificates with their own
- **What happens:** the installer now signs in to a proxy and uses the certificates installed in Windows. Both were tested with a stand-in on our laptop, not on a real company network. A proxy that is reached by `https://` or `socks://`, or that accepts only Digest sign-in, is not supported.
- **Until then:** if it fails, install over another network, or follow "set it up by hand" in the README and pass your downloaded models with `-Source`.

### <a id="unsigned"></a>Computers that block unsigned programs
- **Affects:** Smart App Control, company application control and Group Policy
- **What happens:** Emerald's programs and scripts are not code-signed. "More info", then "Run anyway" works where Windows only warns. Smart App Control, when on, blocks the downloaded `Install Emerald.cmd`, and can block the programs. The installer says when it sees such a block, but this was not tried on a protected computer.
- **Until then:** on your own computer you can turn Smart App Control off (Windows Security, App & browser control), which protects every program less, or not use Emerald with it on. With recent Windows updates you can turn it on again without reinstalling Windows; Microsoft says that a reset of the PC is still needed when optional diagnostic data is off. On a company computer, ask the IT department.

### <a id="accuracy"></a>Accuracy on very long texts, and of tool calls
- **Affects:** all models; most of all Cascade-3
- **What happens:** the published accuracy comes from conversations of up to about 31,000 tokens, Cascade-3's from 13 texts of up to 16,384. Its figures do not compare with those of the other models, which come from a larger test. We sent 58 requests with tools to each of the five models, once with its usual thinking and once with thinking turned off. Every call was valid, and 55 to 58 of the 58 requests got exactly the right calls. Longer work with many tool calls in a row was not measured.
- **Until then:** compare what matters with the source, and let your program ask you before a tool deletes or overwrites something.
