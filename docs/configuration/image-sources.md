# Image sources

A request names an image as a `data:` URL, `http(s)` URL, `file:` URL or path. What the server reads depends on whether the request is
from this machine. A [document](documents.md) named by URL or path follows the same rules.

| Source | From this machine | From anywhere else |
|---|---|---|
| `data:` URL | yes | yes |
| `http(s)` URL | yes, any host | only a host named with `--image-url-host` |
| path or `file:` URL | yes, any file the server's user can read | only under a directory named with `--image-dir` |

Limits for every source: 32 MiB and 64 megapixels per image, 60 s per read, regular files only, 1 GiB of files per request.
Videos follow the same rules, with 1 GiB per video and per request.

**Gray pictures with more than 8 bits a pixel** (TIFF, PGM): the model gets 8 bits, with the shades a screen shows. White is the end
of the file's scale: 65535 with 16 bits, 4095 with 12, 1.0 in floating point. Values that stay between 0 and 255 are taken as they are. Where
values begin below zero, go beyond 1.0 in floating point or fill less than a sixteenth of the scale (a camera's 12 bits stored in 16), the
brightest value of the picture is white, because most of it would be black otherwise. A single value far away from all others (a hot
pixel, the -9999 of a map without data there, what GDAL's tag names) does not count for this; it becomes black or white itself.

**Earlier pictures, videos and documents:** chat programs send the whole conversation with each request. What an earlier turn holds
and can no longer be read (a deleted file, an expired link, bytes that do not decode) is replaced in the prompt by a note, and the
server logs a warning: `[image omitted: it could not be read]`, `[video omitted: ...]` or `[document "NAME" omitted: ...]`. A chat that
goes on with a model without image input, or where video cannot be read, gets `[image omitted: images cannot be read here]` or
`[video omitted: videos cannot be read here]` in the same way. What the turn being asked holds (the last user message, or
the tool results that end the conversation; a system message after them changes nothing) gets the error, and so does a system prompt.
A source the policy above refuses gets the error in any turn; a file that is gone from an `--image-dir` directory, and an allowed URL
that now redirects, count as no longer readable, not as refused. The prompt changes where the picture was, so the engine reads the
conversation again from there (or from an earlier point its cache can return to), once; later turns reuse it again.

**This machine** means a loopback peer with no forwarding header, no non-local `Host`, and no `Origin` or `Sec-Fetch-Site` other than
`none` (any web page counts as remote, including the server's own page). `--image-remote-only` makes every request remote.

- `--image-url-host HOST[:PORT]`: exactly that host. A name must resolve only to public addresses. An IP address is taken as written, so
  `192.168.1.20:8000` works for a machine on the network.
- `--image-dir DIR`: the resolved path must stay under `DIR`, after symlinks and `..`.

**Forwarders:** anything on this machine that passes on other people's requests (nginx by default, `ssh -L`, `socat`, LiteLLM and similar)
makes them look local. Set `--image-remote-only` there. Caddy, Apache, Traefik and `tailscale serve` add forwarding headers.

**Shared machines:** local requests read files as the server's user. Set `--api-key` there.

**Containers:** a published port's clients look remote. Use `data:` URLs, or the two flags.
