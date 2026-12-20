# PLAN: audio transcript cache + YouTube blocks

Status (27 Nov 2026): **built and tested locally, not deployed or committed.**

| Item | State |
|---|---|
| Database table + `touch` function | **Applied** to the live database (service role only; round trip checked with a throwaway row, then removed) |
| Part 1, service and web app | Done |
| Part 2 fixes 1–4, 6, 7 | Done (sticky IP, retry, cookies only for age limit, weekly yt-dlp update, real error lines) |
| Not done | Job + polling design for long requests (separate work). `YT_COOKIES_WITH_PROXY` comparison to review after a week |
| Not verified | Real YouTube downloads through the proxy (needs the deployed service) |

Deploy order: service first, then the web app. Environment variables are optional: `YT_MAX_ATTEMPTS` (3), `YT_RETRY_DELAY_SECONDS` (2), `YT_COOKIES_WITH_PROXY` (0), `YTDLP_UPDATE_HOURS` (168, 0 = off).

Two parts:
1. A transcript cache for uploaded audio, keyed by the file's content, so the same recording is transcribed once whatever its name.
2. Why YouTube still refuses some downloads after the residential proxy, and how to fix it.

---

## Part 1 — Audio transcript cache

### Goal
When two students upload the same recording (same bytes, any file name), the second one gets the stored transcript in seconds: no upload, no transcription, no AI cost. Summaries are reused too when the language matches.

### Key: the file's SHA-256
- **Exact bytes only.** A recording forwarded on WhatsApp or Telegram, or downloaded from the same Drive link, is byte-identical, so it matches. A re-encoded or trimmed copy is not.
- **Name, title and upload date never take part.** The title stays per student and is only used for the PDF.
- Matching re-encoded copies would need an audio fingerprint (Chromaprint). Not worth it now; revisit if the cache hit rate is low and duplicates are known to be re-encoded.

### Where the hash is computed
| Place | Saves | Role |
|---|---|---|
| Browser, before upload | The whole upload (up to 100 MB on slow connections) | Fast path: ask the cache first |
| Service, while downloading | Transcription and AI only | Source of truth: the only hash ever written to the cache |

The browser hash is only used to **read**. Writes use the hash the service computed from the bytes it actually received, so a client can never attach a wrong transcript to a hash.

### Database table (same pattern as `youtube_transcript_cache`)
```sql
create table public.audio_transcript_cache (
  content_sha256 text primary key check (content_sha256 ~ '^[0-9a-f]{64}$'),
  byte_size      bigint not null,
  duration_s     integer,
  lang           text,                 -- detected transcript language
  transcript     text not null,
  summary        text,
  summary_lang   text,                 -- language the summary was written for
  char_count     integer generated always as (length(transcript)) stored,
  hit_count      integer not null default 0,
  created_at     timestamptz not null default now(),
  last_hit_at    timestamptz
);
alter table public.audio_transcript_cache enable row level security;  -- no policies: service role only
-- + touch_audio_transcript_cache(p_sha256) RPC, copied from touch_youtube_transcript_cache
```
Retention: forever (decided). Transcripts are small text.

### Service changes (`app.py`)
1. **`download_audio`** hashes the bytes in the same loop that writes them (`hashlib.sha256().update(chunk)`): no extra pass, no extra memory.
2. **New `GET /audio-cache?sha256=…`** → `{hit: true|false}`. Cheap lookup for the browser's fast path.
3. **`/audio-to-pdf`** gets an optional `sha256`:
   - `sha256` given **and** cached → skip download and transcription, build the PDF with the student's title. `url` may be empty in this case.
   - otherwise download as today, compute the hash, **check the cache again** (covers browsers that could not hash), and only then normalize/chunk/transcribe.
   - on success, store the row with the server hash. Errors and empty transcripts are never stored (same rule as YouTube).
4. **Summary reuse:** reuse it when `summary_lang` equals the language the student asked for; otherwise regenerate from the cached transcript and update the row (as the YouTube cache already does lazily).
5. **Same file twice at the same moment:** a small in-process map `sha256 → running task` lets the second request wait for the first instead of transcribing twice.
6. Log `cache=hit|miss|hit-after-download` on every job to measure the hit rate.

### Web app changes (`my-app`)
- `src/app/ai/[folderId]/page.tsx` → `handleUploadAudio`:
  1. hash the file in chunks with `hash-wasm` (streaming, keeps memory flat on phones up to 100 MB; Web Crypto would need the whole file in memory),
  2. ask `/audio-cache`,
  3. **hit**: skip the audio upload, call `/audio-to-pdf?sha256=…&title=…`,
  4. **miss** (or hashing failed): today's flow, plus `sha256` in the call.
- `src/utils/audioTranscription.ts` → `transcribeAudio` accepts an optional `sha256` and an empty URL.
- Progress text on a hit: "Cet audio a déjà été transcrit — préparation du document…"
- Changelog entry in `src/config/updates.json` (plain words: same recording = instant result).

### Privacy
Anyone holding the exact same file can get its transcript, which they could make themselves. A transcript is never served from a name, a title or a partial match. Course recordings are the normal case; a private recording uploaded once is only reachable by someone who already has that recording.

### Tests
- Same file under two names → second run is a hit, no upload, no Groq call.
- One byte changed → miss.
- Browser hash disabled → hit found after download.
- Wrong hash sent with a different file → no hit, and the row is written under the real hash.
- Summary in French cached, Arabic requested → transcript reused, summary regenerated.

### Effort
Service ~half a day, web app ~half a day, migration + RPC ~1 hour. Deploy order: migration → service → web app (the service ignores an unknown `sha256` until it is deployed, and the web app falls back on any error).

---

## Part 2 — Why YouTube still refuses some downloads

### What the data says (since the proxy went live, 9 Nov)
| | Count |
|---|---|
| Videos transcribed and cached | 72 (45 by audio, 27 by subtitles) |
| Refused by YouTube (`403` or bot check) | 7 |
| Other failures (service unreachable, internal error) | 8, not YouTube's doing |

Before the proxy (5–9 Nov), **55** downloads were refused by the bot check in five days. So the proxy **works**: about 9 in 10 YouTube jobs now succeed. The remaining refusals are intermittent, which points to *which exit IP* a job gets, not to the setup being broken.

### Likely causes (to confirm from the service logs)
1. **Rotating IP inside one job.** Most residential plans give a new IP on every connection. yt-dlp reads the video page from one IP, then downloads the audio from googlevideo, whose links are signed for the IP that requested the page. A different IP gets **`403`**. This matches the "Accès YouTube refusé temporairement" errors.
2. **Some exit IPs are already flagged** by YouTube (shared residential pools). Those get the **bot check**, and the job fails instead of trying another IP.
3. **Cookies used from many IPs.** The same YouTube account seen from hundreds of countries and IPs is a classic bot signal and can get the account flagged, which then makes every request fail.
4. **yt-dlp ages quickly.** It is unpinned in `requirements.txt`, so the image keeps the version from its last build. YouTube changes its player often; an old yt-dlp fails in new ways.

### Confirmed from the service logs (27 Nov)
- Proxy is on, but on the **rotating** gateway `gw.dataimpulse.com:823` **with no session id**: every connection gets a new IP.
- Refusals are the **bot check** ("Sign in to confirm you're not a bot"), on the subtitles step and on the audio step.
- **Retrying works:** the same videos refused at 14:59 and 20:19 on 24 Nov were transcribed a few minutes later, when the student tried again and landed on another IP.
- yt-dlp is **2026.10.26** (a month old); two failures on 25 Nov ended with yt-dlp's own "update with `yt-dlp -U`" message.
- The logged error is often hidden: the last 400 characters of stderr are filled by a harmless `RequestsDependencyWarning` (urllib3/chardet versions), so several failures show no reason at all.

### Fixes, in order
1. **Check the deployed state** (on the app server, read-only):
   ```bash
   docker logs <audio-container> 2>&1 | grep -E "\[startup\]|\[yt\]" | tail -40
   docker exec <audio-container> yt-dlp --version
   ```
   Expect `[startup] yt-dlp proxy enabled`. The `[yt]` lines give the exact YouTube error for each refusal.
2. **Sticky session per job.** Build the proxy URL per job with a session id, so the page, the subtitles and the audio all leave from the same IP. The format depends on the provider (usually a suffix in the proxy username, for example `-session-<id>` with a lifetime of 10–30 minutes). **Needed from you: the provider's name.**
3. **Retry with a new IP on a refusal.** On `403` or the bot check, retry up to 2 times with a fresh session id. Most flagged IPs then disappear from what students see.
4. **Try without cookies when the proxy is on.** Add `YT_COOKIES_WITH_PROXY=0|1` (default 0) and compare the refusal rate for a week. Keep the cookies for the rare age-restricted video.
5. **Keep yt-dlp current.** Either a weekly image rebuild, or `pip install -U yt-dlp yt-dlp-ejs` at container start.
6. **Show the real error:** run yt-dlp with `PYTHONWARNINGS=ignore`, and log the `ERROR:` lines of stderr instead of its last 400 characters.
7. **Log every attempt** (`session`, `attempt`, `outcome`, stderr reason, megabytes used) so the refusal rate and the proxy bill can be read directly.

The "server unreachable" and "internal error" failures are a separate problem: one HTTP request held open for up to 10 minutes. The fix is a job + polling design (start a job, poll its status), planned separately.

---

## Decisions (27 Nov)
1. **Provider: DataImpulse.** Sticky IP per job = add `sessid.<id>` to the proxy **username** on the rotating gateway `gw.dataimpulse.com:823`, after a double underscore, parameters separated by `;` (for example `login__sessid.<job>;sessttl.30`). `sessttl` sets how many minutes the IP is kept. A new `sessid` gives a new IP, which is what the retry uses. Docs: [session id](https://docs.dataimpulse.com/proxies/parameters/session-id), [types of connections](https://docs.dataimpulse.com/proxies/types-of-connections).
   - Implementation: parse `YT_PROXY` once, then per job rewrite only the username (append `;sessid.x` if it already has `__…` parameters such as a country, else `__sessid.x`). Never log the URL.
2. **Same file = same transcript for anyone: yes.**
3. **Retention: forever.** No cleanup job.
