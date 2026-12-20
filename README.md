# 八百屋 Boys

Website for [八百屋 Boys](https://yaoyaboys.com), a Mandarin podcast by Kalan and Mooly, two software engineers working in Tokyo and Fukuoka. We talk about life, careers, and tech in Japan.

Built with Astro and Tailwind CSS. Every page reads the podcast RSS feed at build time, so a new episode shows up on the next deploy. To replace the feed's show notes for an episode, add `src/data/episodes/<number>.md` with `episode: <number>` in the frontmatter.

## Development

Set `RSS_FEED_URL` to the podcast feed, then:

```sh
bun install
bun run dev
```

## Transcripts

Episode pages show a summary, chapters and a transcript that follows playback. Each episode's data lives in `src/data/transcripts/<number>.json`. `pipeline/transcribe.py` creates these files locally:

1. It downloads the episode MP3 from the feed.
2. [Breeze-ASR-25](https://huggingface.co/MediaTek-Research/Breeze-ASR-25) transcribes it with word timings, through faster-whisper.
3. WeSpeaker voice embeddings over 1.5 second windows are clustered into two voices, and each line gets the voice that speaks most of it.
4. Claude corrects the text in batches of 60 lines without merging or splitting them, then writes the summary and chapters.
5. Voices are matched across episodes, and Claude's reading of who addresses whom decides which voice is Kalan.

The pipeline needs [uv](https://docs.astral.sh/uv/), FFmpeg, a signed in [Claude Code](https://code.claude.com/docs/en/overview) CLI and the Breeze-ASR-25 weights converted to CTranslate2 at `~/.cache/podcast-cut/breeze-asr-25-ct2`. Every stage caches its output in `.context/pipeline/`, so a rerun only does what is missing.

```sh
cd pipeline
uv run python transcribe.py 15              # one episode on an idle GPU
uv run python transcribe.py --device cpu    # every episode without a transcript, on CPU
```

With `--device cuda`, the script waits before each episode until the GPU is idle. Two workers, one per device, can run at once and never take the same episode.

## Editing unpublished recordings

`pipeline/edit.py` tightens an assembled recording before it is published, then transcribes the edited audio:

1. Breeze-ASR-25 transcribes the raw recording, and Claude marks words to delete: the chatter and recording cues before the opening and after the goodbye, stutters and restarts, excess 然後、就是、那個, and sentences that only repeat a point.
2. MMS forced alignment times every word. Cuts start and end at the quietest point before a word onset, and pauses longer than 0.8 seconds shrink to 0.5 seconds without touching a word.
3. The edited WAV keeps the source format, with a 12 ms crossfade at every cut. It goes to `~/Downloads/Podcast-edited/` with a `.cuts.tsv` listing each cut, its reason and the removed text.
4. The edited audio runs through the transcript stages above. The result goes to `src/data/drafts/<rec>.json`, which the site does not load.

```sh
cd pipeline
uv run python edit.py ~/Podcast-assembled/未發布-rec24-退休.wav
uv run python edit.py --plan-only ~/Podcast-assembled/未發布-*.wav   # only write the cut lists
```

Once an episode is published from the edited WAV, copy the cached stages to its number so `transcribe.py` reuses them instead of transcribing the feed MP3 again:

```sh
for stage in asr speakers corrected summary; do cp .context/pipeline/$stage/rec24.json .context/pipeline/$stage/15.json; done
cd pipeline && uv run python transcribe.py 15
```

## TODO

- Fine-tune show notes
