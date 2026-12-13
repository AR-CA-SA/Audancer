"""
worker.py - speech recognition and video processing for Auto Speech Editor.

Everything that does real work lives here; the web server (app.py) only
receives uploads, starts edit_video() on a background thread and reports
progress to the browser. This module never imports Flask.

Processing pipeline (edit_video):

    1. transcribe_clips()  Faster-Whisper turns each clip's audio into words
                           with start/end timestamps.
    2. plan_cuts()         Decide what to remove: long pauses between words
                           and words/phrases that are immediately repeated.
    3. keep_intervals()    Invert the cuts into the stretches of footage
                           that are kept.
    4. build_segments()    Map those stretches back onto the source files.
    5. render_video()      Encode every segment with FFmpeg, then join them
                           into a single MP4 without re-encoding.

Timeline model
--------------
All clips are treated as ONE continuous timeline: clip 1 starts at 0 s,
clip 2 starts where clip 1 ends, and so on. Word timestamps, cuts and kept
intervals are all expressed in seconds on this global timeline. Only
build_segments() translates them back into "file X, from second A, for D
seconds", which is what FFmpeg needs.

Heavy libraries (faster_whisper, av) are imported inside the functions that
use them, so that the web server starts instantly and the cost is only paid
when an edit actually runs.
"""

import re
import subprocess
from pathlib import Path
from typing import Callable, NamedTuple

import imageio_ffmpeg


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# Path to the FFmpeg executable. imageio-ffmpeg ships its own static build,
# so users do not need to install FFmpeg system-wide.
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

# Faster-Whisper model size. "small" is downloaded from Hugging Face on first
# use and cached locally afterwards.
WHISPER_MODEL = 'small'

# (device, compute_type) pairs tried in order. CUDA (NVIDIA GPU) is tried
# first; if anything fails there (no GPU, missing CUDA/cuDNN libraries, ...)
# the whole transcription is redone on the CPU.
WHISPER_DEVICES = [('cuda', 'int8_float16'), ('cpu', 'int8')]

# Cut-planning parameters (all values in seconds unless stated otherwise).
PAUSE_PADDING = 0.15     # silence left on each side of a removed pause, so
                         # speech doesn't start/stop abruptly
REPEAT_LEAD_IN = 0.025   # repeat cuts end this long before the repeated word
                         # starts, so its first sound isn't clipped
MAX_REPEAT_WORDS = 8     # longest phrase (in words) checked for a repeat
MAX_REPEAT_GAP = 3       # a repeat only counts if the second occurrence starts
                         # less than this long after the first one ends
MIN_KEEP_LENGTH = 0.04   # pieces of footage shorter than this are dropped

# Rendering parameters.
MAX_FPS = 120            # the output frame rate is clamped to 1..MAX_FPS
VIDEO_ENCODERS = ['h264_nvenc', 'libx264']   # NVIDIA hardware encoder first,
                                             # CPU encoder as the fallback
ENCODER_QUALITY = {
    # Near-visually-lossless constant-quality settings for each encoder.
    'h264_nvenc': ['-preset', 'p6', '-rc', 'vbr', '-cq', '17', '-b:v', '0'],
    'libx264': ['-preset', 'medium', '-crf', '17'],
}


# ---------------------------------------------------------------------------
# Data types
#
# These are NamedTuples, so they behave exactly like plain tuples (they can
# be unpacked, sorted and serialised to JSON arrays) but their fields can
# also be read by name, e.g. word.start instead of word[0].
# ---------------------------------------------------------------------------

class Word(NamedTuple):
    """One recognised word, with times on the global timeline."""
    start: float
    end: float
    text: str      # as returned by Whisper, usually with a leading space


class Cut(NamedTuple):
    """A stretch of the global timeline to remove, and why."""
    start: float
    end: float
    reason: str    # "Pause" or "Repeat: <words>", shown in the browser


class Clip(NamedTuple):
    """A source video file and where it sits on the global timeline."""
    path: Path
    start: float     # global time at which this clip begins
    duration: float
    width: int
    height: int
    fps: float


class Segment(NamedTuple):
    """A piece of one source file to keep, in that file's own time."""
    path: Path
    start: float     # seconds from the beginning of the file
    duration: float


class EditResult(NamedTuple):
    """Everything app.py needs once an edit has finished."""
    video: bytes              # the finished MP4 file, held in memory
    cuts: list                # list of Cut, sorted by start time
    original_duration: float  # length of all clips together, in seconds
    edited_duration: float    # length of the edited video, in seconds


# A function that receives human-readable progress messages. app.py passes
# one that shows the message in the browser.
StatusCallback = Callable[[str], None]


# ---------------------------------------------------------------------------
# Cut planning (pure functions: no files, no models; easy to test)
# ---------------------------------------------------------------------------

def normalize_word(text):
    """Return a word reduced to its letters/digits, case-folded.

    Used to compare words regardless of case and punctuation, so that
    " Good," and "good" count as the same word. Pure punctuation such as
    "..." normalises to an empty string.
    """
    return re.sub(r'[^\w]', '', text.casefold())


def plan_cuts(words, total, threshold, remove_repeats):
    """Decide which parts of the timeline to remove.

    Args:
        words: list of Word, in timeline order.
        total: length of the whole timeline in seconds.
        threshold: silences longer than this many seconds are removed.
        remove_repeats: also remove immediately repeated words/phrases.

    Returns:
        A list of Cut sorted by start time. Cuts may overlap; that is
        handled later by keep_intervals().
    """
    cuts = []

    # --- Long pauses -----------------------------------------------------
    # Walk through the words, remembering where speech last ended. A gap
    # longer than `threshold` before the next word is cut, leaving
    # PAUSE_PADDING of silence at both edges. This includes silence at the
    # very start of the timeline (speech_end starts at 0).
    speech_end = 0
    for word in words:
        if word.start - speech_end > threshold:
            cuts.append(Cut(speech_end + PAUSE_PADDING,
                            word.start - PAUSE_PADDING, 'Pause'))
        # max() guards against words whose timestamps overlap.
        speech_end = max(speech_end, word.end)

    # Silence after the last word runs to the end of the timeline.
    if total - speech_end > threshold:
        cuts.append(Cut(speech_end + PAUSE_PADDING, total, 'Pause'))

    # --- Repeated words and phrases --------------------------------------
    # At each position i, look for a phrase of n words that is immediately
    # followed by the same n words ("I want to I want to ..."). Longer
    # phrases are checked first so that "I want to" wins over "I". When a
    # repeat is found, the FIRST occurrence is cut and the second is kept.
    if remove_repeats:
        i = 0
        while i < len(words) - 1:
            # The phrase and its repeat must both fit in the remaining words.
            longest = min(MAX_REPEAT_WORDS, (len(words) - i) // 2)
            for n in range(longest, 0, -1):
                first = words[i:i + n]
                second = words[i + n:i + 2 * n]
                first_norm = [normalize_word(w.text) for w in first]
                second_norm = [normalize_word(w.text) for w in second]
                is_repeat = (
                    all(first_norm)                    # no punctuation-only "words"
                    and first_norm == second_norm      # same words, same order
                    and second[0].start - first[-1].end < MAX_REPEAT_GAP
                )
                if is_repeat:
                    # Cut from just before the first occurrence up to just
                    # before the second one (never ending before it starts).
                    start = max(0, first[0].start - REPEAT_LEAD_IN)
                    end = max(first[0].start, second[0].start - REPEAT_LEAD_IN)
                    label = 'Repeat: ' + ' '.join(w.text for w in first)
                    cuts.append(Cut(start, end, label))
                    i += n          # continue right after the removed phrase
                    break
            else:
                # No repeat starts at this word (the for-loop ended without
                # `break`), so move on to the next word.
                i += 1

    return sorted(cuts)


def keep_intervals(cuts, total):
    """Turn a list of cuts into the list of (start, end) stretches to keep.

    Cuts are clamped to the timeline, overlapping cuts are merged, and kept
    pieces shorter than MIN_KEEP_LENGTH are dropped because they would only
    produce a flicker of a few frames.

    Example: total=10 with cuts [(2, 3), (2.5, 6)] -> [(0, 2), (6, 10)]
    """
    kept = []
    position = 0  # end of everything cut so far
    for start, end, *_reason in sorted(cuts):
        start = max(0, min(total, start))
        end = max(start, min(total, end))
        if start > position + MIN_KEEP_LENGTH:
            kept.append((position, start))
        position = max(position, end)
    if total > position + MIN_KEEP_LENGTH:
        kept.append((position, total))
    return kept


def build_segments(clips, intervals):
    """Map kept intervals of the global timeline onto the source files.

    A kept interval may span several clips, and a clip may contain several
    kept intervals, so each (clip, interval) overlap becomes one Segment.
    Segments come out in playback order (clip by clip, then by time).
    """
    segments = []
    for clip in clips:
        for start, end in intervals:
            # Overlap of the interval with this clip, in the clip's own time.
            local_start = max(start, clip.start) - clip.start
            local_end = min(end, clip.start + clip.duration) - clip.start
            if local_end - local_start > MIN_KEEP_LENGTH:
                segments.append(Segment(clip.path, local_start,
                                        local_end - local_start))
    return segments


# ---------------------------------------------------------------------------
# Media helpers (FFmpeg and PyAV)
# ---------------------------------------------------------------------------

def run_ffmpeg(args):
    """Run FFmpeg with the given arguments and return its standard output.

    Only errors are logged (-loglevel error) and FFmpeg never waits for
    keyboard input (-nostdin). If FFmpeg fails, a RuntimeError is raised
    containing the end of its error output.
    """
    process = subprocess.run(
        [FFMPEG, '-hide_banner', '-loglevel', 'error', '-nostdin', *args],
        capture_output=True,
    )
    if process.returncode:
        raise RuntimeError(process.stderr.decode(errors='replace')[-2000:])
    return process.stdout


def probe_clip(path, start):
    """Read a clip's duration, size and frame rate with PyAV.

    Args:
        path: the video file.
        start: where the clip begins on the global timeline.

    Raises:
        ValueError: if the clip has no audio track (there would be nothing
            to transcribe, and rendering maps the audio track).
    """
    import av  # imported here so the server starts without loading PyAV

    # Read everything while the file is open: PyAV stream objects must not
    # be used after the container has been closed.
    with av.open(str(path)) as container:
        video = container.streams.video[0]
        # Prefer the container's duration (in microseconds, av.time_base);
        # fall back to the video stream's duration (in stream time units).
        if container.duration:
            duration = float(container.duration / av.time_base)
        else:
            duration = float(video.duration * video.time_base)
        width, height = video.width, video.height
        fps = float(video.average_rate or 30)  # assume 30 fps if unknown
        has_audio = bool(container.streams.audio)

    if not has_audio:
        raise ValueError('Each clip must contain an audio track.')
    return Clip(path, start, duration, width, height, fps)


# ---------------------------------------------------------------------------
# Speech recognition (Faster-Whisper)
# ---------------------------------------------------------------------------

def transcribe_clips(files, language, report):
    """Transcribe every clip and lay the clips out on one timeline.

    Tries each (device, compute type) in WHISPER_DEVICES. If anything fails
    on the GPU, all clips are processed again from scratch on the CPU; an
    error on the CPU (the last option) is raised to the caller.

    Args:
        files: paths of the clips, in timeline order.
        language: Whisper language code such as 'en' or 'es', or None to
            let Whisper detect the language of each clip.
        report: StatusCallback for progress messages.

    Returns:
        (words, clips, total): all words with global timestamps, a Clip for
        each file, and the total timeline length in seconds.
    """
    from faster_whisper import WhisperModel  # heavy import, see module docs

    report('Loading speech model (first run downloads it)…')
    for device, compute_type in WHISPER_DEVICES:
        try:
            model = WhisperModel(WHISPER_MODEL, device=device,
                                 compute_type=compute_type)
            words, clips, offset = [], [], 0
            for index, path in enumerate(files):
                report(f'Analyzing clip {index + 1}/{len(files)} '
                       f'on {device.upper()}')
                clip = probe_clip(path, offset)
                segments, _info = model.transcribe(
                    str(path),
                    language=language,
                    word_timestamps=True,   # needed to place cuts precisely
                    vad_filter=True,        # skip silence before decoding
                    # Decode each 30 s window independently. This prevents
                    # Whisper from "copying" text from the previous window,
                    # which could hide or invent repeated words.
                    condition_on_previous_text=False,
                )
                # Whisper returns a lazy generator: transcription actually
                # happens while iterating. Word times are relative to the
                # clip, so shift them onto the global timeline.
                for segment in segments:
                    for word in segment.words or []:
                        words.append(Word(offset + word.start,
                                          offset + word.end, word.word))
                clips.append(clip)
                offset += clip.duration
            return words, clips, offset
        except Exception:
            if device == 'cpu':
                raise
            # Release the GPU model before loading the CPU one.
            model = None


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def render_video(segments, width, height, fps, folder, report):
    """Encode the segments and join them into one MP4, returned as bytes.

    Each segment is encoded on its own into `folder` with identical
    settings (size, frame rate, codec, audio format). Because they all match,
    FFmpeg's concat demuxer can then join them with stream copy, i.e.
    without a second, quality-losing encode.

    Encoders are tried in VIDEO_ENCODERS order. If NVENC fails at any point,
    every segment is re-encoded with libx264, so all parts always come from
    the same encoder.

    Args:
        segments: list of Segment, in playback order.
        width, height: output size in pixels (must be even numbers).
        fps: output frame rate.
        folder: scratch directory for the intermediate part files.
        report: StatusCallback for progress messages.
    """
    # Fit every clip inside width x height, keeping its aspect ratio and
    # centring it on black bars (letter/pillar-boxing); force square pixels
    # and a constant frame rate so all segments are compatible.
    video_filter = (
        f'scale={width}:{height}:force_original_aspect_ratio=decrease,'
        f'pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,'
        f'setsar=1,fps={fps}'
    )
    for encoder in VIDEO_ENCODERS:
        try:
            parts = []
            for index, (source, start, duration) in enumerate(segments):
                report(f'Rendering segment {index + 1}/{len(segments)} '
                       f'({encoder})')
                part = Path(folder) / f'part{index:06}.mp4'
                parts.append(part)
                run_ffmpeg([
                    '-y',
                    # -ss before -i seeks in the input; FFmpeg still decodes
                    # from the previous keyframe, so the cut is frame-accurate.
                    '-ss', str(start), '-i', str(source), '-t', str(duration),
                    # First video track and first audio track only.
                    '-map', '0:v:0', '-map', '0:a:0',
                    '-vf', video_filter,
                    '-c:v', encoder, *ENCODER_QUALITY[encoder],
                    '-pix_fmt', 'yuv420p',          # most compatible format
                    '-c:a', 'aac', '-b:a', '256k',  # stereo AAC at 48 kHz
                    '-ar', '48000', '-ac', '2',
                    str(part),
                ])

            # The concat demuxer reads a text file listing the parts. Paths
            # are relative to the list file, which sits next to them.
            manifest = Path(folder) / 'concat.txt'
            manifest.write_text(
                '\n'.join(f"file '{part.name}'" for part in parts),
                encoding='utf-8',
            )
            return run_ffmpeg([
                '-f', 'concat', '-safe', '0', '-i', str(manifest),
                '-c', 'copy',   # join without re-encoding
                # Write a fragmented MP4: it can be streamed to stdout
                # (pipe:1) because it doesn't need seeking back to the
                # start of the file to finish it.
                '-movflags', 'frag_keyframe+empty_moov+default_base_moof',
                '-f', 'mp4', 'pipe:1',
            ])
        except Exception:
            if encoder == VIDEO_ENCODERS[-1]:
                raise
            # Otherwise fall through and retry with the next encoder.


# ---------------------------------------------------------------------------
# Entry point used by app.py
# ---------------------------------------------------------------------------

def edit_video(files, folder, language, threshold, remove_repeats, report):
    """Run the whole pipeline: transcribe, plan cuts, render.

    Called by app.py on a background thread. Errors are raised as
    exceptions; their messages are shown to the user, so the expected
    failures use short, readable ValueError messages.

    Args:
        files: uploaded clip paths, in the order chosen in the browser.
        folder: scratch directory for intermediate files. The caller owns
            it and deletes it afterwards.
        language: 'en', 'es', ... or None for automatic detection.
        threshold: pauses longer than this (seconds) are removed.
        remove_repeats: whether to remove repeated words/phrases.
        report: StatusCallback for progress messages.

    Returns:
        An EditResult.
    """
    words, clips, total = transcribe_clips(files, language, report)
    if not words:
        raise ValueError('No speech detected; no edits were made.')

    cuts = plan_cuts(words, total, threshold, remove_repeats)
    intervals = keep_intervals(cuts, total)
    if not intervals:
        raise ValueError('No footage remains.')

    # The output uses the first clip's size and frame rate. H.264 with
    # 4:2:0 chroma needs even dimensions, so round down to even numbers.
    first = clips[0]
    width = first.width // 2 * 2
    height = first.height // 2 * 2
    fps = min(MAX_FPS, max(1, first.fps))

    segments = build_segments(clips, intervals)
    if not segments:
        raise ValueError('No footage remains.')

    video = render_video(segments, width, height, fps, folder, report)
    edited = sum(end - start for start, end in intervals)
    return EditResult(video, cuts, total, edited)
