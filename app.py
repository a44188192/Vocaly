"""
VoiceClone Studio - clone a voice from a short sample and speak any text in it.

Free stack:
  - UI:            Streamlit (deploy on Streamlit Community Cloud)
  - Voice cloning: Qwen3-TTS running on the free Hugging Face Space "Qwen/Qwen3-TTS"
                   (called through gradio_client; needs a free HF token)
  - Transcription: Groq Whisper (free API key, optional) - auto-writes the transcript
                   of the voice sample, which makes the clone sound much closer.
"""

import inspect
import io
import os
import tempfile
import time
from datetime import datetime

import streamlit as st
from video import VideoInfo, make_share_video
from pydub import AudioSegment
from pydub.effects import normalize
from pydub.silence import detect_leading_silence

# --------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------
st.set_page_config(page_title="VoiceClone Studio", page_icon="🎙️", layout="centered")

MAX_SAMPLE_SECONDS = 20       # longer samples slow the model down without improving much
MIN_SAMPLE_SECONDS = 4
MAX_TEXT_CHARS = 600          # the free GPU gives each request ~60 seconds
LANGUAGES = ["Auto", "English", "Chinese", "Japanese", "Korean",
             "French", "German", "Spanish", "Portuguese", "Russian"]


def get_secret(name: str, default: str = "") -> str:
    """Read from Streamlit secrets first, then environment variables."""
    try:
        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    return os.environ.get(name, default).strip()


HF_TOKEN = get_secret("HF_TOKEN")
GROQ_API_KEY = get_secret("GROQ_API_KEY")
TTS_SPACE = get_secret("TTS_SPACE", "Qwen/Qwen3-TTS")   # HF Space id OR your Colab https://….gradio.live link
TTS_API_NAME = get_secret("TTS_API_NAME", "/generate_voice_clone")
APP_NAME = get_secret("APP_NAME", "VoiceClone Studio")     # shown in the watermark
APP_URL = get_secret("APP_URL")                             # e.g. yourapp.com, shown at the end of videos
TTS_ACCESS_KEY = get_secret("TTS_ACCESS_KEY")            # only for the Colab backend, if you set a password
USING_COLAB = TTS_SPACE.lower().startswith("http")
SHOW_SPEECH = get_secret("SHOW_SPEECH", "false").lower() == "true"   # songs-only by default


# --------------------------------------------------------------------------------------
# Audio helpers
# --------------------------------------------------------------------------------------
def trim_silence(seg: AudioSegment, threshold_db: float = -40.0) -> AudioSegment:
    start = detect_leading_silence(seg, silence_threshold=threshold_db)
    end = detect_leading_silence(seg.reverse(), silence_threshold=threshold_db)
    trimmed = seg[start:len(seg) - end]
    return trimmed if len(trimmed) > 500 else seg


def clean_sample(raw_bytes: bytes) -> tuple[bytes, float]:
    """Convert any audio to mono 24 kHz WAV, trim silence, normalise, cap length."""
    seg = AudioSegment.from_file(io.BytesIO(raw_bytes))
    seg = seg.set_channels(1).set_frame_rate(24000).set_sample_width(2)
    seg = trim_silence(seg)
    seg = seg[: MAX_SAMPLE_SECONDS * 1000]
    seg = normalize(seg, headroom=1.0)
    buf = io.BytesIO()
    seg.export(buf, format="wav")
    return buf.getvalue(), len(seg) / 1000.0


def save_temp_wav(data: bytes) -> str:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    tmp.write(data)
    tmp.close()
    return tmp.name


# --------------------------------------------------------------------------------------
# Free APIs
# --------------------------------------------------------------------------------------
def transcribe_with_groq(wav_bytes: bytes) -> str:
    """Free Groq Whisper transcription of the voice sample."""
    from groq import Groq

    client = Groq(api_key=GROQ_API_KEY)
    result = client.audio.transcriptions.create(
        file=("sample.wav", wav_bytes),
        model="whisper-large-v3-turbo",
        response_format="text",
    )
    return (result if isinstance(result, str) else getattr(result, "text", "")).strip()


@st.cache_resource(show_spinner=False)
def get_tts_client(space: str, token: str):
    """Connect to the Hugging Face Space (works with old and new gradio_client)."""
    from gradio_client import Client

    params = inspect.signature(Client.__init__).parameters
    kwargs = {}
    if token:
        kwargs["token" if "token" in params else "hf_token"] = token
    return Client(space, **kwargs)


def clone_voice(sample_path: str, sample_text: str, target_text: str,
                language: str, model_size: str) -> tuple[str, str]:
    """Send the sample + text to Qwen3-TTS and return (audio_file_path, status)."""
    from gradio_client import handle_file

    client = get_tts_client(TTS_SPACE, "" if USING_COLAB else HF_TOKEN)
    use_xvector_only = not sample_text  # no transcript -> lower-quality fallback mode
    args = [
        handle_file(sample_path),   # reference audio
        sample_text,                # transcript of the reference audio
        target_text,                # text to speak
        language,                   # language
        use_xvector_only,           # x-vector only mode
        model_size,                 # "0.6B" or "1.7B"
    ]
    if USING_COLAB:
        args.append(TTS_ACCESS_KEY)  # the Colab backend takes an optional access key
    result = client.predict(*args, api_name=TTS_API_NAME)

    audio_out, status = (result if isinstance(result, (list, tuple)) else (result, ""))
    if isinstance(audio_out, dict):  # some gradio versions return {"path": ...}
        audio_out = audio_out.get("path") or audio_out.get("name")
    if not audio_out or not os.path.exists(str(audio_out)):
        raise RuntimeError(status or "The voice model returned no audio.")
    return str(audio_out), str(status)


def label_output(audio_path: str) -> bytes:
    """Re-encode the result as WAV with an 'AI-generated' tag in the metadata."""
    seg = AudioSegment.from_file(audio_path)
    buf = io.BytesIO()
    seg.export(buf, format="wav", tags={"comment": "AI-generated voice (VoiceClone Studio)"})
    return buf.getvalue()


# --------------------------------------------------------------------------------------
# Songs
# --------------------------------------------------------------------------------------
SONG_API_NAME = get_secret("SONG_API_NAME", "/generate_song")
GROQ_LYRICS_MODELS = [m for m in [get_secret("GROQ_LYRICS_MODEL"), "llama-3.3-70b-versatile",
                                  "openai/gpt-oss-120b", "llama-3.1-8b-instant"] if m]
GENRES = ["Rap / Hip-hop", "Romantic", "Jazz", "Pop", "Rock", "R&B / Soul", "Lo-fi",
          "EDM / Dance", "Country", "Sufi", "Desi pop"]
SONG_LANGS = {
    # name: (ACE-Step code, tier)  tier "good" = reliable singing, "beta" = experimental
    "English": ("en", "good"), "Spanish": ("es", "good"), "French": ("fr", "good"),
    "German": ("de", "good"), "Portuguese": ("pt", "good"), "Italian": ("it", "good"),
    "Japanese": ("ja", "good"), "Korean": ("ko", "good"), "Chinese": ("zh", "good"),
    "Hindi": ("hi", "beta"), "Urdu": ("ur", "beta"), "Punjabi": ("pa", "beta"),
    "Arabic": ("ar", "beta"), "Turkish": ("tr", "beta"), "Bengali": ("bn", "beta"),
    "Russian": ("ru", "beta"), "Indonesian": ("id", "beta"),
}
ROMAN_OK = {"Urdu", "Hindi", "Punjabi", "Arabic", "Bengali"}   # can be written in Latin letters
MAX_LYRICS_CHARS = 3000

OCCASIONS = ["🎵 Custom song", "🎂 Birthday", "💍 Wedding", "💑 Anniversary"]
OCCASION_DEFAULT_GENRE = {"🎂 Birthday": "Pop", "💍 Wedding": "Desi pop", "💑 Anniversary": "Romantic"}
WEDDING_EVENTS = {
    "Mehndi / Dholki": "festive mehndi celebration, dholki, dhol, tabla, hand claps, joyful group chorus",
    "Baraat": "energetic baraat, loud dhol, brass band, celebratory dance beat",
    "Nikah / Ceremony": "graceful, elegant, gentle strings, blessing-like warm melody",
    "Walima / Reception": "elegant reception, romantic, upbeat, celebratory",
    "First dance": "slow romantic first dance ballad, soft piano, strings",
    "General wedding": "joyful wedding celebration, festive, romantic",
}
OCCASION_STYLE = {
    "🎂 Birthday": {"Fun & upbeat": "happy birthday party vibe, celebratory, hand claps, bright and fun",
                   "Heartfelt": "warm heartfelt birthday tribute, emotional, gentle"},
    "💑 Anniversary": {"Romantic": "romantic anniversary love song, tender, warm",
                      "Fun & upbeat": "upbeat happy love song, celebratory"},
}


def occasion_brief(occ: str, d: dict) -> str:
    """Turn the form fields into a short brief for the lyric writer."""
    if occ == "🎂 Birthday":
        age = f", turning {d['age']}" if d.get("age") else ""
        return (f"A {d['tone'].lower()} birthday song for {d['name']}{age}, who is the singer's {d['relation']}. "
                f"It is sung by {d['sender'] or 'the singer'}. Personal details to weave in: {d['details'] or 'none'}. "
                f"Say '{d['name']}' clearly in the chorus and include a 'happy birthday' line.")
    if occ == "💍 Wedding":
        return (f"A wedding song for the {d['event']} of {d['couple']}. The singer is their {d['relation']}. "
                f"Tone: {d['tone']}. Personal details to weave in: {d['details'] or 'none'}. "
                f"Say both names clearly in the chorus; wish them a lifetime of love and blessings.")
    if occ == "💑 Anniversary":
        yrs = f" celebrating {d['years']} years together" if d.get("years") else ""
        return (f"A {d['tone'].lower()} anniversary song for {d['partner']}{yrs}, sung by {d['sender'] or 'their partner'}. "
                f"Personal details to weave in: {d['details'] or 'none'}. Say '{d['partner']}' in the chorus.")
    return ""


def fallback_lyrics(occ: str, d: dict, roman_urdu: bool) -> str:
    """Simple ready-made lyrics when no Groq key is set."""
    if occ == "🎂 Birthday":
        n = d["name"] or "you"
        if roman_urdu:
            return (f"[Verse]\nAaj ka din hai sab se khaas\n{n}, tum ho dil ke paas\nKhushiyan barsein har ek pal\n"
                    f"Muskurao tum aaj aur kal\n\n[Chorus]\nHappy birthday, {n}\nHappy birthday, {n}\n"
                    f"Saari duniya gaaye aaj\nHappy birthday, {n}")
        return (f"[Verse]\nToday's the day the candles glow\nThe brightest smile we'll ever know\n"
                f"Another year of dreams come true\nThis song is here for you\n\n[Chorus]\n"
                f"Happy birthday, {n}\nHappy birthday, {n}\nRaise it up and sing it loud\nHappy birthday, {n}")
    if occ == "💍 Wedding":
        c = d["couple"] or "the happy couple"
        if roman_urdu:
            return (f"[Verse]\nDhol baje aur rang uthe\nSitaare bhi aaj jhoom uthe\nDo dil mile, ek safar\n"
                    f"Mubarak ho yeh har pehar\n\n[Chorus]\n{c}, saath rahein sada\nPyaar ka yeh rishta hai khuda ki ada\n"
                    f"Naacho gao, aaj hai shaadi\n{c}, mubarak ho shaadi")
        return (f"[Verse]\nThe lights are bright, the music plays\nTwo hearts begin their brand new days\n"
                f"With every step and every vow\nForever starts right here and now\n\n[Chorus]\n"
                f"{c}, here's to love\nBlessings shining from above\nDance tonight and hold on tight\n{c}, it's your night")
    if occ == "💑 Anniversary":
        p = d["partner"] or "my love"
        return (f"[Verse]\nEvery year with you feels new\nEvery sunrise starts with you\n\n[Chorus]\n"
                f"{p}, my heart is yours\nThrough every season, through every door\n{p}, happy anniversary")
    return ""


def write_lyrics(topic: str, genre: str, mood: str, language: str, seconds: int,
                 brief: str = "", roman: bool = False) -> str:
    """Free Groq LLM writes structured lyrics."""
    from groq import Groq

    shape = ("one verse and one chorus" if seconds <= 60 else
             "two verses, a chorus after each, and a short bridge" if seconds <= 120 else
             "two verses, three choruses, a bridge and an outro")
    script = (f"Write the {language} words in Latin letters (Roman {language}), the way people text it, "
              "e.g. 'dil', 'pyaar', 'mubarak'. " if roman else
              f"Write in {language} using its normal script. " if language != "English" else "")
    what = brief or f"about: {topic or 'anything uplifting'}"
    prompt = (f"Write original {genre} song lyrics in {language}. {script}{what} "
              f"Mood/style: {mood or 'fitting the genre'}. Structure: {shape}, sized for a ~{seconds}-second song. "
              "Mark every section with a tag on its own line, like [Verse 1], [Chorus], [Bridge], [Outro]. "
              "Keep lines short, rhythmic and easy to sing. Do not imitate or name any real artist. "
              "Return ONLY the lyrics, no title, no notes.")
    client = Groq(api_key=GROQ_API_KEY)
    last_err = None
    for model in GROQ_LYRICS_MODELS:
        try:
            r = client.chat.completions.create(
                model=model, temperature=0.9, max_tokens=900,
                messages=[{"role": "user", "content": prompt}])
            return r.choices[0].message.content.strip()
        except Exception as e:  # model retired? try the next one
            last_err = e
    raise RuntimeError(f"Lyrics generation failed: {last_err}")


def make_song(sample_path, lyrics, genre, mood, voice_type, seconds, bpm, pitch, lang_code):
    from gradio_client import handle_file

    client = get_tts_client(TTS_SPACE, "")
    result = client.predict(handle_file(sample_path), lyrics, genre, mood, voice_type,
                            int(seconds), int(bpm), int(pitch), lang_code, TTS_ACCESS_KEY,
                            api_name=SONG_API_NAME)
    audio_out, status = (result if isinstance(result, (list, tuple)) else (result, ""))
    if isinstance(audio_out, dict):
        audio_out = audio_out.get("path") or audio_out.get("name")
    if not audio_out or not os.path.exists(str(audio_out)):
        raise RuntimeError(status or "The song backend returned no audio.")
    with open(audio_out, "rb") as f:
        return f.read(), str(status)




def song_video_info(occasion: str, d: dict, topic: str, genre: str) -> VideoInfo:
    """Title, subtitle and colour theme for the share video."""
    sender = (d.get("sender") or "").strip()
    if occasion == "🎂 Birthday":
        title = f"Happy Birthday, {d.get('name') or 'you'}"
        sub = f"A song from {sender}" if sender else "A birthday song, sung just for you"
        theme = "birthday"
    elif occasion == "💍 Wedding":
        title = d.get("couple") or "Happy Wedding"
        sub = d.get("event", "Wedding")
        theme = "wedding"
    elif occasion == "💑 Anniversary":
        title = f"Happy Anniversary, {d.get('partner') or 'my love'}"
        sub = f"With love from {sender}" if sender else (f"{d.get('years')} years together" if d.get("years") else "")
        theme = "anniversary"
    else:
        title = topic.strip().capitalize() if topic and topic.strip() else "My song"
        sub = f"A {genre} song in my own voice"
        theme = "custom"
    return VideoInfo(title=title, subtitle=sub, theme=theme, app_name=APP_NAME, app_url=APP_URL)

def show_backend_error(e: Exception):
    msg = str(e)
    low = msg.lower()
    get_tts_client.clear()  # reconnect next time (e.g. after a new Colab link)
    if "quota" in low or "zerogpu" in low:
        st.error("The free Hugging Face GPU quota is used up for today. Run the Colab "
                 "backend and set its link as TTS_SPACE in Secrets (see README).")
    elif USING_COLAB and any(w in low for w in
                             ["connect", "timed out", "timeout", "404", "502", "name or service"]):
        st.error("Can't reach the Colab backend. Make sure the notebook is still running, "
                 "and that TTS_SPACE in Secrets has its latest gradio.live link.")
    else:
        st.error(f"Generation failed: {msg}")


# --------------------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------------------
st.title("🎵 VoiceClone Studio")
st.caption("Record a short voice sample, pick a style, and get a full song sung in your voice.")

if SHOW_SPEECH and not HF_TOKEN and not USING_COLAB:
    st.error("Missing **HF_TOKEN**. Add your free Hugging Face token in the app's Secrets "
             "(see README). The app can't clone voices without it.")
    st.stop()

language, model_size = "Auto", "1.7B"
with st.sidebar:
    if SHOW_SPEECH:
        st.header("Speech settings")
        language = st.selectbox("Language", LANGUAGES, index=0)
        model_size = st.radio("Model", ["1.7B", "0.6B"], index=0,
                              help="1.7B sounds better. 0.6B is faster.")
        st.divider()
    st.markdown("**Status**")
    st.write("✅ Colab GPU backend" if USING_COLAB else "❌ Colab backend not set (TTS_SPACE)")
    st.write("✅ Groq (AI lyrics)" if GROQ_API_KEY else "⚪ Groq not set — write lyrics yourself")

# ---- Step 1: consent ------------------------------------------------------------------
st.subheader("1. Permission")
consent = st.checkbox(
    "This is my own voice, or I have the speaker's clear permission to clone it. "
    "I won't use the result to impersonate, mislead or defraud anyone."
)

# ---- Step 2: voice sample -------------------------------------------------------------
st.subheader("2. Voice sample")
st.caption(f"{MIN_SAMPLE_SECONDS}–{MAX_SAMPLE_SECONDS} seconds, one voice, no music or background noise. "
           "**Singing or humming a few lines** gives the closest match.")

tab_rec, tab_up = st.tabs(["🎤 Record", "📁 Upload"])
with tab_rec:
    recorded = st.audio_input("Sing or speak a few lines")
with tab_up:
    uploaded = st.file_uploader("Audio file", type=["wav", "mp3", "m4a", "ogg", "flac", "webm"])

source = recorded or uploaded
if source is not None:
    raw = source.getvalue()
    if st.session_state.get("sample_raw") != raw:  # new sample -> reprocess
        try:
            wav, seconds = clean_sample(raw)
        except Exception as e:
            st.error(f"Couldn't read that audio file: {e}")
            st.stop()
        st.session_state.update(sample_raw=raw, sample_wav=wav, sample_secs=seconds,
                                sample_text="", transcribed=False)

if "sample_wav" in st.session_state:
    secs = st.session_state.sample_secs
    st.audio(st.session_state.sample_wav, format="audio/wav")
    if secs < MIN_SAMPLE_SECONDS:
        st.warning(f"The sample is only {secs:.1f}s after trimming silence. "
                   f"Use at least {MIN_SAMPLE_SECONDS}s for a good clone.")
    else:
        st.success(f"Sample ready: {secs:.1f}s (cleaned to mono 24 kHz).")

    # Auto-transcribe once with Groq if a key exists (only needed for speech)
    if SHOW_SPEECH and GROQ_API_KEY and not st.session_state.get("transcribed"):
        with st.spinner("Transcribing your sample…"):
            try:
                st.session_state.sample_text = transcribe_with_groq(st.session_state.sample_wav)
            except Exception as e:
                st.info(f"Auto-transcript failed ({e}). You can type it below.")
        st.session_state.transcribed = True

    if SHOW_SPEECH:
      st.text_area(
        "What is said in the sample (transcript)",
        key="sample_text",
        height=80,
        help="An exact transcript makes the clone much more accurate. "
             "Leave it empty to use the faster, lower-quality mode.",
    )

# ---- Step 3: choose what to make ------------------------------------------------------
if SHOW_SPEECH:
    st.subheader("3. What do you want to make?")
    tab_speak, tab_song = st.tabs(["🗣️ Speak text", "🎵 Make a song"])
else:
    st.subheader("3. Your song")
    tab_speak, tab_song = None, st.container()

if SHOW_SPEECH:
  with tab_speak:
    target_text = st.text_area("Text", max_chars=MAX_TEXT_CHARS, height=140,
                               placeholder="Type anything here…")
    ready = consent and "sample_wav" in st.session_state and target_text.strip()
    if not consent:
        st.info("Tick the permission box to continue.")

    if st.button("🔊 Generate speech", type="primary", disabled=not ready, use_container_width=True):
        if st.session_state.sample_secs < MIN_SAMPLE_SECONDS:
            st.error("Please provide a longer voice sample first.")
            st.stop()
        sample_path = save_temp_wav(st.session_state.sample_wav)
        started = time.time()
        with st.spinner("Cloning the voice… usually 20–90 seconds."):
            try:
                out_path, status = clone_voice(
                    sample_path, st.session_state.get("sample_text", "").strip(),
                    target_text.strip(), language, model_size)
                st.session_state.result_wav = label_output(out_path)
                st.session_state.result_status = status
                st.session_state.result_secs = time.time() - started
            except Exception as e:
                show_backend_error(e)
            finally:
                try:
                    os.remove(sample_path)
                except OSError:
                    pass

    if "result_wav" in st.session_state:
        st.audio(st.session_state.result_wav, format="audio/wav")
        st.caption(f"⚠️ AI-generated audio · made in {st.session_state.result_secs:.0f}s")
        st.download_button("⬇️ Download WAV", data=st.session_state.result_wav,
                           file_name=f"ai_voice_{datetime.now():%Y%m%d_%H%M%S}.wav",
                           mime="audio/wav", use_container_width=True)

with tab_song:
    if not USING_COLAB:
        st.info("Songs need the Colab GPU backend. Set its gradio.live link as TTS_SPACE in Secrets.")
    else:
        occasion = st.radio("What's the song for?", OCCASIONS, horizontal=True)
        d, style_bits = {}, []

        # ---- personal details per occasion ----
        if occasion == "🎂 Birthday":
            c1, c2 = st.columns(2)
            d["name"] = c1.text_input("Birthday person's name", placeholder="e.g. Ayesha")
            d["age"] = c2.text_input("Turning (age, optional)", placeholder="e.g. 25")
            c3, c4 = st.columns(2)
            d["relation"] = c3.selectbox("They are my…", ["friend", "best friend", "mother", "father", "sister",
                                                         "brother", "wife", "husband", "son", "daughter",
                                                         "colleague", "partner"])
            d["sender"] = c4.text_input("From (your name, optional)")
            d["tone"] = st.radio("Tone", list(OCCASION_STYLE["🎂 Birthday"]), horizontal=True)
            style_bits.append(OCCASION_STYLE["🎂 Birthday"][d["tone"]])
        elif occasion == "💍 Wedding":
            d["couple"] = st.text_input("Couple's names", placeholder="e.g. Sara & Ali")
            c1, c2 = st.columns(2)
            d["event"] = c1.selectbox("Event", list(WEDDING_EVENTS))
            d["relation"] = c2.selectbox("I am their…", ["friend", "best friend", "sister", "brother", "cousin",
                                                          "parent", "colleague", "partner (it's our wedding)"])
            d["tone"] = st.radio("Tone", ["Festive", "Romantic", "Funny"], horizontal=True)
            style_bits.append(WEDDING_EVENTS[d["event"]])
        elif occasion == "💑 Anniversary":
            c1, c2 = st.columns(2)
            d["partner"] = c1.text_input("Partner's name", placeholder="e.g. Hina")
            d["years"] = c2.text_input("Years together (optional)", placeholder="e.g. 10")
            d["sender"] = st.text_input("From (your name, optional)")
            d["tone"] = st.radio("Tone", list(OCCASION_STYLE["💑 Anniversary"]), horizontal=True)
            style_bits.append(OCCASION_STYLE["💑 Anniversary"][d["tone"]])
        if occasion != "🎵 Custom song":
            d["details"] = st.text_area("Memories, inside jokes or details to include (optional)", height=70,
                                        placeholder="e.g. loves chai, our trip to Murree, always late 😄")

        # ---- music settings ----
        st.markdown("**Music**")
        c1, c2 = st.columns(2)
        default_genre = OCCASION_DEFAULT_GENRE.get(occasion, "Pop")
        genre = c1.selectbox("Genre", GENRES, index=GENRES.index(default_genre), key=f"genre_{occasion}")
        voice_type = c2.radio("Your voice", ["Male", "Female"], horizontal=True,
                              help="The guide singer is matched to your voice type so the result sounds natural.")
        c3, c4 = st.columns(2)
        song_lang = c3.selectbox("Language", list(SONG_LANGS),
                                 format_func=lambda n: n if SONG_LANGS[n][1] == "good" else f"{n} (beta)")
        seconds = c4.slider("Length (seconds)", 30, 180, 60, step=10)
        roman = False
        if song_lang in ROMAN_OK:
            roman = st.toggle(f"Write in Roman {song_lang} (Latin letters)", value=True,
                              help="Often sings more clearly than the native script. Try both!")
        if SONG_LANGS[song_lang][1] == "beta":
            st.caption(f"⚠️ {song_lang} is experimental: pronunciation may be imperfect. "
                       "Short lines and simple words work best.")
        mood = st.text_input("Extra style (optional)", placeholder="e.g. acoustic guitar, slow, rainy night")
        full_mood = ", ".join([b for b in style_bits + [mood.strip()] if b])

        # ---- lyrics ----
        st.markdown("**Lyrics**")
        brief = occasion_brief(occasion, d) if occasion != "🎵 Custom song" else ""
        names_missing = ((occasion == "🎂 Birthday" and not d.get("name")) or
                         (occasion == "💍 Wedding" and not d.get("couple")) or
                         (occasion == "💑 Anniversary" and not d.get("partner")))
        lc1, lc2 = st.columns([3, 1])
        topic = ""
        if occasion == "🎵 Custom song":
            topic = lc1.text_input("Song topic", placeholder="e.g. missing my hometown",
                                   label_visibility="collapsed")
        else:
            lc1.caption("Lyrics are written from the details above.")
        if lc2.button("✨ Write lyrics", use_container_width=True, disabled=names_missing):
            with st.spinner("Writing lyrics…"):
                try:
                    if GROQ_API_KEY:
                        st.session_state.lyrics = write_lyrics(topic, genre, full_mood, song_lang, seconds,
                                                               brief=brief, roman=roman)
                    elif occasion != "🎵 Custom song":
                        st.session_state.lyrics = fallback_lyrics(
                            occasion, d, roman_urdu=(roman and song_lang in {"Urdu", "Hindi", "Punjabi"}))
                    else:
                        st.warning("Add a GROQ_API_KEY in Secrets for AI lyrics, or write your own below.")
                except Exception as e:
                    st.error(str(e))
        if names_missing:
            st.caption("Add the name(s) above to write lyrics.")
        st.text_area("Lyrics (edit freely)", key="lyrics", height=240, max_chars=MAX_LYRICS_CHARS,
                     placeholder="[Verse 1]\nYour lines here…\n\n[Chorus]\nYour hook here…")

        with st.expander("Advanced"):
            bpm = st.number_input("BPM (0 = genre default)", 0, 200, 0)
            pitch = st.slider("Pitch shift (semitones)", -12, 12, 0,
                              help="Raise or lower the melody if it sits too high or low for your voice.")

        song_ready = (consent and "sample_wav" in st.session_state
                      and st.session_state.get("lyrics", "").strip())
        if not consent:
            st.info("Tick the permission box to continue.")
        elif "sample_wav" not in st.session_state:
            st.info("Record or upload your voice sample in step 2.")
        if st.button("🎶 Create my song", type="primary", disabled=not song_ready,
                     use_container_width=True):
            sample_path = save_temp_wav(st.session_state.sample_wav)
            started = time.time()
            with st.spinner("Composing music, singing and converting to your voice… "
                            "this takes about 2–5 minutes."):
                try:
                    song_bytes, status = make_song(
                        sample_path, st.session_state.lyrics.strip(), genre, full_mood,
                        voice_type, seconds, bpm, pitch, SONG_LANGS[song_lang][0])
                    who = d.get("name") or d.get("couple") or d.get("partner") or ""
                    tag = {"🎂 Birthday": "Birthday", "💍 Wedding": "Wedding",
                           "💑 Anniversary": "Anniversary"}.get(occasion, "Song")
                    safe = "".join(ch for ch in who.replace("&", "and") if ch.isalnum() or ch in " _-").strip()
                    st.session_state.song_name = f"{tag}_{safe.replace(' ', '_')}" if safe else f"ai_song_{datetime.now():%Y%m%d_%H%M%S}"
                    st.session_state.song_mp3 = song_bytes
                    st.session_state.song_secs = time.time() - started
                    st.session_state.song_lyrics = st.session_state.lyrics
                    st.session_state.song_info = song_video_info(occasion, d, topic, genre)
                    st.session_state.pop("share_mp4", None)
                except Exception as e:
                    show_backend_error(e)
                finally:
                    try:
                        os.remove(sample_path)
                    except OSError:
                        pass

        if "song_mp3" in st.session_state:
            st.audio(st.session_state.song_mp3, format="audio/mp3")
            st.caption(f"⚠️ AI-generated song · made in {st.session_state.song_secs:.0f}s")
            st.download_button("⬇️ Download MP3", data=st.session_state.song_mp3,
                               file_name=f"{st.session_state.get('song_name', 'ai_song')}.mp3",
                               mime="audio/mpeg", use_container_width=True)

            # ---- share video (TikTok / Reels / Shorts / WhatsApp) ----
            st.markdown("**📲 Share it**")
            if "share_mp4" not in st.session_state:
                st.caption("Turn your song into a vertical lyric video, ready for TikTok, Reels, "
                           "Shorts, WhatsApp and Instagram Stories.")
                if st.button("🎬 Create share video", use_container_width=True):
                    bar = st.progress(0.0, text="Starting…")
                    try:
                        st.session_state.share_mp4 = make_share_video(
                            st.session_state.song_mp3,
                            st.session_state.get("song_lyrics", ""),
                            st.session_state.get("song_info") or VideoInfo("My song", app_name=APP_NAME),
                            groq_key=GROQ_API_KEY,
                            progress=lambda p, m: bar.progress(min(p, 1.0), text=m))
                    except Exception as e:
                        st.error(f"Couldn't make the video: {e}")
                    if "share_mp4" in st.session_state:
                        st.rerun()
            if "share_mp4" in st.session_state:
                st.video(st.session_state.share_mp4)
                st.download_button("⬇️ Download video (MP4)", data=st.session_state.share_mp4,
                                   file_name=f"{st.session_state.get('song_name', 'ai_song')}.mp4",
                                   mime="video/mp4", use_container_width=True, type="primary")
                st.caption("Tip: on your phone, open the downloaded video and tap Share to send it "
                           "to WhatsApp or post it on TikTok and Instagram.")

# ---- Privacy --------------------------------------------------------------------------
st.divider()
col1, col2 = st.columns([3, 1])
col1.caption("Voice samples are kept only in this browser session and are never saved by "
             "this app. They are sent to your voice backend only to generate audio.")
if col2.button("Delete my data"):
    for k in ["sample_raw", "sample_wav", "sample_secs", "sample_text",
              "transcribed", "result_wav", "result_status", "result_secs",
              "lyrics", "song_mp3", "song_secs", "song_name",
              "song_lyrics", "song_info", "share_mp4"]:
        st.session_state.pop(k, None)
    st.rerun()
