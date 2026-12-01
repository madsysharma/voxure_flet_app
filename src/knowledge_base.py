"""
knowledge_base.py — shared labels and the built-in coaching corpus.

This module has no heavy dependencies so both the UI and the analysis
pipeline can import it.  ``ARTICLES`` is the offline part of the RAG corpus:
it guarantees that retrieval returns relevant, posture-aware advice even when
the blog scraper is offline or the blogs change their HTML (the previous
pipeline returned "No articles scraped. Cannot generate critique." in that
case, and otherwise always used the first scraped article whatever its topic).
"""

from __future__ import annotations

from typing import Dict, List

# ---------------------------------------------------------------------------
# Vocal qualities (audio model heads, in checkpoint order)
# ---------------------------------------------------------------------------
# Index order of MultiLabelAudioRegressor heads in best_multilabel_audio_model.pth
AUDIO_HEADS = ["strain", "breath_control", "agility", "stamina", "phonation", "resonance"]
# Positive qualities shown to the user (the five from the project deck)
VOCAL_QUALITIES = ["breath_control", "agility", "phonation", "resonance", "stamina"]

QUALITY_LABELS: Dict[str, str] = {
    "breath_control": "Breath control",
    "agility": "Agility",
    "phonation": "Phonation",
    "resonance": "Resonance",
    "stamina": "Stamina",
    "strain": "Vocal ease (low strain)",
}

# ---------------------------------------------------------------------------
# Posture issues (posture classifier outputs, in checkpoint order)
# ---------------------------------------------------------------------------
POSTURE_ISSUES = [
    "forward_head", "flat_back", "sway_back", "rounded_shoulders",
    "weak_abdominals", "bent_knees", "raised_chest", "bent_neck",
]

POSTURE_LABELS: Dict[str, str] = {
    "forward_head": "Forward head",
    "flat_back": "Leaning back (flat back)",
    "sway_back": "Sway back (hips pushed forward)",
    "rounded_shoulders": "Rounded shoulders",
    "weak_abdominals": "Weak core support",
    "bent_knees": "Bent knees",
    "raised_chest": "Raised / uneven shoulders",
    "bent_neck": "Tilted head or neck",
}

# Short cues shown live on the recording screen
POSTURE_CUES: Dict[str, str] = {
    "forward_head": "Bring your ears back over your shoulders.",
    "flat_back": "Stack your ribs over your hips — you're leaning back.",
    "sway_back": "Tuck the pelvis slightly; don't push your hips forward.",
    "rounded_shoulders": "Open the chest: roll the shoulders up, back and down.",
    "weak_abdominals": "Engage your lower abs gently to support the breath.",
    "bent_knees": "Soften the knees, but don't sink into them.",
    "raised_chest": "Drop and level your shoulders; breathe low, not high.",
    "bent_neck": "Keep your head level — don't reach up or down for notes.",
}

# Issues that can only be judged from a side-on view of the singer
SIDE_VIEW_ISSUES = {"forward_head", "flat_back", "sway_back", "rounded_shoulders", "weak_abdominals"}

# ---------------------------------------------------------------------------
# Built-in coaching articles (offline RAG corpus)
# ---------------------------------------------------------------------------
ARTICLES: List[Dict[str, str]] = [
    {
        "title": "Breath support: expand low and wide",
        "tags": "breath_control stamina support appoggio ribs posture",
        "content": (
            "Good support comes from the lower ribs and abdomen, not the shoulders. "
            "Breathe in so the lower ribs widen sideways and the belly releases, then keep the "
            "ribs gently open while you sing so the air leaves at a steady rate. "
            "Exercise: inhale for 4 counts, then hiss on 'sss' for 15–20 seconds, keeping the "
            "ribs wide and the shoulders still. Repeat five times and try to keep the hiss even."
        ),
    },
    {
        "title": "Planning breaths for long phrases",
        "tags": "breath_control stamina phrasing lyrics",
        "content": (
            "Mark breath points in the lyrics before you sing, choosing places that follow the "
            "sense of the words. Take quick, silent, low breaths at short rests and full breaths "
            "at longer ones. Practise the hardest phrase on a lip trill first: the trill shows "
            "immediately when the airflow becomes uneven."
        ),
    },
    {
        "title": "Building agility for runs and riffs",
        "tags": "agility runs riffs melisma rnb gospel jazz pop",
        "content": (
            "Agility comes from accuracy at slow speeds. Sing the run on one vowel at half "
            "speed with a metronome, then raise the tempo by 5–10 bpm only when every note is "
            "clean. Light staccato on 'ha-ha-ha' engages the breath for each note; then join "
            "the notes legato. Keep the jaw loose; a tight jaw smears fast passages."
        ),
    },
    {
        "title": "Balanced phonation: neither pressed nor breathy",
        "tags": "phonation onset breathy pressed strain sovt",
        "content": (
            "A pressed tone squeezes the vocal folds and sounds tight; a breathy tone leaks air. "
            "Aim for a balanced onset: start the note with a quiet, easy 'h' feeling, then "
            "without it. Semi-occluded vocal tract (SOVT) exercises such as singing through a "
            "straw or lip trills balance air pressure and fold closure. Do 2–3 minutes of straw "
            "slides before practice."
        ),
    },
    {
        "title": "Resonance: ring without pushing",
        "tags": "resonance tone placement vowels projection",
        "content": (
            "Resonance is shaped by the throat, mouth and vowel. Hum on 'ng' and then open to "
            "'ah' while keeping the buzz forward in the face. Keep the soft palate lifted, as at "
            "the start of a yawn, and modify vowels slightly toward 'uh' or 'aw' as you go higher. "
            "Projection should come from resonance and support, not extra volume."
        ),
    },
    {
        "title": "Vocal stamina and pacing",
        "tags": "stamina fatigue hydration warm-up rest",
        "content": (
            "Fatigue late in a song or set usually comes from inefficient breath and extra "
            "muscle tension, not from a lack of strength. Warm up for 10 minutes, mark easier "
            "sections where you can back off, and stay hydrated. Build practice time gradually "
            "and finish with gentle cool-down slides. Persistent hoarseness after singing is a "
            "sign to rest and, if it continues, to see a voice specialist."
        ),
    },
    {
        "title": "Releasing strain and tension",
        "tags": "strain tension larynx neck jaw tongue posture forward_head",
        "content": (
            "Signs of strain include neck veins standing out, a rising larynx and a tight jaw or "
            "tongue root. Lower the volume, check that the head sits over the shoulders, and use "
            "sirens on a lip trill to cross register breaks gently. Massage the jaw hinge and the "
            "muscles under the chin before singing."
        ),
    },
    {
        "title": "Singer's alignment from head to toe",
        "tags": "posture alignment stance knees head shoulders",
        "content": (
            "Stand with the feet hip-width apart and the weight balanced between heels and "
            "balls of the feet. Keep the knees soft (not locked, not bent), the pelvis neutral "
            "and the ribs stacked over the hips. The sternum should be comfortably lifted, not "
            "rigid, and the ears should sit over the shoulders. This alignment frees the ribs "
            "for breathing and the throat for resonance."
        ),
    },
    {
        "title": "Fixing forward head posture",
        "tags": "posture forward_head neck larynx strain high notes",
        "content": (
            "When the head juts forward, the muscles around the larynx and under the jaw tense, "
            "and high notes feel effortful. Do chin tucks: glide the head straight back as if "
            "making a double chin, hold for 3 seconds, and repeat 10 times. Then sing a 5-note "
            "scale while keeping the ears over the shoulders."
        ),
    },
    {
        "title": "Opening rounded shoulders",
        "tags": "posture rounded_shoulders chest ribs breath resonance",
        "content": (
            "Rounded shoulders collapse the chest and restrict rib expansion. Before singing, "
            "do 10 slow shoulder rolls (up, back, down) and 10 'wall angels' with the back "
            "against a wall. While singing, imagine the collarbones widening."
        ),
    },
    {
        "title": "Raised shoulders and high breathing",
        "tags": "posture raised_chest shoulders clavicular breath tension",
        "content": (
            "Shoulders that rise on the inhale show high (clavicular) breathing, which gives "
            "little support and adds neck tension. Place one hand on the upper chest and one on "
            "the lower ribs, and breathe so that only the lower hand moves. Keep the shoulders "
            "level and heavy."
        ),
    },
    {
        "title": "Knees, pelvis and core",
        "tags": "posture bent_knees sway_back flat_back weak_abdominals core support",
        "content": (
            "Locked knees stiffen the whole body; deeply bent knees drop your support. Keep "
            "them softly unlocked. If the hips push forward (sway back) or the upper body leans "
            "back, restack the ribs over the pelvis and lightly engage the lower abdominals, as "
            "if zipping up a tight pair of jeans. This gives the breath a stable base."
        ),
    },
    {
        "title": "Keeping the head level for high and low notes",
        "tags": "posture bent_neck head tilt chin range",
        "content": (
            "Lifting the chin for high notes stretches and tenses the front of the neck; tucking "
            "it for low notes squashes the larynx. Keep the head level and let the notes change "
            "inside, not by reaching. Practise octave slides while watching your head in a mirror."
        ),
    },
    {
        "title": "Jaw freedom and mouth space",
        "tags": "jaw mouth vowels resonance tension",
        "content": (
            "A free jaw drops down and back, rather than jutting forward. Let it open more as the "
            "pitch rises, and keep the tongue tip resting behind the lower teeth. Chewing while "
            "humming loosens a tight jaw."
        ),
    },
]

# One quick, actionable cue per vocal quality (used by the rule-based coach)
QUALITY_TIPS: Dict[str, str] = {
    "breath_control": "Practise 'sss' hisses for 15–20 s with the lower ribs held wide to steady the airflow.",
    "agility": "Take runs at half speed on one vowel with a metronome, then speed up 5–10 bpm at a time.",
    "phonation": "Use straw phonation or lip trills for 2–3 minutes to balance airflow and vocal-fold closure.",
    "resonance": "Hum on 'ng', then open to 'ah' while keeping the buzz forward and the soft palate lifted.",
    "stamina": "Warm up for 10 minutes, mark sections where you can back off, and build practice time gradually.",
    "strain": "Lower the volume, keep the head over the shoulders and use lip-trill sirens to release tension.",
}

GENRE_NOTES: Dict[str, str] = {
    "Pop": "Pop rewards a speech-like, intimate tone and good mic technique. Practise a balanced mix voice so belted choruses don't flip or strain, and use breathiness as a deliberate colour, not a default.",
    "Rock": "Rock grit should come from support and resonance, not throat squeeze. Warm up thoroughly and learn distortion only with a coach; back off if you feel scratchiness.",
    "Jazz": "Jazz asks for flexible phrasing, behind-the-beat timing and tonal colour. Work on agility for scat lines and on sustaining a relaxed, conversational tone.",
    "Broadway": "Musical theatre combines legit and belt with clear diction while moving. Train the breath for singing during choreography, and keep consonants crisp so the story carries.",
    "R&B": "R&B lives on riffs and runs. Learn them slowly and accurately, balance chest and head in a smooth mix, and use dynamics to build emotion.",
    "Soul": "Soul singing uses wide dynamics and raw emotion. Support big moments from the breath, not the neck, and practise clean melismas at slow speed.",
    "Gospel": "Gospel combines powerful belting with fast runs. Build stamina with support work and protect the voice with SOVT warm-ups and cool-downs.",
    "Classical": "Classical singing needs a steady appoggio, legato line and pure vowels. A noble, stable posture with an open rib cage is essential.",
    "Opera": "Opera projects over an orchestra without amplification: aim for a balanced chiaroscuro resonance, low breath and an open, stable alignment.",
    "Country": "Country uses twang and storytelling. Keep twang forward and bright without squeezing, and shade vowels for regional colour.",
    "Folk": "Folk favours honest, unforced tone and clear text. Focus on intonation and simple, supported phrasing.",
    "Blues": "Blues phrasing bends pitch and tone for expression. Keep bends supported, and let grit come from resonance rather than constriction.",
    "Hip-hop": "Rap and hip-hop vocals need breath planning for dense lyrics and very clear articulation. Mark breaths and practise lines at slower tempos.",
    "Metal": "Metal techniques such as fry, grit and screams must be learned with a specialist. Support, warm-ups and rest are non-negotiable.",
    "K-pop": "K-pop singers often sing while dancing, so stamina and breath management under movement are key. Practise phrases while marching or doing light choreography.",
    "Indian classical": "Hindustani and Carnatic singing call for long, steady breath in alaap and agility for taans and gamakas. If you sing seated, sit tall on the sit-bones with an open chest.",
    "Bollywood": "Playback-style singing needs expressive nuance, precise pitch and mic-friendly dynamics. Practise ornaments slowly and keep a relaxed, forward tone.",
    "A cappella": "A cappella needs precise intonation and blend. Match vowels with your section and keep your breath steady so the chord stays in tune.",
}

ROLE_NOTES: Dict[str, str] = {
    "Lead vocalist": "As a lead, stage presence and projection matter: open posture, connection with the audience and a voice that carries without forcing.",
    "Backing vocalist": "Backing vocals need blend: match the lead's vowels, vibrato and dynamics, and stay slightly under the lead's volume.",
    "Choir / chorus member": "Choral singing needs blend, intonation and an alignment you can hold while carrying music; keep the folder at chest height so the head stays level.",
    "Solo / classical performer": "Solo classical performance needs a stable, noble stance, long legato lines and careful vowel purity.",
    "Music student": "Use each session to connect one technical point to one posture habit, and bring the notes to your next lesson.",
    "Vocal coach": "Use the scores as conversation starters with your students and compare sessions over time in the journal.",
}
