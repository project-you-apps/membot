"""The ingest redaction MODE -- one policy, shared by every builder that has a door.

⛔⛔ WHY THIS MODULE EXISTS AT ALL. On 2026-11-23 we measured eight ingest doors
that write a cart. Two redacted; six did not. The first fix wired
`membot/cartridge_builder.read_file`, and the second fix was about to wire
`tools/session_cartridge_builder.py` -- at which point the mode names, the env
var, the exception type and the "here is how to proceed" text would have existed
in TWO places.

⇒ ⭐ That is the same shape as the four copies of the builder itself, and the
  lesson from `tests/test_gauntlet_limits_do_not_drift.py` is that two copies of
  a NUMBER drift. Two copies of a POLICY drift worse, because the drift is
  invisible: both doors still refuse, they just refuse differently, and the user
  who sets the env var one door documents gets no protection from the other.

⇒ So the policy lives here, once, and every door imports it. This module has no
  dependencies beyond the standard library on purpose: a door must be able to
  import the policy without importing numpy, an embedder, or a cart format.

⚠ WHAT IS *NOT* HERE. How a given door reads its bytes, chunks them, or reports
progress is the door's own business and legitimately differs -- the membot
builder reads whole files keyed on extension, while the session builder streams
a 769 MB JSONL transcript line by line. Only the policy is shared.

THE POLICY, ruled by Andy on 2026-11-23:

    refuse   the DEFAULT. A finding stops the build. Nothing is written.
    redact   the value is replaced by a fingerprint; context survives.
    allow    ingest verbatim, because the user owns that choice.

⭐ The default refuses so that the FIRST build forces a choice rather than
  inheriting one. It is not "voluntary" -- it is mandatory with a deliberate
  opt-out, which is the root rule: make the safe thing structural and the unsafe
  thing require an act. Andy: "I don't volunteer for a default, it's just there
  already."

⛔ "ask me per hit" is DELIBERATELY ABSENT. A 40,000-passage build with 200 hits
  is 200 prompts, the user clicks through, and afterwards BELIEVES THEY REVIEWED
  IT -- strictly worse than accepting everything knowingly.
"""
import os

# ---------------------------------------------------------------------------
# The modes, and the one env var that selects them
# ---------------------------------------------------------------------------
#
# ⭐ ONE VARIABLE FOR EVERY DOOR. A user who sets this expects it to govern
#   ingest, not ingest-through-one-particular-script. If a door ever needs its
#   own override, it reads this first and narrows -- it does not invent a
#   second name.
REDACT_MODES = ("refuse", "redact", "allow")
REDACT_MODE_ENV = "MEMBOT_INGEST_REDACT"
DEFAULT_MODE = "refuse"


def mode() -> str:
    """Which ingest mode is in force. Unset, empty or UNRECOGNIZED means REFUSE.

    ⛔ An unrecognized value refuses rather than falling through to a permissive
    default. `MEMBOT_INGEST_REDACT=redcat` is a typo, and a typo that silently
    becomes "allow" is how a safe default stops being one.
    """
    m = (os.environ.get(REDACT_MODE_ENV) or "").strip().lower()
    return m if m in REDACT_MODES else DEFAULT_MODE


class IngestRefused(Exception):
    """Raised when a credential surface is ingested and no mode permits it.

    ⛔ RAISES rather than returning a flag. A flag can be ignored by calling the
    function on a line by itself and reading on; an exception cannot. Same
    reasoning as cart_gauntlet.admit().
    """


def how_to_proceed(review_log: str = "") -> str:
    """The remedy text every refusal ends with.

    ⭐ Shared because THIS is the part a user actually reads, and two doors that
    tell a user to do different things is worse than two doors that behave
    differently -- the user follows one set of instructions and concludes the
    other door is broken.
    """
    # ⛔ ASCII ONLY. This string ends up in an exception message, an exception
    #   message is console output, and the Windows console is cp1252 -- a marker
    #   glyph here either prints as `⇒` or kills the process while it is
    #   trying to explain itself. The glyphs stay in comments, which nothing
    #   prints. (Fifth time this has come up; it is a rule, not a preference.)
    lines = [
        f"  => Set {REDACT_MODE_ENV}=redact to ingest with the values replaced by",
        "     fingerprints (the passage and its context survive), or",
        f"     {REDACT_MODE_ENV}=allow to ingest them verbatim and own that choice.",
        "  The source file is UNTOUCHED either way. Nothing was written.",
    ]
    if review_log:
        lines.append(f"  Review trail: {review_log}")
    return "\n".join(lines)
