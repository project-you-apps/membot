"""The cart builder must redact at ingest, and must never touch the source file.

⛔⛔ WHAT THIS CLOSES. `memory_store` has redacted since it was written. **The cart
builder did not redact at all** -- measured 2026-11-23, `scan_bytes`, `redact_bytes`
and `classify_origin` were called from nowhere in the product.

⇒ So the SMALL write path was gated and the BULK one was open. `memory_store` adds
passages one at a time; the builder ingests whole document trees and transcript
archives, and the bulk route is the one that caused 2026-09-15.

⚠ WHY A BEHAVIOUR TEST AND NOT A UNIT TEST ON `redact`. `redact` already had tests and
they all passed, for four weeks, while nothing called the functions. ⛔ A unit test on
the scanner cannot tell you whether the door uses it -- which is the entire failure
mode here. ⇒ Every arm below goes through `read_file`, the real door.

THE ARMS

    1  refuse mode (the DEFAULT): a tier-2 secret stops the read
    2  ...and the SOURCE FILE IS BYTE-IDENTICAL afterwards       <- Andy's hard rule
    3  refuse mode: a tier-1 CREDENTIAL SURFACE stops the read even with benign
       content -- the arm that represents 2026-09-15
    4  redact mode: the secret is replaced by a fingerprint
    5  ...and the surrounding context SURVIVES                   <- spec section 4
    6  ...and the source file is STILL byte-identical
    7  allow mode: ingests verbatim, because the user owns that choice
    8  CONTROL: a clean file passes untouched in every mode
    9  CONTROL: the default with NO env var set is `refuse`
   10  a review-log line is written when something is found

⭐ Arm 8 is not optional. A "fix" that refused every file would pass arms 1-3 and make
the builder useless, which is the shape of a security control that is really an outage.

Run:  python tests/test_builder_redacts_at_ingest.py
"""
import io
import os
import shutil
import sys
import tempfile

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
MEMBOT = os.path.dirname(HERE)
sys.path.insert(0, MEMBOT)

import cartridge_builder as cb   # noqa: E402
import redact                    # noqa: E402

RESULTS = []
SECRET = "sk-ant-api03-" + "A" * 40
CLEAN_TEXT = "The chef approved the prep list and service went fine.\n"
SECRET_TEXT = f"We set the key to {SECRET} and deploys started working.\n"


def check(label, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f"   [{detail}]" if detail else ""))


def write(d, name, text):
    p = os.path.join(d, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        f.write(text)
    return p


def mode(m):
    if m is None:
        os.environ.pop(cb.REDACT_MODE_ENV, None)
    else:
        os.environ[cb.REDACT_MODE_ENV] = m


def read_bytes(p):
    with open(p, "rb") as f:
        return f.read()


def main():
    d = tempfile.mkdtemp(prefix="builder-redact-")
    # ⛔ THE VARIABLE IS `MEMBOT_REDACTION_LOG` -- corrected 2026-11-23. This had
    #   been MEMBOT_REDACT_REVIEW_LOG, which redact.py does not read, so every
    #   test run appended to the REPO's real review log and arm 10 asserted on a
    #   file that existed either way. ⇒ Found by a mutation check on the session
    #   builder's copy of this arm: it passed with the door neutered.
    log = os.path.join(d, "review.jsonl")
    os.environ["MEMBOT_REDACTION_LOG"] = log
    try:
        print("\nCART BUILDER INGEST REDACTION")
        print("=============================\n")

        # ---- 1-2 · refuse mode, tier 2, and the source survives --------------
        p = write(d, "notes.md", SECRET_TEXT)
        before = read_bytes(p)
        mode("refuse")
        try:
            cb.read_file(p)
            check("1  refuse mode REFUSES a tier-2 secret", False, "it returned instead")
        except cb.IngestRefused as e:
            check("1  refuse mode REFUSES a tier-2 secret", True)
            check("   ...and the message names the mode env var",
                  cb.REDACT_MODE_ENV in str(e))
        check("2  the SOURCE FILE is byte-identical afterwards",
              read_bytes(p) == before)

        # ---- 3 · tier 1: provenance alone, benign content --------------------
        # ⭐ THE 2026-09-15 ARM. The tool result carried the PATH; the content did
        #   not have to look like anything. Tier 1 does not read content at all.
        p1 = write(d, os.path.join(".ssh", "id_rsa"), CLEAN_TEXT)
        try:
            cb.read_file(p1)
            check("3  refuse mode REFUSES on PROVENANCE with benign content", False)
        except cb.IngestRefused:
            check("3  refuse mode REFUSES on PROVENANCE with benign content", True,
                  "tier 1, no secret in the bytes")

        # ---- 4-6 · redact mode -----------------------------------------------
        mode("redact")
        p2 = write(d, "notes2.md", SECRET_TEXT)
        before2 = read_bytes(p2)
        out = cb.read_file(p2)
        check("4  redact mode replaces the secret with a fingerprint",
              SECRET not in out and "[REDACTED:" in out)
        check("5  ...and the surrounding CONTEXT survives",
              "deploys started working" in out and "We set the key to" in out)
        check("6  ...and the source file is STILL byte-identical",
              read_bytes(p2) == before2)

        # ---- 7 · allow mode --------------------------------------------------
        mode("allow")
        p3 = write(d, "notes3.md", SECRET_TEXT)
        check("7  allow mode ingests verbatim - the user owns that choice",
              SECRET in cb.read_file(p3))

        # ---- 8 · CONTROL: clean files are untouched in every mode ------------
        ok_all = True
        pc = write(d, "clean.md", CLEAN_TEXT)
        for m in ("refuse", "redact", "allow"):
            mode(m)
            try:
                if cb.read_file(pc) != CLEAN_TEXT:
                    ok_all = False
            except Exception:
                ok_all = False
        check("8  CONTROL: a clean file passes untouched in ALL THREE modes", ok_all)

        # ---- 9 · CONTROL: the default is refuse ------------------------------
        mode(None)
        check("9  CONTROL: with no env var set, the mode is 'refuse'",
              cb._redact_mode() == "refuse", cb._redact_mode())
        p4 = write(d, "notes4.md", SECRET_TEXT)
        try:
            cb.read_file(p4)
            check("   ...and an unset env var therefore REFUSES", False)
        except cb.IngestRefused:
            check("   ...and an unset env var therefore REFUSES", True)

        # ---- 10 · the review trail -------------------------------------------
        # ⚠ Ingest redaction is destructive and unreviewable by nature, so a
        #   redaction nobody can audit is the part a reviewer asks about.
        # ⛔ ASSERTS GROWTH, NOT EXISTENCE -- see the note on `log` above.
        lines = []
        if os.path.exists(log):
            with open(log, "r", encoding="utf-8") as fh:
                lines = [ln for ln in fh if ln.strip()]
        check("10 review-log lines were written BY THIS RUN", len(lines) > 0,
              f"{len(lines)} line(s)")
        check("   ...and never the value itself, only a fingerprint",
              bool(lines) and all(SECRET not in ln for ln in lines))
    finally:
        mode(None)
        os.environ.pop("MEMBOT_REDACT_REVIEW_LOG", None)
        shutil.rmtree(d, ignore_errors=True)

    fails = sum(1 for r in RESULTS if not r)
    print("")
    print(f"VERDICT: {'PASS' if not fails else 'FAIL'}  ({len(RESULTS) - fails}/{len(RESULTS)})")
    if fails:
        print("")
        print("  Arms 1-3, 9: the builder can ingest a credential. That is the hole.")
        print("  Arms 2, 6:   the builder MODIFIED a source file. That is worse.")
        print("  Arm 8:       the fix refuses clean files, so the builder is unusable.")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
