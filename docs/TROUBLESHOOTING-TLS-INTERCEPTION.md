# HTTPS fails but the browser works: TLS interception

**Read this first if anything reports `CERTIFICATE_VERIFY_FAILED`.**
Applies to VPS / Vector+ Studio, Membot, Mempack, the cart builder, and any tool of ours
that reaches the network.

ⓘ **This is the canonical page and there is deliberately only one copy.** It lives in the Membot
repository because that is the public one, and the other products link to it here rather than
repeating it — one copy to keep correct. ⇒ If you are editing a product README, link to
`https://github.com/project-you-apps/membot/blob/main/docs/TROUBLESHOOTING-TLS-INTERCEPTION.md`
rather than pasting any of this.

**What a TLS interception is, and why it breaks us and not your browser.** Something on your
own machine — usually antivirus software, sometimes a company network's web filter — opens your
encrypted connections to look inside them, then re-encrypts them before passing them along. To
do that it has to present *its own* certificate in place of the real one. Your browser accepts
that certificate, because the interceptor installed itself into the list of authorities the
**operating system** trusts. Python does not read that list — it carries its own — so our tools
see a certificate signed by someone they have never heard of and refuse the connection.

⇒ **That asymmetry is the whole signature: same machine, same address, browser fine, our
software failing.** For Membot it usually surfaces in one of two places — the very first search,
because the embedding model cannot be downloaded, or mounting a cart, which returns a **503**
that reads like a permissions problem rather than a network one.

⭐ **So: if a browser on this machine can reach the internet and our software cannot, this page
is almost certainly your answer. If both fail, or neither does, it is something else and you can
stop reading here.**

---

## The symptom

Something that must reach the internet fails, while a browser on the same machine reaches
the same address fine. Typical forms:

```
SSLError: CERTIFICATE_VERIFY_FAILED: unable to get local issuer certificate
SSLCertVerificationError: Basic Constraints of CA cert not marked critical
ConnectError: [SSL: CERTIFICATE_VERIFY_FAILED]
```

Where it shows up in practice:

| what breaks | how it looks to the user |
|---|---|
| cart builder / first search | model download hangs then fails |
| sign-in, cart grants, mount gate | mounting a cart returns **503**, reading like a permissions or server fault |
| droplet sync | pushes fail silently, every cycle, with nothing obviously wrong |
| any Supabase-backed feature | "service unavailable" |
| **git push / clone / fetch** | `SSL peer certificate or SSH remote key was not OK` — intermittent, so it reads like a network blip |

**The mount-gate case is the nastiest.** A TLS failure inside an access check is
indistinguishable, from the outside, from an access-control outage. On 2026-08-04 it cost
hours before the cause was found, and the error message said nothing about certificates.

---

## The cause

Consumer antivirus and corporate proxies inspect HTTPS by **intercepting it**: they
terminate the connection, present their own certificate signed by a CA they installed on
the machine, and re-encrypt onward. Confirmed culprits here: **Norton Web/Mail Shield**.
Others in the same family: Avast, AVG, Kaspersky, ESET, BitDefender, Zscaler, Palo Alto,
and most enterprise web gateways.

Browsers accept this because they verify against the **operating system's** trust store,
where the interceptor installed its root. Python does not: it verifies against a CA bundle
shipped inside the `certifi` package, which has never heard of that root.

Norton's certificate additionally has its **Basic Constraints extension not marked
critical**, which OpenSSL 3.x rejects outright even if you did trust the issuer.

So: same machine, same URL, browser fine, our software fails. That asymmetry is the
signature — if you see it, stop looking at the application and look here.

---

## The fix, and what it does not do

We use [`truststore`](https://pypi.org/project/truststore/), which routes verification
through the OS trust store — the same decision the browser already makes.

```python
import truststore
truststore.inject_into_ssl()
```

Called at import in `membot/membot_server.py`, `membot/cartridge_builder.py`,
`vector-plus-studio-repo/api/main.py`, and `tools/droplet_sync.py`. It is declared in each
product's `requirements.txt`, so a normal install gets it.

> **Verification stays fully ON.** This changes *where trust comes from*, not *whether it is
> checked*. Certificates are still validated, hostnames still matched, expiry still enforced.

**We deliberately do not disable verification.** `verify=False` or an unverified
`SSLContext` would also make the symptom go away, and would silently travel into every
product and customer install that copied it. Andy's call, 2026-07-30, and the reason there
is no such line anywhere in our code.

If the package is missing the code degrades to the certifi bundle and prints a diagnostic
naming the cause — correct behaviour on any machine that is *not* intercepting TLS.

---

## Three tools, one cause, three fixes

Each language and tool ships its own trust store, so the same intercepted connection has to
be fixed once per ecosystem. Confirmed on this machine, all traced to Norton:

| tool | symptom | fix |
|---|---|---|
| Python (studio, membot, cart builder) | `CERTIFICATE_VERIFY_FAILED` | `truststore.inject_into_ssl()` at import; in every `requirements.txt` |
| `git` over HTTPS | `SSL peer certificate or SSH remote key was not OK` | `git config --global http.sslBackend schannel` |
| browsers | *none* | already use the OS store — which is why the problem looks like "our software is broken" |

**git is the sneaky one.** It defaults to `http.sslBackend = openssl`, which uses git's own
bundled CA set, and it fails **intermittently** — several pushes succeeded on 2026-08-05 before
one failed. That makes it read as a flaky network rather than a configuration fact, and
retrying sometimes "fixes" it, which teaches exactly the wrong lesson. Check the backend:

```bash
git config --get http.sslBackend        # openssl -> will fail behind interception
git config --global http.sslBackend schannel
```

`schannel` is Windows' own TLS stack, so git then trusts what the machine trusts. Same
principle as truststore, same guarantee: verification stays fully on.

---

## For an IT administrator

If this reaches you, the software is behaving correctly and the machine's security stack is
the variable. Useful facts:

1. **Nothing here needs to be turned off.** Our software verifies certificates against the
   Windows/macOS store. If your interception CA is installed there — it will be, or the
   browser would complain too — everything works.
2. **Confirm the interceptor** by looking at what issued the certificate:
   ```bash
   python -c "import ssl,socket; ctx=ssl.create_default_context(); s=ctx.wrap_socket(socket.create_connection(('project-you.app',443)),server_hostname='project-you.app'); print(dict(x[0] for x in s.getpeercert()['issuer']))"
   ```
   An issuer naming your security vendor rather than a public CA confirms interception.
3. **If it still fails after `pip install truststore`**, the interception root is not in the
   OS store. Install it there — that is a machine-configuration fix, not an application one.
4. **Do not** set `PYTHONHTTPSVERIFY=0`, `REQUESTS_CA_BUNDLE` to an empty value, or ask for
   a build with verification disabled. Those turn off a real protection to work around a
   configuration problem, and they are permanent in a way this is not.

---

## Quick check

```bash
pip install truststore
python -c "import truststore, ssl, socket; truststore.inject_into_ssl(); \
ctx=ssl.create_default_context(); \
s=ctx.wrap_socket(socket.create_connection(('project-you.app',443)),server_hostname='project-you.app'); \
print('TLS OK, issuer:', dict(x[0] for x in s.getpeercert()['issuer']))"
```

Prints `TLS OK` with an issuer name. If the issuer is your antivirus or proxy, interception
is confirmed and handled. If this command fails, the problem is below our software and item
3 above applies.

---

## History

- **2026-07-30** — found while diagnosing droplet sync failures. `droplet_sync` had been
  failing on **every cycle, unwatched**, for an unknown period. Andy chose `truststore` over
  an unverified context specifically so no disabled-security line could be inherited by a
  shipped product.
- **2026-08-04** — the follow-up to apply it across the other products had not been done. It
  broke a cart build (worked around with `HF_HUB_OFFLINE=1`) and then the studio's mount
  gate, which failed closed and returned 503 on every cart. Applied everywhere and declared
  in every `requirements.txt` the same day.

The lesson worth carrying: **a decision applied to one file is not a decision applied.** The
follow-up was logged on 07-30 and the logging is what made it feel handled.
