"""User-study backend: hands out trials, records answers, and serves the admin results. Python stdlib only.

    python3 userstudy/server.py --new-token          # write a random admin token to userstudy/data/admin_token.txt
    python3 userstudy/server.py --port 8765          # behind nginx (nginx serves site/, proxies /api/ here)
    python3 userstudy/server.py --port 8765 --serve-static   # local test without nginx: http://localhost:8765/

Every trial is a two-alternative forced choice: one clip rendered by Ours and by one baseline (Vanilla, B1 or
MiniMax-H3), side by side (A left, B right). The participant picks the better video on two questions: motion (follows
the arrows) and realism. Clips = the 22 examples of the project page (build.py), 22 x 3 = 66 pairs. Each participant
sees every clip once, each with one baseline (8/7/7), Ours on the left in half of them; the baselines rotate so that
every 3 participants cover all 66 pairs once (the least covered rotation goes to the next participant). Plus --catch
attention checks on other bench clips: the real clip played forward vs. reversed; the forward one must win the
motion question. Result: Ours' win rate against each baseline.

State is an append-only JSONL log (userstudy/data/responses.jsonl) replayed at start-up; one process, one lock.
No IPs or other personal data are stored.
"""

import argparse
import csv
import hmac
import io
import json
import os
import random
import secrets
import threading
import time
import uuid
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.join(HERE, "site")
DATA = os.path.join(HERE, "data")
MANIFEST = os.path.join(DATA, "manifest.json")
TOKEN_FILE = os.path.join(DATA, "admin_token.txt")
PENDING_S = 2 * 3600  # an unanswered assignment counts toward coverage for this long
SLOTS = "AB"          # A = left, B = right
REF = "ours"          # every comparison is Ours vs. one baseline
QUESTIONS = ("q1", "q2")  # q1 = motion (follows the arrows), q2 = realism

LOCK = threading.Lock()
STATE = {"sessions": {}, "man": None, "man_mtime": 0}
CFG = {}


# ------------------------------------------------------------------ state
def manifest():
    m = os.path.getmtime(MANIFEST)
    if m != STATE["man_mtime"]:
        STATE["man"], STATE["man_mtime"] = json.load(open(MANIFEST)), m
    return STATE["man"]


def log(ev):
    ev["t"] = time.time()
    with open(CFG["log"], "a") as f:
        f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    apply(ev)


def apply(ev):
    S = STATE["sessions"]
    if ev["type"] == "session":
        S[ev["pid"]] = {"created": ev["t"], "trials": ev["trials"], "answers": {}, "finish": None}
    elif ev["type"] == "answer" and ev["pid"] in S:
        S[ev["pid"]]["answers"][ev["i"]] = ev
    elif ev["type"] == "finish" and ev["pid"] in S:
        S[ev["pid"]]["finish"] = ev


def replay():
    if os.path.exists(CFG["log"]):
        for line in open(CFG["log"]):
            if line.strip():
                apply(json.loads(line))


# ------------------------------------------------------------------ trials
def baselines(man):
    return [m for m in man["methods"] if m != REF]


def coverage():
    """(clip, baseline) -> answered + recently assigned count (comparison trials only)."""
    cnt, now = {}, time.time()
    for s in STATE["sessions"].values():
        fresh = now - s["created"] < PENDING_S
        for t in s["trials"]:
            if t["kind"] == "pair" and (t["i"] in s["answers"] or fresh):
                k = (t["clip"], t["base"])
                cnt[k] = cnt.get(k, 0) + 1
    return cnt


def rotations(man):
    """the len(bases) assignments clip -> baseline that together cover every (clip, baseline) pair once: rotation r
    gives the k-th clip (sorted) baseline (k + r) mod 3, so each baseline gets ~1/3 of the clips (22 -> 8/7/7)."""
    clips, bases = sorted(man["full_clips"]), baselines(man)
    return [[(c, bases[(k + r) % len(bases)]) for k, c in enumerate(clips)] for r in range(len(bases))]


def new_trials(man):
    """--trials comparisons: one rotation (the least covered one, so every 3 participants cover all pairs once and a
    dropout's pairs go to the next people), all clips once each; Ours on the left in half of them."""
    rng = random.Random()
    n = CFG["trials"]
    cnt = coverage()
    rots = rotations(man)
    rng.shuffle(rots)
    rot = min(rots, key=lambda r: sum(cnt.get(p, 0) for p in r))  # random among ties
    chosen = rot[:]
    rng.shuffle(chosen)
    chosen.sort(key=lambda p: cnt.get(p, 0))  # fewer than all clips: least covered first
    chosen = chosen[:n]
    if n > len(chosen):  # more trials than clips: add pairs of the other rotations, least covered first
        rest = [p for r in rots for p in r if p not in chosen]
        rng.shuffle(rest)
        chosen += sorted(rest, key=lambda p: cnt.get(p, 0))[:n - len(chosen)]
    rng.shuffle(chosen)
    left = [True] * (len(chosen) // 2) + [False] * (len(chosen) - len(chosen) // 2)  # Ours left in half the trials
    rng.shuffle(left)
    trials = [{"kind": "pair", "clip": c, "base": b, "order": [REF, b] if l else [b, REF]}
              for (c, b), l in zip(chosen, left)]
    catch = [c for c, v in man["clips"].items() if "catch" in v]  # bench clips outside the study (build.py)
    for c in rng.sample(catch, min(CFG["catch"], len(catch))):
        order = ["gt_fwd", "gt_rev"]
        rng.shuffle(order)
        trials.insert(rng.randint(min(2, len(trials)), len(trials)), {"kind": "catch", "clip": c, "order": order})
    for i, t in enumerate(trials):
        t["i"] = i
    return trials


def video_url(man, clip, key):
    v = man["clips"][clip]
    return v["catch"][key[3:]] if key.startswith("gt_") else v["videos"][key]


def public(man, s):
    out = []
    for t in s["trials"]:
        c = man["clips"][t["clip"]]
        out.append({"i": t["i"], "image": c["image"], "pokes": c["pokes"], "credit": c.get("credit"),
                    "videos": [video_url(man, t["clip"], k) for k in t["order"]]})
    return out


def valid_choice(x):
    return isinstance(x, str) and len(x) == 1 and x in SLOTS


# ------------------------------------------------------------------ results
def picked(t, a, q):
    """the method (or gt_fwd / gt_rev) chosen on question q."""
    return t["order"][SLOTS.index(a[q])]


def catch_ok(t, a):
    return picked(t, a, "q1") == "gt_fwd"


def participants(exclude_failed):
    """per participant: info row + list of (trial, answer) of answered comparison trials."""
    people, data = [], {}
    for pid, s in STATE["sessions"].items():
        tr = {t["i"]: t for t in s["trials"]}
        ch = [(tr[i], a) for i, a in s["answers"].items() if tr[i]["kind"] == "catch"]
        ok = sum(catch_ok(t, a) for t, a in ch)
        passed = ok == len(ch)
        rts = sorted(a.get("rt_ms") or 0 for a in s["answers"].values())
        fin = s["finish"] or {}
        people.append({"pid": pid[:8], "started": time.strftime("%m-%d %H:%M", time.localtime(s["created"])),
                       "answered": len(s["answers"]), "trials": len(s["trials"]), "finished": bool(s["finish"]),
                       "catch": f"{ok}/{len(ch)}", "passed": passed,
                       "median_rt_s": round(rts[len(rts) // 2] / 1000, 1) if rts else None,
                       "familiar": fin.get("familiar", ""), "comment": fin.get("comment", "")})
        if exclude_failed and not passed:
            continue
        got = [(tr[i], a) for i, a in sorted(s["answers"].items()) if tr[i]["kind"] == "pair"]
        if got:
            data[pid] = got
    return people, data


def per_person_stats(data, bases):
    """pid -> question -> baseline -> [Ours wins, comparisons]."""
    out = {}
    for pid, trials in data.items():
        st = {q: {b: [0, 0] for b in bases} for q in QUESTIONS}
        for t, a in trials:
            for q in QUESTIONS:
                st[q][t["base"]][0] += picked(t, a, q) == REF
                st[q][t["base"]][1] += 1
        out[pid] = st
    return out


def pooled(stats, pids, bases):
    """question -> baseline -> Ours' win rate over all comparisons of these participants (None if none)."""
    res = {}
    for q in QUESTIONS:
        res[q] = {}
        for b in bases:
            w = sum(stats[p][q][b][0] for p in pids)
            n = sum(stats[p][q][b][1] for p in pids)
            res[q][b] = w / n if n else None
    return res


def ci(vals):
    vals = sorted(vals)
    return vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))]


def summary(man, exclude_failed, iters=2000):
    """Ours' win rate vs. each baseline + 95% CIs from a bootstrap over participants (the unit that is sampled)."""
    bases = baselines(man)
    people, data = participants(exclude_failed)
    out = {"methods": man["methods"], "bases": bases, "labels": man["labels"], "ref": REF, "people": people,
           "n_people": len(data), "n_answers": sum(len(v) for v in data.values()),
           "n_clips": len({t["clip"] for v in data.values() for t, _ in v}),
           "n_pairs": len({(t["clip"], t["base"]) for v in data.values() for t, _ in v}),
           "n_pairs_total": len(man["full_clips"]) * len(bases), "exclude_failed": exclude_failed,
           "catch": {"passed": sum(p["passed"] for p in people if p["catch"] != "0/0"),
                     "checked": sum(p["catch"] != "0/0" for p in people)}}
    if not data:
        return out
    stats = per_person_stats(data, bases)
    pids = list(stats)
    est = pooled(stats, pids, bases)
    rng = random.Random(0)
    boots = [pooled(stats, [rng.choice(pids) for _ in pids], bases) for _ in range(iters)]
    for q in QUESTIONS:
        for b in bases:
            if est[q][b] is None:
                continue
            lo, hi = ci([x[q][b] for x in boots if x[q][b] is not None])
            est[q][b] = {"v": est[q][b], "lo": lo, "hi": hi,
                         "wins": sum(stats[p][q][b][0] for p in pids), "n": sum(stats[p][q][b][1] for p in pids)}
    out["est"] = est
    return out


def to_csv(man):
    """one row per answered trial (comparisons and attention checks)."""
    passed = {p["pid"]: p["passed"] for p in participants(False)[0]}
    cols = ["pid", "trial", "kind", "clip", "baseline", "ours_side", "pick_q1", "pick_q2", "ours_wins_q1",
            "ours_wins_q2", "rt_ms", "passed_catch", "answered_at"]
    buf = io.StringIO()
    w = csv.DictWriter(buf, cols)
    w.writeheader()
    for pid, s in STATE["sessions"].items():
        for i, a in sorted(s["answers"].items()):
            t = s["trials"][i]
            p1, p2 = picked(t, a, "q1"), picked(t, a, "q2")
            pair = t["kind"] == "pair"
            w.writerow({"pid": pid, "trial": i, "kind": t["kind"], "clip": t["clip"],
                        "baseline": t.get("base", ""),
                        "ours_side": ("left" if t["order"][0] == REF else "right") if pair else "",
                        "pick_q1": p1, "pick_q2": p2,
                        "ours_wins_q1": int(p1 == REF) if pair else "", "ours_wins_q2": int(p2 == REF) if pair else "",
                        "rt_ms": a.get("rt_ms", ""), "passed_catch": passed[pid[:8]],
                        "answered_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(a["t"]))})
    return buf.getvalue()


# ------------------------------------------------------------------ http
class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=SITE, **k)

    def log_message(self, fmt, *args):  # no client addresses in the logs
        pass

    def static_get(self):
        """Static files with single byte ranges (206): Safari / iOS will not play an mp4 without them."""
        rng = self.headers.get("Range", "")
        path = self.translate_path(self.path)
        if not (rng.startswith("bytes=") and "," not in rng and os.path.isfile(path)):
            return super().do_GET()
        size = os.path.getsize(path)
        a, _, b = rng[6:].strip().partition("-")
        try:
            if a:
                start, end = int(a), (int(b) if b else size - 1)
            else:  # suffix range: the last b bytes
                start, end = max(0, size - int(b)), size - 1
        except ValueError:
            return super().do_GET()
        end = min(end, size - 1)
        if start > end or start >= size:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 16, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def end_headers(self):
        path = urlparse(self.path).path
        if self.command == "GET" and not path.startswith("/api/"):
            sent = b"".join(getattr(self, "_headers_buffer", [])).lower()
            # advertise byte ranges on full responses too (only if not already sent by static_get)
            if b"accept-ranges" not in sent:
                self.send_header("Accept-Ranges", "bytes")
            # media names are content hashes: cache them; html / js / css must revalidate (no stale app after edits)
            if b"cache-control" not in sent:
                self.send_header("Cache-Control", "public, max-age=604800" if path.endswith((".mp4", ".jpg"))
                                 else "no-cache")
        super().end_headers()

    def list_directory(self, path):  # --serve-static without nginx: never list site/ or media/
        self.send(404, {"error": "not found"})
        return None

    def send(self, code, body, ctype="application/json; charset=utf-8", extra=None):
        data = body if isinstance(body, bytes) else (
            body.encode() if isinstance(body, str) else json.dumps(body, ensure_ascii=False).encode())
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > 20000:
            raise ValueError("body too large")
        return json.loads(self.rfile.read(n) or b"{}")

    def admin_ok(self):
        tok = CFG.get("token")
        got = self.headers.get("Authorization", "").removeprefix("Bearer ").strip()
        return bool(tok) and hmac.compare_digest(got.encode(), tok.encode())

    def do_GET(self):
        u = urlparse(self.path)
        if not u.path.startswith("/api/"):
            if CFG["serve_static"]:
                return self.static_get()
            return self.send(404, {"error": "not found"})
        try:
            with LOCK:
                man = manifest()
                if u.path in ("/api/admin/summary", "/api/admin/answers.csv"):
                    if not CFG.get("token"):
                        return self.send(503, {"error": "admin disabled: no token configured"})
                    if not self.admin_ok():
                        return self.send(401, {"error": "invalid token"})
                    if u.path.endswith(".csv"):
                        return self.send(200, to_csv(man), "text/csv; charset=utf-8",
                                         {"Content-Disposition": 'attachment; filename="userstudy_answers.csv"'})
                    ex = parse_qs(u.query).get("exclude_failed", ["0"])[0] == "1"
                    return self.send(200, summary(man, ex))
            return self.send(404, {"error": "not found"})
        except Exception as e:  # noqa: BLE001
            return self.send(500, {"error": type(e).__name__})

    def do_POST(self):
        u = urlparse(self.path)
        try:
            b = self.body()
            with LOCK:
                man = manifest()
                if u.path == "/api/session":
                    pid = b.get("pid")
                    s = STATE["sessions"].get(pid) if isinstance(pid, str) else None
                    if s is None:
                        pid = uuid.uuid4().hex
                        log({"type": "session", "pid": pid, "trials": new_trials(man)})
                        s = STATE["sessions"][pid]
                    return self.send(200, {"pid": pid, "trials": public(man, s),
                                           "answered": sorted(s["answers"]), "finished": bool(s["finish"])})
                if u.path == "/api/answer":
                    s = STATE["sessions"].get(b.get("pid"))
                    i = b.get("i")
                    if s is None or not isinstance(i, int) or not 0 <= i < len(s["trials"]) \
                            or not all(valid_choice(b.get(q)) for q in QUESTIONS):
                        return self.send(400, {"error": "bad answer"})
                    rt = b.get("rt_ms")
                    log({"type": "answer", "pid": b["pid"], "i": i, "q1": b["q1"], "q2": b["q2"],
                         "rt_ms": int(rt) if isinstance(rt, (int, float)) else None})
                    return self.send(200, {"ok": True})
                if u.path == "/api/finish":
                    if b.get("pid") not in STATE["sessions"]:
                        return self.send(400, {"error": "unknown session"})
                    log({"type": "finish", "pid": b["pid"], "familiar": str(b.get("familiar", ""))[:20],
                         "comment": str(b.get("comment", ""))[:2000]})
                    return self.send(200, {"ok": True})
            return self.send(404, {"error": "not found"})
        except (ValueError, json.JSONDecodeError):
            return self.send(400, {"error": "bad request"})
        except Exception as e:  # noqa: BLE001
            return self.send(500, {"error": type(e).__name__})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--trials", type=int, default=22, help="comparisons (Ours vs. one baseline) per participant")
    ap.add_argument("--catch", type=int, default=2, help="attention-check trials per participant")
    ap.add_argument("--log", default=os.path.join(DATA, "responses.jsonl"))
    ap.add_argument("--serve-static", action="store_true", help="also serve site/ (local testing without nginx)")
    ap.add_argument("--new-token", action="store_true", help="write a new admin token and exit")
    a = ap.parse_args()
    os.makedirs(DATA, exist_ok=True)
    if a.new_token:
        fd = os.open(TOKEN_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.write(fd, (secrets.token_urlsafe(24) + "\n").encode())
        os.close(fd)
        print(f"admin token written to {TOKEN_FILE}")
        return
    CFG.update(trials=a.trials, catch=a.catch, log=a.log, serve_static=a.serve_static,
               token=os.environ.get("STUDY_ADMIN_TOKEN") or (
                   open(TOKEN_FILE).read().strip() if os.path.exists(TOKEN_FILE) else None))
    man = manifest()
    assert REF in man["methods"], f"manifest has no '{REF}': rerun userstudy/build.py"
    replay()
    print(f"{len(STATE['sessions'])} sessions replayed; methods {man['methods']}; "
          f"admin {'on' if CFG['token'] else 'OFF (no token)'}; http://{a.host}:{a.port}/", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
