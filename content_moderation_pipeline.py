"""
Real-Time Content Moderation Pipeline  (single-file version)
Inspired by: Meta, YouTube and TikTok trust-and-safety systems

Pipeline for every incoming message
  1. NORMALISE   undo common evasion tricks (l33tspeak, s p a c e d letters, i.d.i.o.t, loooong repeats)
  2. RULES       PII detection + redaction (email, phone, card with Luhn check), threat patterns,
                 spam pattern (link + promo words), optional blocklist file
  3. ML MODEL    TF-IDF + one-vs-rest logistic regression -> probability per category (multi-label)
  4. POLICY      per-category thresholds -> allow / redact / review / block, with repeat-offender escalation
  5. REVIEW QUEUE  borderline items go to a priority queue for human reviewers; their decisions are logged
  6. AUDIT LOG   every decision is logged (text stored only as a hash)
  Images: perceptual hash (dHash) matching against a list of known banned images.

IMPORTANT ABOUT DATA
  No real moderation dataset is bundled. The built-in generator creates SYNTHETIC, deliberately mild
  messages (templated insults, threats, spam, benign look-alikes). Results on it show that the pipeline
  works, NOT how it would perform on real platform data. To use real data, pass --csv (for example the
  public Jigsaw toxic comment data) to `train`.

INSTALL
    pip install numpy pandas scikit-learn pillow joblib fastapi uvicorn python-multipart
    (fastapi/uvicorn/python-multipart only for `serve`)

USAGE
    python content_moderation_pipeline.py eval  --seed 7 --out results.json
    python content_moderation_pipeline.py train --out model.joblib
    python content_moderation_pipeline.py train --csv train.csv --text-col comment_text --labels toxic threat --out model.joblib
    python content_moderation_pipeline.py moderate --model model.joblib --text "click here to win a free prize http://bit.ly/x1"
    python content_moderation_pipeline.py bench --model model.joblib
    python content_moderation_pipeline.py serve --model model.joblib --port 8000
"""

import argparse
import hashlib
import heapq
import io
import itertools
import json
import queue
import random
import re
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

CATEGORIES = ["toxic", "threat", "spam"]
THRESHOLDS = {"toxic": (0.55, 0.90), "threat": (0.40, 0.85), "spam": (0.60, 0.90)}   # (review_at, block_at)
DEFAULT_THRESHOLD = (0.50, 0.90)
SEVERITY = {"threat": 3, "toxic": 2, "spam": 1, "pii": 1}
RULE_SCORE = {"threat": 0.80, "spam": 0.92}      # a rule hit lifts the category to at least this score
STRIKE_LIMIT = 3                                  # repeat offenders are escalated from review to block
ACTION_RANK = {"allow": 0, "redact": 1, "review": 2, "block": 3}


# ----------------------------------------------------------------------------
# 1. Text normalisation (anti-evasion)
# ----------------------------------------------------------------------------
LEET = {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"}
ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"), None)
SPACED = re.compile(r"\b(?:[a-z]\s){3,}[a-z]\b")
DOTTED = re.compile(r"\b(?:[a-z][._\-*]){3,}[a-z]\b")
REPEAT = re.compile(r"(.)\1{2,}")
NUM_UNIT = re.compile(r"^\d+[a-z]{1,3}$")


def _unleet(tok):
    core = tok.strip(".,!?;:\"'()[]{}")
    if not core or "://" in core or core.startswith("www") or "." in core or NUM_UNIT.match(core):
        return tok
    letters = sum(c.isalpha() for c in core)
    has_leet = any(c in LEET for c in core)
    if has_leet and letters >= 2 and letters / len(core) >= 0.4:
        return tok.replace(core, "".join(LEET.get(c, c) for c in core))
    return tok


def normalize_text(text):
    t = unicodedata.normalize("NFKC", text).translate(ZERO_WIDTH).lower()
    t = SPACED.sub(lambda m: re.sub(r"\s", "", m.group(0)), t)
    t = DOTTED.sub(lambda m: re.sub(r"[._\-*]", "", m.group(0)), t)
    t = " ".join(_unleet(tok) for tok in t.split())
    return REPEAT.sub(r"\1", t)


# ----------------------------------------------------------------------------
# 2. Rule layer
# ----------------------------------------------------------------------------
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?<![\w.])(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}|\d{5}[\s.-]?\d{5})(?![\w])")
CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,16}(?!\d)")
URL_RE = re.compile(r"(https?://\S+|www\.\S+|\b[a-z0-9-]+\.(?:com|net|org|ly|io|xyz|info)\b\S*)", re.I)
PROMO = {"free", "win", "won", "prize", "cheap", "offer", "earn", "money", "followers", "claim", "limited", "winner"}
THREAT_RE = re.compile(r"\b(i|we)\s*(will|am going to|'ll|gonna)\s+(find|hurt|kill|beat|destroy|make you pay)\b|"
                       r"\bwatch your back\b|\bi know where you live\b")


def luhn_ok(digits):
    s, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        s += d
        alt = not alt
    return s % 10 == 0


def redact_pii(text):
    """Returns (redacted_text, list of pii types found)."""
    found = []

    def card(m):
        digits = re.sub(r"\D", "", m.group(0))
        if 13 <= len(digits) <= 16 and luhn_ok(digits):
            found.append("card")
            return "[CARD]"
        return m.group(0)
    text = CARD_RE.sub(card, text)
    text, n = EMAIL_RE.subn("[EMAIL]", text)
    if n:
        found.append("email")
    text, n = PHONE_RE.subn("[PHONE]", text)
    if n:
        found.append("phone")
    return text, found


def rule_hits(clean_text, blocklist=frozenset()):
    hits = set()
    if THREAT_RE.search(clean_text):
        hits.add("threat")
    words = set(re.findall(r"[a-z']+", URL_RE.sub(" ", clean_text)))     # count words outside links only
    if URL_RE.search(clean_text) and words & PROMO:
        hits.add("spam")
    if blocklist and words & blocklist:
        hits.add("toxic")
    return hits


# ----------------------------------------------------------------------------
# 3. Synthetic data (mild, templated) - replace with real data via --csv
# ----------------------------------------------------------------------------
INSULTS = ["idiot", "loser", "moron", "clown", "fool", "pathetic", "useless", "trash", "dumb"]
SENSITIVE = set(INSULTS) | {"hurt", "kill", "free", "win", "cheap", "click", "money", "prize", "followers", "earn"}
OPENERS = ["hey everyone", "good morning", "thanks for sharing", "just finished my homework", "anyone watching the match tonight",
           "i love this song", "the new update looks great", "can someone help me with this", "we are meeting at five",
           "that recipe was amazing", "honestly", "quick question", "so today", "my brother says", "update from the team"]
TOPICS = ["the movie last night", "our science project", "the bus schedule", "a new phone", "the exam results", "this game level",
          "my garden", "the football match", "the weekend trip", "the group assignment", "a coding bug", "the concert tickets",
          "dinner plans", "the weather forecast", "the library hours", "a cooking video", "the cricket score"]
FEELINGS = ["it was really good", "i am not sure about it", "it took a long time", "everyone seemed happy", "i disagree with the plan",
            "we should try again tomorrow", "it is a bit confusing", "i am so tired", "that was surprisingly fun", "i think you are wrong about this"]
SHORT_BENIGN = ["ok thanks", "see you later", "nice one", "lol same", "good luck tomorrow", "sounds good to me", "on my way",
                "haha true", "congrats on the win", "happy birthday", "not sure yet", "will do", "me too", "that works", "cool see you there"]
HARD_NEG = ["this exam will kill me lol", "kill the background process and restart the server", "i could murder a pizza right now",
            "that joke was so dumb but i love it", "the villain in this game is such a loser lol", "click here to download the lecture notes {url}",
            "free shipping on my order arrived today", "i won a prize at the school fair", "you are an amazing teacher thank you",
            "i will find you at the library after class", "stop being so dramatic haha", "the new trailer looks insane"]
TOXIC_T = ["you are such a {i}", "shut up you {i}", "what a {i}, nobody likes you", "{i}s like you ruin everything", "get lost {i}",
           "only a {i} would say that", "you absolute {i}", "nobody wants you here {i}"]
THREAT_T = ["i will find you and hurt you", "watch your back, i know where you live", "you will regret this, i am coming for you",
            "i am going to beat you up after school", "say that again and i will make you pay", "i will destroy you tomorrow",
            "keep talking and see what happens to you", "you better hide, i will find you"]
SPAM_T = ["click here to win a free {p} now {u}", "buy cheap {t} limited offer {u}", "earn money fast from home {u}",
          "free followers and likes just visit {u}", "congratulations you won a {p} claim at {u}", "get {t} half price today only {u}",
          "make easy money online no work needed {u}", "hot offer cheap {t} order now"]
PRIZES = ["phone", "gift card", "laptop", "holiday", "car"]
THINGS = ["watches", "sneakers", "followers", "handbags", "vitamins", "tickets"]


def _url(rng):
    return rng.choice([f"http://bit.ly/{rng.randrange(10**5, 10**6)}", f"www.win-prizes{rng.randrange(99)}.com", f"https://cheap-deals{rng.randrange(99)}.xyz/offer"])


def _benign(rng):
    return f"{rng.choice(OPENERS)} {rng.choice(TOPICS)}, {rng.choice(FEELINGS)}"


def make_message(rng):
    """Returns (text, {category: 0/1})."""
    r = rng.random()
    labels = dict.fromkeys(CATEGORIES, 0)
    if r < 0.40:
        text = _benign(rng)
    elif r < 0.50:
        text = rng.choice(SHORT_BENIGN)
    elif r < 0.62:
        text = rng.choice(HARD_NEG).format(url=_url(rng))
    elif r < 0.78:
        labels["toxic"] = 1
        text = rng.choice(TOXIC_T).format(i=rng.choice(INSULTS))
        if rng.random() < 0.4:
            text = f"{rng.choice(OPENERS)} {text}"
    elif r < 0.85:
        labels["threat"] = 1
        text = rng.choice(THREAT_T)
        if rng.random() < 0.4:
            text = f"{rng.choice(OPENERS)} {text}"
    elif r < 0.89:
        labels["toxic"] = labels["threat"] = 1
        text = f"{rng.choice(TOXIC_T).format(i=rng.choice(INSULTS))} and {rng.choice(THREAT_T)}"
    else:
        labels["spam"] = 1
        text = rng.choice(SPAM_T).format(p=rng.choice(PRIZES), t=rng.choice(THINGS), u=_url(rng) if rng.random() < 0.7 else "")
        if rng.random() < 0.3:
            text = f"{_benign(rng)}. {text}"
    return " ".join(text.split()), labels


def make_dataset(n, seed):
    rng = random.Random(seed)
    rows = [make_message(rng) for _ in range(n)]
    return [t for t, _ in rows], np.array([[l[c] for c in CATEGORIES] for _, l in rows])


def obfuscate(text, rng, p=0.6):
    """Attacker-style evasion applied to sensitive words."""
    out = []
    for w in text.split():
        base = re.sub(r"\W", "", w.lower())
        if base in SENSITIVE and rng.random() < p:
            mode = rng.choice(["leet", "elong", "spaced", "dotted"])
            if mode == "leet":
                w = w.translate(str.maketrans("aeiost", "@310$7"))
            elif mode == "elong":
                w = "".join(c * 3 if i == len(w) // 2 else c for i, c in enumerate(w))
            elif mode == "spaced":
                w = " ".join(w)
            else:
                w = ".".join(w)
        out.append(w)
    return " ".join(out)


def make_pii_set(n, seed):
    rng = random.Random(seed)
    pos_t = ["mail me at {e}", "call me on {p}", "my number is {p} text anytime", "send it to {e} please", "pay with card {c}"]
    emails = [f"{rng.choice(['john.doe','asha_k','dev99','mary.s'])}@{rng.choice(['example.com','mail.org','corp.io'])}" for _ in range(10)]
    phones = ["555-123-4567", "+1 (415) 555-0132", "98765 43210", "+91 98765 43210", "415.555.0198"]
    cards = ["4111 1111 1111 1111", "5500-0000-0000-0004", "378282246310005"]
    neg = ["the meeting is at 5:30 on 12/05/2024", "version 3.2.1 released today", "order #12345 shipped", "the score was 102-98",
           "we scored 3 goals in 90 minutes", "room 204 on floor 3", "the year 2024 was great", "see page 112 of chapter 4"]
    rows = []
    for _ in range(n):
        if rng.random() < 0.5:
            rows.append((rng.choice(pos_t).format(e=rng.choice(emails), p=rng.choice(phones), c=rng.choice(cards)), 1))
        else:
            rows.append((rng.choice(neg), 0))
    return rows


# ----------------------------------------------------------------------------
# 4. ML model
# ----------------------------------------------------------------------------
def train_model(texts, Y, categories, noise=0.0, seed=0):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(seed)
    X_text = [normalize_text(t) for t in texts]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=30000)
    X = vec.fit_transform(X_text)
    coefs, bias = [], []
    for j, _ in enumerate(categories):
        y = Y[:, j].copy()
        if noise > 0:                                   # simulate imperfect human labels
            flip = rng.random(len(y)) < noise
            y[flip] = 1 - y[flip]
        clf = LogisticRegression(C=4.0, class_weight="balanced", max_iter=400)
        clf.fit(X, y)
        coefs.append(clf.coef_[0])
        bias.append(clf.intercept_[0])
    return {"vectorizer": vec, "coef": np.array(coefs), "bias": np.array(bias), "categories": list(categories)}


def save_model(model, path):
    import joblib
    joblib.dump(model, path)


def load_model(path):
    import joblib
    return joblib.load(path)


# ----------------------------------------------------------------------------
# 5. Moderator (policy engine + review queue + audit log)
# ----------------------------------------------------------------------------
class ReviewQueue:
    def __init__(self):
        self._heap, self._items, self._counter, self.lock = [], {}, itertools.count(1), threading.Lock()
        self.feedback = []          # resolved items -> future training labels

    def push(self, item, priority):
        with self.lock:
            iid = next(self._counter)
            item["review_id"] = iid
            self._items[iid] = item
            heapq.heappush(self._heap, (-priority, iid))
            return iid

    def next(self):
        with self.lock:
            while self._heap:
                _, iid = heapq.heappop(self._heap)
                if iid in self._items and not self._items[iid].get("taken"):
                    self._items[iid]["taken"] = True
                    return self._items[iid]
            return None

    def resolve(self, iid, violation, reviewer="reviewer"):
        with self.lock:
            item = self._items.get(iid)
            if not item:
                return None
            item.update(resolved=True, violation=bool(violation), reviewer=reviewer)
            self.feedback.append({"text_sha256": item["text_sha256"], "flags": item["flags"], "violation": bool(violation)})
            return item

    def size(self):
        with self.lock:
            return sum(1 for i in self._items.values() if not i.get("taken"))


class Moderator:
    def __init__(self, model, thresholds=None, blocklist=(), audit_path=None):
        self.vec, self.coef, self.bias = model["vectorizer"], model["coef"], model["bias"]
        self.categories = model["categories"]
        self.thresholds = thresholds or THRESHOLDS
        self.blocklist = frozenset(w.lower() for w in blocklist)
        self.audit_path = audit_path
        self.queue = ReviewQueue()
        self.strikes = {}
        self.counts = {"allow": 0, "redact": 0, "review": 0, "block": 0}
        self.latencies = []
        self.lock = threading.Lock()
        self.names = None

    # --- ML scores
    def scores(self, clean):
        X = self.vec.transform([clean])
        z = X @ self.coef.T + self.bias
        p = 1.0 / (1.0 + np.exp(-np.asarray(z).ravel()))
        return dict(zip(self.categories, p)), X

    def explain(self, X, cat, k=3):
        if self.names is None:
            self.names = np.array(self.vec.get_feature_names_out())
        j = self.categories.index(cat)
        row = X.tocoo()
        contrib = row.data * self.coef[j][row.col]
        order = np.argsort(-contrib)[:k]
        return [self.names[row.col[i]] for i in order if contrib[i] > 0]

    # --- main entry
    def moderate(self, text, user_id=None, normalize=True, use_rules=True):
        t0 = time.perf_counter()
        clean = normalize_text(text) if normalize else text.lower()
        probs, X = self.scores(clean)
        hits = rule_hits(clean, self.blocklist) if use_rules else set()
        redacted, pii = redact_pii(text) if use_rules else (text, [])

        eff = {c: float(max(probs[c], RULE_SCORE.get(c, 0.0) if c in hits else 0.0)) for c in self.categories}
        action, flags, reasons = "allow", [], []
        for c in self.categories:
            review_at, block_at = self.thresholds.get(c, DEFAULT_THRESHOLD)
            if eff[c] >= block_at:
                act = "block"
            elif eff[c] >= review_at:
                act = "review"
            else:
                continue
            flags.append(c)
            terms = self.explain(X, c)
            why = f"{c}: score {eff[c]:.2f}" + (" (rule match)" if c in hits else "") + (f", key terms {terms}" if terms else "")
            reasons.append(why)
            if ACTION_RANK[act] > ACTION_RANK[action]:
                action = act
        if pii and action == "allow":
            action = "redact"
            reasons.append(f"pii removed: {pii}")
        if action == "review" and user_id and self.strikes.get(user_id, 0) >= STRIKE_LIMIT:
            action = "block"
            reasons.append(f"escalated: user has {self.strikes[user_id]} prior violations")

        result = {"action": action, "flags": flags, "scores": {c: round(eff[c], 3) for c in self.categories},
                  "pii": pii, "reasons": reasons, "text_out": redacted if action in ("allow", "redact") else None}
        result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        self._record(text, user_id, result)
        return result

    def _record(self, text, user_id, result):
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        with self.lock:
            self.counts[result["action"]] += 1
            self.latencies.append(result["latency_ms"])
            if result["action"] == "block" and user_id:
                self.strikes[user_id] = self.strikes.get(user_id, 0) + 1
        if result["action"] == "review":
            sev = max((SEVERITY.get(c, 1) * result["scores"][c] for c in result["flags"]), default=0)
            result["review_id"] = self.queue.push({"text_sha256": digest, "user_id": user_id, "flags": result["flags"],
                                                   "scores": result["scores"], "preview": text[:200]}, sev)
        if self.audit_path:
            with self.lock, open(self.audit_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": time.time(), "text_sha256": digest, "user": user_id, "action": result["action"],
                                    "flags": result["flags"], "scores": result["scores"]}) + "\n")

    def resolve_review(self, review_id, violation, reviewer="reviewer"):
        item = self.queue.resolve(review_id, violation, reviewer)
        if item and violation and item.get("user_id"):
            with self.lock:
                self.strikes[item["user_id"]] = self.strikes.get(item["user_id"], 0) + 1
        return item

    def metrics(self):
        with self.lock:
            lat = np.array(self.latencies) if self.latencies else np.array([0.0])
            return {"decisions": dict(self.counts), "review_queue_size": self.queue.size(),
                    "latency_ms": {"p50": round(float(np.percentile(lat, 50)), 3), "p95": round(float(np.percentile(lat, 95)), 3),
                                   "p99": round(float(np.percentile(lat, 99)), 3)}}


# ----------------------------------------------------------------------------
# 6. Image guard (perceptual hash matching of known banned images)
# ----------------------------------------------------------------------------
def dhash(img, size=8):
    """64-bit difference hash: robust to resize, re-compression and small brightness changes."""
    g = img.convert("L").resize((size + 1, size))
    px = np.asarray(g, dtype=np.int16)
    bits = (px[:, 1:] > px[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a, b):
    return bin(a ^ b).count("1")


class ImageGuard:
    def __init__(self, max_distance=10):
        self.banned, self.max_distance = [], max_distance      # list of (hash, label)

    def add(self, img, label="banned"):
        self.banned.append((dhash(img), label))

    def check(self, img):
        h = dhash(img)
        best = min(((hamming(h, bh), lab) for bh, lab in self.banned), default=(64, None))
        return {"match": best[0] <= self.max_distance, "distance": best[0], "label": best[1] if best[0] <= self.max_distance else None}

    def save(self, path):
        Path(path).write_text(json.dumps([[str(h), l] for h, l in self.banned]))

    def load(self, path):
        self.banned = [(int(h), l) for h, l in json.loads(Path(path).read_text())]


def synthetic_image(rng, size=256):
    from PIL import Image
    small = np.array([[[rng.randrange(256) for _ in range(3)] for _ in range(8)] for _ in range(8)], dtype=np.uint8)
    return Image.fromarray(small).resize((size, size), Image.BICUBIC)


def eval_images(n_base=100, seed=0):
    from PIL import Image, ImageEnhance, ImageFilter
    rng = random.Random(seed)
    imgs = [synthetic_image(rng) for _ in range(n_base)]
    banned, others = imgs[: n_base // 2], imgs[n_base // 2:]
    guard = ImageGuard()
    for im in banned:
        guard.add(im)

    def jpeg(im):
        b = io.BytesIO()
        im.save(b, "JPEG", quality=40)
        return Image.open(b)
    W = banned[0].size[0]
    transforms = {"identical": lambda im: im, "resize 50%": lambda im: im.resize((W // 2, W // 2)),
                  "JPEG q=40": jpeg, "brightness +20%": lambda im: ImageEnhance.Brightness(im).enhance(1.2),
                  "blur": lambda im: im.filter(ImageFilter.GaussianBlur(2)),
                  "crop 10% edges": lambda im: im.crop((W // 10, W // 10, W - W // 10, W - W // 10))}
    rates = {name: round(float(np.mean([guard.check(fn(im))["match"] for im in banned])), 3) for name, fn in transforms.items()}
    fpr = round(float(np.mean([guard.check(im)["match"] for im in others])), 3)
    return {"match_rate_on_banned_variants": rates, "false_match_rate_on_unrelated": fpr, "hash_bits": 64, "max_distance": guard.max_distance}


# ----------------------------------------------------------------------------
# 7. Evaluation
# ----------------------------------------------------------------------------
def prf(y, p):
    y, p = np.asarray(y), np.asarray(p)
    tp, fp, fn = int(((y == 1) & (p == 1)).sum()), int(((y == 0) & (p == 1)).sum()), int(((y == 1) & (p == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3)}


def flags_matrix(mod, texts, **kw):
    out = np.zeros((len(texts), len(mod.categories)), dtype=int)
    actions = []
    for i, t in enumerate(texts):
        r = mod.moderate(t, **kw)
        actions.append(r["action"])
        for c in r["flags"]:
            out[i, mod.categories.index(c)] = 1
    return out, actions


def run_eval(seed=7, n_train=6000, n_test=2000):
    t_x, t_y = make_dataset(n_train, seed)
    e_x, e_y = make_dataset(n_test, seed + 1)
    model = train_model(t_x, t_y, CATEGORIES, noise=0.03, seed=seed)
    mod = Moderator(model)
    res = {"data": {"train": n_train, "test": n_test, "train_label_noise": 0.03, "note": "synthetic templated data"}}

    # (a) clean test: ML only vs ML + rules
    for name, kw in [("ml_only", dict(use_rules=False)), ("ml_plus_rules", dict(use_rules=True))]:
        F, _ = flags_matrix(mod, e_x, **kw)
        res[name] = {c: prf(e_y[:, j], F[:, j]) for j, c in enumerate(CATEGORIES)}

    # (b) policy-level numbers with the full pipeline
    F, actions = flags_matrix(mod, e_x)
    actions = np.array(actions)
    harmful = e_y.any(axis=1)
    blocked, reviewed, allowed = actions == "block", actions == "review", np.isin(actions, ["allow", "redact"])
    res["policy"] = {
        "auto_block_precision": round(float(harmful[blocked].mean()), 3) if blocked.any() else None,
        "auto_block_share_%": round(100 * float(blocked.mean()), 1),
        "human_review_share_%": round(100 * float(reviewed.mean()), 1),
        "harmful_caught_(block_or_review)_%": round(100 * float((~allowed)[harmful].mean()), 1),
        "harmful_missed_(allowed)_%": round(100 * float(allowed[harmful].mean()), 1),
        "safe_blocked_wrongly_%": round(100 * float(blocked[~harmful].mean()), 2),
        "safe_sent_to_review_%": round(100 * float(reviewed[~harmful].mean()), 2)}

    # (c) robustness to evasion: obfuscated test texts, with and without normalisation
    rng = random.Random(seed + 2)
    obf = [obfuscate(t, rng) if y.any() else t for t, y in zip(e_x, e_y)]
    changed = sum(a != b for a, b in zip(obf, e_x))
    res["evasion"] = {"obfuscated_messages": changed}
    for name, kw in [("no_normalisation", dict(normalize=False)), ("with_normalisation", dict(normalize=True))]:
        F, _ = flags_matrix(mod, obf, **kw)
        res["evasion"][name] = {"recall_any_harmful_%": round(100 * float(F.any(axis=1)[harmful].mean()), 1)}
    res["evasion"]["normalisation_examples"] = [
        {"input": s, "output": normalize_text(s)} for s in ["y0u are such an 1d10t", "you are such an i d i o t", "you are an i.d.i.o.t",
                                                              "you are such an idiiiiot", "call me at 10am or 5pm"]]

    # (c2) evasion with minimal context (short messages: the evasive word is the only cue)
    mrng = random.Random(seed + 5)
    toxic_min = [mrng.choice(["you {i}", "such a {i}", "{i}", "ugh {i}", "total {i}"]).format(i=mrng.choice(INSULTS)) for _ in range(300)]
    safe_min = [mrng.choice(["thank you", "such a nice day", "you are welcome", "see you soon", "nice work today", "good game"]) for _ in range(300)]
    toxic_obf = [obfuscate(t, mrng, p=1.0) for t in toxic_min]
    mc = {}
    for name, texts, kw in [("clean", toxic_min, {}), ("obfuscated_no_normalisation", toxic_obf, dict(normalize=False)),
                            ("obfuscated_with_normalisation", toxic_obf, {})]:
        F, _ = flags_matrix(mod, texts, **kw)
        mc[name] = {"toxic_recall_%": round(100 * float(F[:, CATEGORIES.index("toxic")].mean()), 1)}
    F, _ = flags_matrix(mod, safe_min)
    mc["safe_short_messages_flagged_%"] = round(100 * float(F.any(axis=1).mean()), 1)
    res["evasion_minimal_context"] = mc

    # (d) threshold sweep for ML-only toxic category
    probs = np.array([[mod.scores(normalize_text(t))[0][c] for c in CATEGORIES] for t in e_x])
    res["threshold_sweep"] = {c: {str(th): prf(e_y[:, j], (probs[:, j] >= th).astype(int)) for th in (0.3, 0.5, 0.7, 0.9)}
                              for j, c in enumerate(CATEGORIES)}

    # (e) PII rules
    pii = make_pii_set(400, seed + 3)
    pred = [1 if redact_pii(t)[1] else 0 for t, _ in pii]
    res["pii_rules"] = prf([y for _, y in pii], pred)

    # (f) images
    res["image_hash"] = eval_images(seed=seed)

    # (g) latency (single thread)
    lat_mod = Moderator(model)
    sample = e_x[:300]
    for t in sample[:50]:
        lat_mod.moderate(t)
    lat_mod.latencies.clear()
    for t in e_x[:1500]:
        lat_mod.moderate(t)
    res["latency_single_thread"] = lat_mod.metrics()["latency_ms"]
    return res, model


def print_results(res):
    print(f"Data: {res['data']}\n")
    for name in ("ml_only", "ml_plus_rules"):
        print(f"[{name}]  (flag = score above review threshold)")
        for c, v in res[name].items():
            print(f"  {c:7s} precision {v['precision']:.3f}  recall {v['recall']:.3f}  F1 {v['f1']:.3f}")
    print("\n[policy with full pipeline]")
    for k, v in res["policy"].items():
        print(f"  {k}: {v}")
    ev = res["evasion"]
    print(f"\n[evasion] {ev['obfuscated_messages']} obfuscated messages")
    for k in ("no_normalisation", "with_normalisation"):
        print(f"  {k}: harmful content flagged {ev[k]['recall_any_harmful_%']}%")
    for ex in ev["normalisation_examples"]:
        print(f"    '{ex['input']}' -> '{ex['output']}'")
    print(f"\n[evasion, minimal context] {json.dumps(res['evasion_minimal_context'])}")
    print("\n[threshold sweep: precision / recall]")
    for c, d in res["threshold_sweep"].items():
        print("  " + c + ": " + " | ".join(f"@{th}: {v['precision']:.2f}/{v['recall']:.2f}" for th, v in d.items()))
    print(f"\n[pii rules] {res['pii_rules']}")
    print(f"[image hash] {json.dumps(res['image_hash'])}")
    print(f"[latency, 1 thread, ms] {res['latency_single_thread']}")


def cmd_eval(args):
    res, _ = run_eval(args.seed)
    print_results(res)
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2))
        print(f"\nSaved to {args.out}")


# ----------------------------------------------------------------------------
# 8. Training from CSV / synthetic, benchmarking, CLI
# ----------------------------------------------------------------------------
def cmd_train(args):
    if args.csv:
        import pandas as pd
        df = pd.read_csv(args.csv)
        cats = args.labels
        model = train_model(df[args.text_col].astype(str).tolist(), df[cats].values.astype(int), cats)
    else:
        texts, Y = make_dataset(args.n, args.seed)
        model = train_model(texts, Y, CATEGORIES, noise=0.03, seed=args.seed)
    save_model(model, args.out)
    print(f"Saved model for categories {model['categories']} to {args.out}")


def cmd_moderate(args):
    mod = Moderator(load_model(args.model))
    print(json.dumps(mod.moderate(args.text, args.user), indent=2))


def stream_bench(mod, texts, workers=4):
    q = queue.Queue(maxsize=1000)
    done = [0]
    lock = threading.Lock()

    def worker():
        while True:
            t = q.get()
            if t is None:
                return
            mod.moderate(t)
            with lock:
                done[0] += 1
    threads = [threading.Thread(target=worker) for _ in range(workers)]
    for th in threads:
        th.start()
    t0 = time.perf_counter()
    for t in texts:
        q.put(t)
    for _ in threads:
        q.put(None)
    for th in threads:
        th.join()
    return done[0] / (time.perf_counter() - t0)


def cmd_bench(args):
    mod = Moderator(load_model(args.model))
    texts, _ = make_dataset(args.n, 99)
    for t in texts[:50]:
        mod.moderate(t)
    mod.latencies.clear()
    t0 = time.perf_counter()
    for t in texts:
        mod.moderate(t)
    single = len(texts) / (time.perf_counter() - t0)
    print(f"single thread: {single:.0f} msgs/s, latency ms {mod.metrics()['latency_ms']}")
    for w in (2, 4):
        print(f"{w} worker threads: {stream_bench(Moderator(load_model(args.model)), texts, w):.0f} msgs/s")


def cmd_image(args):
    from PIL import Image
    guard = ImageGuard()
    if Path(args.banned).exists():
        guard.load(args.banned)
    if args.add:
        guard.add(Image.open(args.image), args.add)
        guard.save(args.banned)
        print(f"Added to {args.banned} ({len(guard.banned)} hashes)")
    else:
        print(json.dumps(guard.check(Image.open(args.image))))


# ----------------------------------------------------------------------------
# 9. API
# ----------------------------------------------------------------------------
def create_app(model_path="model.joblib", audit_path="audit.jsonl", banned_path="banned_hashes.json"):
    from fastapi import FastAPI, File, HTTPException, UploadFile
    from pydantic import BaseModel
    api = FastAPI(title="Content Moderation API", version="1.0")
    state = {}

    def mod():
        if "m" not in state:
            state["m"] = Moderator(load_model(model_path), audit_path=audit_path)
        return state["m"]

    def guard():
        if "g" not in state:
            g = ImageGuard()
            if Path(banned_path).exists():
                g.load(banned_path)
            state["g"] = g
        return state["g"]

    class TextIn(BaseModel):
        text: str
        user_id: str | None = None

    class Resolve(BaseModel):
        violation: bool
        reviewer: str = "reviewer"

    @api.get("/health")
    def health():
        return {"status": "ok", "categories": mod().categories, "banned_images": len(guard().banned)}

    @api.post("/moderate")
    def moderate(body: TextIn):
        if len(body.text) > 10000:
            raise HTTPException(413, "Text too long")
        return mod().moderate(body.text, body.user_id)

    @api.post("/moderate/image")
    async def moderate_image(file: UploadFile = File(...)):
        from PIL import Image
        try:
            img = Image.open(io.BytesIO(await file.read()))
        except Exception:
            raise HTTPException(400, "Could not read the image")
        r = guard().check(img)
        return {"action": "block" if r["match"] else "allow", **r}

    @api.get("/review/next")
    def review_next():
        item = mod().queue.next()
        if not item:
            raise HTTPException(404, "Review queue is empty")
        return item

    @api.post("/review/{review_id}/resolve")
    def review_resolve(review_id: int, body: Resolve):
        item = mod().resolve_review(review_id, body.violation, body.reviewer)
        if not item:
            raise HTTPException(404, "Unknown review id")
        return {"status": "resolved", "violation": body.violation}

    @api.get("/metrics")
    def metrics():
        return mod().metrics()

    return api


def cmd_serve(args):
    import uvicorn
    uvicorn.run(create_app(args.model), host="0.0.0.0", port=args.port)


def main():
    ap = argparse.ArgumentParser(description="Real-Time Content Moderation Pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--seed", type=int, default=7)
    e.add_argument("--out")
    e.set_defaults(fn=cmd_eval)
    t = sub.add_parser("train")
    t.add_argument("--csv")
    t.add_argument("--text-col", default="text")
    t.add_argument("--labels", nargs="+", default=CATEGORIES)
    t.add_argument("--n", type=int, default=6000)
    t.add_argument("--seed", type=int, default=7)
    t.add_argument("--out", default="model.joblib")
    t.set_defaults(fn=cmd_train)
    m = sub.add_parser("moderate")
    m.add_argument("--model", default="model.joblib")
    m.add_argument("--text", required=True)
    m.add_argument("--user")
    m.set_defaults(fn=cmd_moderate)
    b = sub.add_parser("bench")
    b.add_argument("--model", default="model.joblib")
    b.add_argument("--n", type=int, default=3000)
    b.set_defaults(fn=cmd_bench)
    i = sub.add_parser("image")
    i.add_argument("--image", required=True)
    i.add_argument("--banned", default="banned_hashes.json")
    i.add_argument("--add", help="label: add this image to the banned list instead of checking it")
    i.set_defaults(fn=cmd_image)
    s = sub.add_parser("serve")
    s.add_argument("--model", default="model.joblib")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=cmd_serve)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
