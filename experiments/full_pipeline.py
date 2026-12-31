
# 0. SETUP



from pathlib import Path
from collections import Counter, defaultdict
from array import array
from email import policy
from email.parser import BytesParser
import os, re, math, json, time, random, hashlib, hmac
import shutil, tarfile, subprocess, pickle, gzip, warnings, zipfile

import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from IPython.display import display
from scipy.stats import hypergeom
from scipy.special import digamma
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

OLD_DIR = Path(__file__).resolve().parent.parent / "data"
OLD_ZIP = OLD_DIR / "forense_cloud_tifs_complete_results.zip"

SAVE_DIR = Path(os.environ.get("FORENSE_OUTPUT", str(Path(__file__).resolve().parent.parent / "results" / "full")))
RESULTS_DIR = SAVE_DIR / "results"
TABLE_DIR = RESULTS_DIR / "tables"
FIG_DIR = RESULTS_DIR / "figures"
CACHE_DIR = SAVE_DIR / "cache"
for d in [SAVE_DIR, RESULTS_DIR, TABLE_DIR, FIG_DIR, CACHE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

ROOT = Path(os.environ.get("FORENSE_DATA", str(Path(__file__).resolve().parent.parent / "data")))
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
ARCHIVE = DATA_DIR / "enron_mail_20150507.tar.gz"
MAILDIR = DATA_DIR / "maildir"

ENRON_URLS = [
    "https://www.cs.cmu.edu/~enron/enron_mail_20150507.tar.gz",
]

MAX_VOCAB = 50_000
MIN_DF = 5
NUM_QUERIES = 1_000

# Fixed physical frame: 64-byte public header + 12-byte nonce +
# 4004-byte plaintext + 16-byte GCM tag = 4096 bytes.
WIRE_FRAME_BYTES = 4096
FRAME_HEADER_BYTES = 64
AEAD_NONCE_BYTES = 12
AEAD_TAG_BYTES = 16
FRAME_PLAINTEXT_BYTES = WIRE_FRAME_BYTES - FRAME_HEADER_BYTES - AEAD_NONCE_BYTES - AEAD_TAG_BYTES
POSTING_INTERNAL_HEADER_BYTES = 24
assert FRAME_PLAINTEXT_BYTES == 4004

QUERY_HEADER_BYTES = 32
TOKEN_BYTES = 32
CURRENT_MANIFEST_BYTES = 48  # root32 + ver8 + b4 + df4
MM_MANIFEST_BYTES = 44       # root32 + ver8 + q4
BLOCK_PAD_CLASSES = [2**i for i in range(18)]

AUX_FRACTIONS = [0.01,0.05,0.10,0.20,0.50,1.00]
AUX_SEEDS = [11,22,33,44,55,66,77,88,99,111]

REPEAT_TARGET_QUERIES = 10_000
REPEAT_AUX_QUERIES = 50_000
REPEAT_ZIPF_S = 1.10
REPEAT_TARGET_SEEDS = [101,202,303,404,505]
REPEAT_AUX_SEED = 9001

CRYPTO_SAMPLE_TERMS = 1_000
CRYPTO_TRIALS = 3_000
LOCAL_META_TRIALS = 1_000


# Deterministic keys reproduce experiments only. Never use them in deployment.
TOKEN_KEY = hashlib.sha256(b"ForenSE-Cloud-V2-token-key").digest()
AEAD_KEY = hashlib.sha256(b"ForenSE-Cloud-V2-aead-key").digest()
NONCE_KEY = hashlib.sha256(b"ForenSE-Cloud-V2-nonce-key").digest()
LOCAL_KEY = hashlib.sha256(b"ForenSE-Cloud-V2-local-key").digest()

print("SAVE_DIR:", SAVE_DIR)
print("FRAME_PLAINTEXT_BYTES:", FRAME_PLAINTEXT_BYTES)


# 1. RECOVER TERM STATS + ENRON + TOKENIZATION


def locate_term_stats():
    """
    Locate the COMPLETE term-statistics table robustly.
    Prefer a table with exactly 50,000 rows and 50,000 unique terms.
    """
    candidates = []

    direct = [
        OLD_DIR/"table_term_index_stats_q1.csv",
        OLD_DIR/"results"/"tables"/"table_term_index_stats.csv",
    ]
    candidates.extend([p for p in direct if p.exists()])

    if OLD_ZIP.exists():
        restore = ROOT/"old_results"
        restore.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(OLD_ZIP, "r") as zf:
            zf.extractall(restore)
        candidates.extend(sorted(restore.rglob("table_term_index_stats*.csv")))

    # Unique paths, stable order.
    uniq = []
    seen = set()
    for p in candidates:
        key = str(Path(p).resolve())
        if key not in seen:
            uniq.append(Path(p))
            seen.add(key)

    if not uniq:
        return None

    diagnostics = []
    valid = []

    for p in uniq:
        try:
            tmp = pd.read_csv(p, keep_default_na=False)
            if "term" not in tmp.columns or "df" not in tmp.columns:
                diagnostics.append((str(p), len(tmp), None, "missing term/df"))
                continue

            terms = tmp["term"].astype(str)
            n_rows = len(tmp)
            n_unique = int(terms.nunique(dropna=False))
            dup_rows = int(terms.duplicated(keep=False).sum())

            diagnostics.append((str(p), n_rows, n_unique, dup_rows))

            if n_rows == 50_000 and n_unique == 50_000 and dup_rows == 0:
                valid.append(p)

        except Exception as e:
            diagnostics.append((str(p), None, None, f"read error: {e}"))

    print("[TERM-STATS] candidates:")
    for d in diagnostics:
        print("  ", d)

    if valid:
        # Prefer q1 only when it is actually a clean unique-50k export.
        valid.sort(
            key=lambda p: (
                0 if p.name == "table_term_index_stats_q1.csv" else 1,
                str(p)
            )
        )
        chosen = valid[0]
        print("[TERM-STATS] selected:", chosen)
        return chosen

    raise RuntimeError(
        "No term-statistics table with exactly 50,000 UNIQUE terms was found. "
        "A candidate contains duplicate term labels. Do not bypass this with "
        "drop_duplicates(), because that changes the paper's keyword universe. "
        "Restore/upload the original COMPLETE table_term_index_stats.csv "
        "(or clean q1 variant) containing 50,000 unique terms."
    )

TERM_STATS_PATH = locate_term_stats()
if TERM_STATS_PATH is None:
    raise FileNotFoundError(
        "Previous COMPLETE term-statistics table was not found. "
        "The repository data directory must contain the archived vocabulary table."
    )

prior_term_stats = pd.read_csv(TERM_STATS_PATH, keep_default_na=False)
prior_term_stats["term"] = prior_term_stats["term"].astype(str)

_n_rows = len(prior_term_stats)
_n_unique = int(prior_term_stats["term"].nunique(dropna=False))
_dup_rows = int(prior_term_stats["term"].duplicated(keep=False).sum())

print(
    f"Recovered term table: rows={_n_rows:,}, "
    f"unique_terms={_n_unique:,}, duplicate_rows={_dup_rows:,}"
)

assert _n_rows == 50_000 and _n_unique == 50_000 and _dup_rows == 0, (
    "The selected term table is not the unique 50k vocabulary used by the paper."
)

selected_vocab = prior_term_stats["term"].tolist()
saved_df_map = (
    prior_term_stats.set_index("term", verify_integrity=True)["df"]
    .astype(int)
    .to_dict()
)
print("Recovered unique vocabulary:", len(selected_vocab))

def valid_archive(p):
    return p.exists() and p.stat().st_size > 100_000_000

if not (MAILDIR.exists() and any(MAILDIR.iterdir())):
    if not valid_archive(ARCHIVE):
        ok = False
        for url in ENRON_URLS:
            print("[DOWNLOAD]", url)
            try:
                subprocess.run(["wget","-c","-O",str(ARCHIVE),url], check=True)
                if valid_archive(ARCHIVE):
                    ok = True
                    break
            except Exception as e:
                print("[WARN]", e)
        if not ok and not valid_archive(ARCHIVE):
            raise RuntimeError("Cannot download Enron.")
    print("[EXTRACT]")
    try:
        with tarfile.open(ARCHIVE, "r:gz") as tf:
            tf.extractall(DATA_DIR, filter="data")
    except TypeError as exc:
        raise RuntimeError("Python 3.12 or newer is required for safe archive extraction.") from exc

if not MAILDIR.exists():
    found = [p for p in DATA_DIR.rglob("maildir") if p.is_dir()]
    if not found:
        raise RuntimeError("maildir not found.")
    MAILDIR = found[0]

def collect_email_paths(maildir):
    out = []
    for root, dirs, files in os.walk(maildir):
        dirs.sort(); files.sort()
        rp = Path(root)
        for fn in files:
            p = rp/fn
            if p.is_file():
                out.append(p)
    return out

email_paths = collect_email_paths(MAILDIR)
NUM_DOCS = len(email_paths)
print("Documents:", f"{NUM_DOCS:,}")

TOKEN_RE = re.compile(r"[a-z][a-z0-9_'-]{2,31}")
HTML_TAG_RE = re.compile(r"<[^>]+>")
SPACE_RE = re.compile(r"\s+")
STOPWORDS = {
    "the","and","for","that","you","with","this","from","are","was","were","have","has","had",
    "not","but","all","can","our","will","would","there","their","what","when","where","which",
    "your","about","they","them","his","her","she","him","who","why","how","its","into","than",
    "then","been","being","also","more","some","any","may","use","used","using","out","one",
    "two","new","now","get","got","let","see","per","via","com","www","http","https","enron",
    "subject","message","original","sent","cc","bcc","date","email","mail",
}
DOMAIN_SEEDS = [
    "fraud","wire","transfer","account","accounts","payment","payments","invoice","invoices",
    "contract","contracts","deal","deals","trading","trade","energy","gas","power","market",
    "price","prices","settlement","legal","audit","risk","credit","cash","bank","loan",
    "meeting","project","confidential","agreement","expense","bonus","stock","shares",
    "investigation","policy","report","reporting","pipeline","california","financial",
]

def decode_part(part):
    try:
        return part.get_content()
    except Exception:
        try:
            payload = part.get_payload(decode=True)
            if payload is None: return ""
            return payload.decode(part.get_content_charset() or "utf-8", errors="replace")
        except Exception:
            return ""

def extract_email_text(path):
    try:
        msg = BytesParser(policy=policy.default).parsebytes(path.read_bytes())
    except Exception:
        return ""
    chunks = []
    if msg.get("subject",""):
        chunks.append(str(msg.get("subject")))
    if msg.is_multipart():
        for part in msg.walk():
            if (part.get_content_disposition() or "").lower() == "attachment":
                continue
            ctype = part.get_content_type()
            if ctype not in ("text/plain","text/html"):
                continue
            text = decode_part(part)
            if not isinstance(text,str): text = str(text)
            if ctype == "text/html":
                text = HTML_TAG_RE.sub(" ", text)
            chunks.append(text)
    else:
        ctype = msg.get_content_type()
        if ctype in ("text/plain","text/html"):
            text = decode_part(msg)
            if not isinstance(text,str): text = str(text)
            if ctype == "text/html":
                text = HTML_TAG_RE.sub(" ", text)
            chunks.append(text)
    return SPACE_RE.sub(" ", "\n".join(chunks)).lower()

def tokenize_unique(text):
    return {t for t in TOKEN_RE.findall(text) if t not in STOPWORDS and not t.isdigit()}



# 2. BUILD / LOAD THE EXACT 50k POSTINGS


POSTINGS_CACHE = CACHE_DIR/"postings_50k_v2.pkl.gz"

_cache_ok = False
if POSTINGS_CACHE.exists():
    print("[CACHE] loading postings")
    with gzip.open(POSTINGS_CACHE, "rb") as f:
        obj = pickle.load(f)

    cached_vocab = [str(t) for t in obj.get("selected_vocab", [])]
    cached_postings = obj.get("postings", {})

    _cache_ok = (
        len(cached_vocab) == 50_000
        and len(set(cached_vocab)) == 50_000
        and cached_vocab == selected_vocab
        and len(cached_postings) == 50_000
        and set(cached_postings.keys()) == set(selected_vocab)
    )

    if _cache_ok:
        postings = cached_postings
        print("[CACHE] validated: exact unique 50k vocabulary")
    else:
        print(
            "[CACHE] stale/incompatible cache ignored:",
            f"cached_rows={len(cached_vocab):,},",
            f"cached_unique={len(set(cached_vocab)):,},",
            f"posting_keys={len(cached_postings):,}",
        )

if not _cache_ok:
    lookup = set(selected_vocab)
    postings = {t: array("I") for t in selected_vocab}
    t0 = time.time()
    for doc_id, p in enumerate(tqdm(email_paths, total=NUM_DOCS)):
        terms = tokenize_unique(extract_email_text(p))
        for t in terms.intersection(lookup):
            postings[t].append(doc_id)
    print("Posting rebuild minutes:", round((time.time()-t0)/60,2))
    with gzip.open(POSTINGS_CACHE, "wb", compresslevel=3) as f:
        pickle.dump({"postings":postings,"selected_vocab":selected_vocab}, f, protocol=pickle.HIGHEST_PROTOCOL)

df_map = {t:len(postings[t]) for t in selected_vocab}
nonempty_vocab = [t for t in selected_vocab if df_map[t] > 0]
term_to_idx = {t:i for i,t in enumerate(selected_vocab)}

df_mismatches = [
    (t, saved_df_map[t], df_map[t])
    for t in selected_vocab
    if t in saved_df_map and int(saved_df_map[t]) != int(df_map[t])
]
print("DF mismatches:", len(df_mismatches))
assert len(df_mismatches) == 0

def ceil_div(a,b): return (int(a)+int(b)-1)//int(b)
def next_class(x):
    x = max(1,int(x))
    for c in BLOCK_PAD_CLASSES:
        if x <= c: return c
    return 1 << int(math.ceil(math.log2(x)))

def varint_encode_int(x):
    x=int(x); out=bytearray()
    while True:
        b=x & 0x7f; x >>= 7
        if x: out.append(b|0x80)
        else: out.append(b); break
    return bytes(out)

def delta_varint_encode(arr):
    out=bytearray(); prev=-1
    for d in arr:
        d=int(d); out.extend(varint_encode_int(d-prev)); prev=d
    return bytes(out)

def delta_varint_bytes_len(arr):
    total=0; prev=-1
    for d in arr:
        x=int(d)-prev; prev=int(d); n=1
        while x>=128: x>>=7; n+=1
        total += n
    return total

rows=[]
for t in tqdm(selected_vocab, desc="Wire stats"):
    body = delta_varint_bytes_len(postings[t])
    payload = 24 + body
    b = max(1, ceil_div(payload, FRAME_PLAINTEXT_BYTES))
    B = next_class(b)
    rows.append((t,df_map[t],body,payload,b,B))
wire_stats = pd.DataFrame(rows, columns=[
    "term","df","body_bytes","payload_bytes","exact_blocks_b","padded_capacity_B"
])
wire_stats_idx = wire_stats.set_index("term")
wire_stats.to_csv(TABLE_DIR/"table_v2_wire_term_stats.csv", index=False)

# Hard uniqueness gates before any scalar term lookup.
old = prior_term_stats.set_index("term", verify_integrity=True)
wire_stats_idx = wire_stats.set_index("term", verify_integrity=True)

cost_mismatch = 0
if "compressed_blocks" in old.columns:
    common = old.index.intersection(wire_stats_idx.index)

    if len(common) != 50_000:
        raise RuntimeError(
            f"Expected 50,000 common unique terms, found {len(common):,}."
        )

    old_blocks = (
        old.loc[common, "compressed_blocks"]
        .astype(np.int64)
        .to_numpy()
    )
    new_blocks = (
        wire_stats_idx.loc[common, "exact_blocks_b"]
        .astype(np.int64)
        .to_numpy()
    )

    cost_mismatch = int(np.count_nonzero(old_blocks != new_blocks))

print("Block-count mismatches vs COMPLETE cost model:", cost_mismatch)
assert cost_mismatch == 0



# 3. PRIMARY WORKLOAD + SERVER-VISIBLE POSTING TOKENS


_postset = {}
def postset(t):
    if t not in _postset: _postset[t]=set(postings[t])
    return _postset[t]

def truth_and(ts):
    ts=sorted(ts,key=lambda t:df_map[t]); out=postset(ts[0]).copy()
    for t in ts[1:]: out.intersection_update(postset(t))
    return out

def truth_or(ts):
    out=set()
    for t in ts: out.update(postset(t))
    return out

def truth_diff(ts):
    out=postset(ts[0]).copy()
    for t in ts[1:]: out.difference_update(postset(t))
    return out

def eval_query(q):
    t=q["terms"]; op=q["op"]
    if op=="AND": return truth_and(t)
    if op=="OR": return truth_or(t)
    if op=="DIFF": return truth_diff(t)
    a,b,c,d=t
    return truth_and([a,b]) | truth_diff([c,d])

sorted_terms=sorted(nonempty_vocab,key=lambda t:df_map[t],reverse=True)
frequent=[t for t in sorted_terms if .01*NUM_DOCS <= df_map[t] <= .35*NUM_DOCS]
medium=[t for t in sorted_terms if .001*NUM_DOCS <= df_map[t] < .01*NUM_DOCS]
rare=[t for t in sorted_terms if MIN_DF <= df_map[t] < .001*NUM_DOCS]
domain=[t for t in DOMAIN_SEEDS if t in df_map and df_map[t]>0]
fallback=sorted_terms[:min(5000,len(sorted_terms))]
if len(frequent)<20: frequent=fallback[:500]
if len(medium)<20: medium=fallback[:1000]
if len(rare)<20: rare=fallback[-1000:]
if len(domain)<5: domain=medium[:50]

rng=random.Random(SEED)
pick=lambda pool:rng.choice(pool if pool else fallback)
queries=[]; truth_cache={}; attempts=0
while len(queries)<NUM_QUERIES and attempts<NUM_QUERIES*500:
    attempts+=1; op=rng.choice(["AND","OR","DIFF","NESTED"])
    if op=="AND": terms=[pick(domain+medium),pick(frequent+medium)]
    elif op=="OR": terms=[pick(domain+medium),pick(medium+rare)]
    elif op=="DIFF": terms=[pick(frequent+domain),pick(medium+rare)]
    else: terms=[pick(domain+medium),pick(frequent+medium),pick(domain+medium),pick(medium+rare)]
    if len(set(terms))!=len(terms): continue
    q={"qid":len(queries),"op":op,"terms":terms}
    truth=eval_query(q)
    if truth or len(queries)%5==0:
        queries.append(q); truth_cache[q["qid"]]=truth
assert len(queries)==NUM_QUERIES

def query_plan(q):
    t=q["terms"]; op=q["op"]
    if op=="AND":
        a=min(t,key=lambda x:df_map[x]); return {"posting_terms":[a],"anchor":a}
    if op in ("OR","DIFF"):
        return {"posting_terms":list(t),"anchor":None}
    a,b,c,d=t
    anchor=min([a,b],key=lambda x:df_map[x])
    return {"posting_terms":list(dict.fromkeys([anchor,c,d])),"anchor":anchor}

plan_cache={q["qid"]:query_plan(q) for q in queries}
visible_terms=sorted(set(t for q in queries for t in plan_cache[q["qid"]]["posting_terms"]))
visible_indices=np.array([term_to_idx[t] for t in visible_terms],dtype=np.int32)

workload_df=pd.DataFrame([{
    "qid":q["qid"],"op":q["op"],"terms":"|".join(q["terms"]),
    "truth_size":len(truth_cache[q["qid"]]),
    "posting_terms":"|".join(plan_cache[q["qid"]]["posting_terms"]),
    "anchor":plan_cache[q["qid"]]["anchor"] or ""
} for q in queries])
workload_df.to_csv(TABLE_DIR/"table_v2_primary_workload.csv",index=False)
display(workload_df.groupby("op").size().rename("queries").reset_index())
print("Visible observations:",sum(len(plan_cache[q["qid"]]["posting_terms"]) for q in queries))
print("Unique visible tokens:",len(visible_terms))


# 4. FIXED 4096-BYTE CRYPTO FRAMES + INTEGRITY TESTS


aes=AESGCM(AEAD_KEY[:32])
MODE={"current":1,"mme":2,"mmp":3}

def H(x): return hashlib.sha256(x).digest()
def token(t): return hmac.new(TOKEN_KEY,t.encode(),hashlib.sha256).digest()

def root(leaves):
    if not leaves:return H(b"EMPTY")
    level=list(leaves)
    while len(level)>1:
        nxt=[]
        for i in range(0,len(level),2):
            a=level[i]; b=level[i+1] if i+1<len(level) else a
            nxt.append(H(a+b))
        level=nxt
    return level[0]

def internal_payload(t):
    body=delta_varint_encode(postings[t])
    hdr=b"FSP2"+len(postings[t]).to_bytes(8,"big")+len(body).to_bytes(8,"big")+(0).to_bytes(4,"big")
    assert len(hdr)==24
    return hdr+body,body

def frame_header(tok,ver,j,q,mode_id):
    h=b"FSF2"+mode_id.to_bytes(4,"big")+tok+ver.to_bytes(8,"big")+j.to_bytes(4,"big")+q.to_bytes(4,"big")+(0).to_bytes(8,"big")
    assert len(h)==64
    return h

def nonce(tok,ver,j,mode_id):
    msg=tok+ver.to_bytes(8,"big")+j.to_bytes(4,"big")+mode_id.to_bytes(4,"big")
    return hmac.new(NONCE_KEY,msg,hashlib.sha256).digest()[:12]

def local_tag(t,mode_id,ver,q,b,df,body_len):
    msg=b"FSL2"+mode_id.to_bytes(4,"big")+token(t)+ver.to_bytes(8,"big")+q.to_bytes(4,"big")+b.to_bytes(4,"big")+df.to_bytes(8,"big")+body_len.to_bytes(8,"big")
    return hmac.new(LOCAL_KEY,msg,hashlib.sha256).digest()

def build_obj(t,mode,ver=2):
    mid=MODE[mode]; tok=token(t); payload,body=internal_payload(t); df=len(postings[t])
    chunks=[payload[i:i+4004] for i in range(0,len(payload),4004)] or [b""]
    b=len(chunks); B=next_class(b); q=b if mode!="mmp" else B
    frames=[]
    for j in range(q):
        chunk=chunks[j] if j<b else b""
        plain=chunk+b"\x00"*(4004-len(chunk))
        hdr=frame_header(tok,ver,j,q,mid); n=nonce(tok,ver,j,mid)
        ct=aes.encrypt(n,plain,hdr)
        frame=hdr+n+ct
        assert len(frame)==4096
        frames.append(frame)
    public={"token":tok,"root":root([H(x) for x in frames]),"version":ver,"q":q}
    if mode=="current": public["df"]=df
    local={"b":b,"df":df,"body_len":len(body)}
    if mode!="current": local["tag"]=local_tag(t,mid,ver,q,b,df,len(body))
    return {"term":t,"mode":mode,"mid":mid,"public":public,"local":local,"frames":frames}

def verify_local(o,override=None):
    if o["mode"]=="current": return True
    z=dict(o["local"])
    if override:z.update(override)
    exp=local_tag(o["term"],o["mid"],o["public"]["version"],o["public"]["q"],z["b"],z["df"],z["body_len"])
    return hmac.compare_digest(exp,o["local"]["tag"])

def verify_public(o,frames,version=None):
    p=o["public"]; ver=p["version"] if version is None else version
    if len(frames)!=p["q"]: return False
    for j,f in enumerate(frames):
        if len(f)!=4096:return False
        if f[:64]!=frame_header(p["token"],ver,j,p["q"],o["mid"]):return False
    return hmac.compare_digest(root([H(x) for x in frames]),p["root"])

def decrypt_body(o):
    assert verify_local(o)
    p=o["public"]; l=o["local"]; b=p["q"] if o["mode"]!="mmp" else l["b"]
    parts=[]
    for j in range(b):
        f=o["frames"][j]; hdr=f[:64]; n=f[64:76]; ct=f[76:]
        parts.append(aes.decrypt(n,ct,hdr))
    payload=b"".join(parts)[:24+l["body_len"]]
    assert payload[:4]==b"FSP2"
    assert int.from_bytes(payload[4:12],"big")==l["df"]
    assert int.from_bytes(payload[12:20],"big")==l["body_len"]
    return payload[24:24+l["body_len"]]

rngc=random.Random(20261015)
sample_terms=rngc.sample(nonempty_vocab,min(CRYPTO_SAMPLE_TERMS,len(nonempty_vocab)))
obj2={m:{t:build_obj(t,m,2) for t in tqdm(sample_terms,desc=f"{m} v2")} for m in MODE}
obj1={m:{t:build_obj(t,m,1) for t in tqdm(sample_terms,desc=f"{m} v1")} for m in MODE}

cons=[]
for m in MODE:
    bad_b=bad_B=bad_len=bad_rec=0
    for t in sample_terms:
        o=obj2[m][t]
        bad_b += int(o["local"]["b"]!=int(wire_stats_idx.loc[t,"exact_blocks_b"]))
        if m=="mmp": bad_B += int(o["public"]["q"]!=int(wire_stats_idx.loc[t,"padded_capacity_B"]))
        bad_len += int(any(len(x)!=4096 for x in o["frames"]))
        bad_rec += int(decrypt_body(o)!=delta_varint_encode(postings[t]))
    cons.append({"mode":m,"b_mismatch":bad_b,"B_mismatch":bad_B,"frame_length_fail":bad_len,"reconstruction_fail":bad_rec})
consistency_df=pd.DataFrame(cons); display(consistency_df)
assert consistency_df[["b_mismatch","B_mismatch","frame_length_fail","reconstruction_fail"]].to_numpy().sum()==0

rows=[]
for m in MODE:
    rng=random.Random(7100+MODE[m]); cnt={k:0 for k in ["clean","tamper","replay","substitution","omission"]}
    for _ in tqdm(range(CRYPTO_TRIALS),desc=f"integrity {m}"):
        t=rng.choice(sample_terms); cur=obj2[m][t]
        cnt["clean"]+=int(verify_public(cur,list(cur["frames"])) and verify_local(cur) and decrypt_body(cur)==delta_varint_encode(postings[t]))
        bad=list(cur["frames"]); j=rng.randrange(len(bad)); z=bytearray(bad[j]); z[rng.randrange(len(z))]^=1; bad[j]=bytes(z)
        cnt["tamper"]+=int(not verify_public(cur,bad))
        cnt["replay"]+=int(not verify_public(cur,list(obj1[m][t]["frames"])))
        other=rng.choice(sample_terms)
        if other==t:other=sample_terms[(sample_terms.index(t)+1)%len(sample_terms)]
        sub=list(cur["frames"]); sub[rng.randrange(len(sub))]=obj2[m][other]["frames"][0]
        cnt["substitution"]+=int(not verify_public(cur,sub))
        omit=list(cur["frames"]); del omit[rng.randrange(len(omit))]
        cnt["omission"]+=int(not verify_public(cur,omit))
    for k,v in cnt.items():rows.append({"mode":m,"scenario":k,"trials":CRYPTO_TRIALS,"success_rate":v/CRYPTO_TRIALS})
integrity_df=pd.DataFrame(rows); display(integrity_df)
assert np.allclose(integrity_df.success_rate,1)

local_rows=[]
for m in ["mme","mmp"]:
    rng=random.Random(8200+MODE[m]); cnt={"b":0,"df":0,"body_len":0}
    for _ in tqdm(range(LOCAL_META_TRIALS),desc=f"local {m}"):
        t=rng.choice(sample_terms); o=obj2[m][t]
        cnt["b"]+=int(not verify_local(o,{"b":o["local"]["b"]+1}))
        cnt["df"]+=int(not verify_local(o,{"df":o["local"]["df"]+1}))
        cnt["body_len"]+=int(not verify_local(o,{"body_len":o["local"]["body_len"]+1}))
    for k,v in cnt.items():local_rows.append({"mode":m,"field":k,"trials":LOCAL_META_TRIALS,"detection_rate":v/LOCAL_META_TRIALS})
local_df=pd.DataFrame(local_rows); display(local_df)
assert np.allclose(local_df.detection_rate,1)

consistency_df.to_csv(TABLE_DIR/"table_v2_crypto_cost_consistency.csv",index=False)
integrity_df.to_csv(TABLE_DIR/"table_v2_integrity.csv",index=False)
local_df.to_csv(TABLE_DIR/"table_v2_local_metadata_auth.csv",index=False)


# 5. FIXED-WIRE COMMUNICATION + EXACT PROFILE ANONYMITY


def posting_cost(t,mode):
    b=int(wire_stats_idx.loc[t,"exact_blocks_b"]); B=int(wire_stats_idx.loc[t,"padded_capacity_B"])
    if mode=="current": return b*4096+CURRENT_MANIFEST_BYTES
    if mode=="mme": return b*4096+MM_MANIFEST_BYTES
    if mode=="mmp": return B*4096+MM_MANIFEST_BYTES

comm=[]
for q in queries:
    req=QUERY_HEADER_BYTES+TOKEN_BYTES*len(q["terms"]); obs=plan_cache[q["qid"]]["posting_terms"]
    vals={
        "Dense Compressed SSE":req+sum(posting_cost(t,"current") for t in q["terms"]),
        "Current AVH":req+sum(posting_cost(t,"current") for t in obs),
        "MM-AVH-E":req+sum(posting_cost(t,"mme") for t in obs),
        "MM-AVH-P":req+sum(posting_cost(t,"mmp") for t in obs),
    }
    for s,b in vals.items():comm.append({"qid":q["qid"],"op":q["op"],"scheme":s,"bytes":b})
comm_df=pd.DataFrame(comm); comm_df["mb"]=comm_df.bytes/(1024**2)
summary=comm_df.groupby("scheme").agg(avg_mb=("mb","mean"),p95_mb=("mb",lambda x:x.quantile(.95))).reset_index()
base=float(summary.loc[summary.scheme=="Dense Compressed SSE","avg_mb"].iloc[0])
summary["reduction_vs_dense_pct"]=(1-summary.avg_mb/base)*100
display(summary)
summary.to_csv(TABLE_DIR/"table_v2_fixed_wire_communication.csv",index=False)

profiles={
    "Current exact df":wire_stats.df.to_numpy(np.int64),
    "MM-AVH-E exact b":wire_stats.exact_blocks_b.to_numpy(np.int64),
    "MM-AVH-P padded B":wire_stats.padded_capacity_B.to_numpy(np.int64),
}
pr=[]
for name,vals in profiles.items():
    u,c=np.unique(vals,return_counts=True); g=dict(zip(u.tolist(),c.tolist()))
    sizes=np.array([g[int(vals[term_to_idx[t]])] for t in visible_terms],dtype=float)
    pr.append({
        "profile":name,"visible_tokens":len(visible_terms),
        "median_anonymity":float(np.median(sizes)),
        "mean_anonymity":float(np.mean(sizes)),
        "min_anonymity":float(np.min(sizes)),
        "expected_top1":float(np.mean(1/sizes)),
        "expected_top5":float(np.mean(np.minimum(1,5/sizes))),
        "expected_top10":float(np.mean(np.minimum(1,10/sizes))),
    })
profile_df=pd.DataFrame(pr); display(profile_df)
profile_df.to_csv(TABLE_DIR/"table_v2_public_profile_anonymity.csv",index=False)


# 6. REALISTIC KNOWN-CORPUS ATTACK: ACTUAL DOCUMENT SUBSETS


fractions=np.array(AUX_FRACTIONS,float); M=len(selected_vocab)

def aux_counts_seed(seed):
    rng=np.random.default_rng(seed)
    priority=rng.random(NUM_DOCS)
    counts=np.zeros((len(fractions),M),dtype=np.int32)
    for i,t in enumerate(tqdm(selected_vocab,desc=f"aux seed {seed}",leave=False)):
        arr=np.frombuffer(postings[t],dtype=np.uint32)
        if len(arr):
            u=priority[arr]
            counts[:,i]=(u[:,None]<=fractions[None,:]).sum(axis=0)
    return counts

def tie_metrics(better,tied):
    tied=max(1,int(tied)); better=int(better)
    def p(k):
        if better>=k:return 0.
        if better+tied<=k:return 1.
        return max(0.,min(1.,(k-better)/tied))
    return p(1),p(5),p(10),float((digamma(better+tied+1)-digamma(better+1))/tied),better+(tied+1)/2

def attack_current(aux_counts,f):
    m=int(round(f*NUM_DOCS)); ux,cx=np.unique(aux_counts,return_counts=True); cache={}; rows=[]
    for t in visible_terms:
        y=int(df_map[t]); xt=int(aux_counts[term_to_idx[t]])
        if y not in cache:cache[y]=hypergeom.logpmf(ux,NUM_DOCS,y,m)
        scores=cache[y]; st=float(hypergeom.logpmf(xt,NUM_DOCS,y,m))
        if np.isfinite(st):
            better=int(cx[scores>st+1e-12].sum()); tied=int(cx[np.isclose(scores,st,rtol=0,atol=1e-12)].sum())
        else:
            better=int(cx[np.isfinite(scores)].sum()); tied=int(cx[~np.isfinite(scores)].sum())
        rows.append(tie_metrics(better,tied))
    z=np.array(rows,float)
    return {"top1":z[:,0].mean(),"top5":z[:,1].mean(),"top10":z[:,2].mean(),"mrr":z[:,3].mean(),"median_rank":float(np.median(z[:,4]))}

attack_rows=[]
for seed in AUX_SEEDS:
    mat=aux_counts_seed(seed)
    for i,f in enumerate(AUX_FRACTIONS):
        attack_rows.append({"seed":seed,"aux_fraction":f,**attack_current(mat[i],f)})
    del mat

kcvm_detail=pd.DataFrame(attack_rows)
kcvm_summary=kcvm_detail.groupby("aux_fraction").agg(
    top1_mean=("top1","mean"),top1_std=("top1","std"),
    top5_mean=("top5","mean"),top10_mean=("top10","mean"),
    mrr_mean=("mrr","mean"),median_expected_rank=("median_rank","median")
).reset_index()
display(kcvm_summary)
kcvm_detail.to_csv(TABLE_DIR/"table_v2_kcvm_actual_subsets_detail.csv",index=False)
kcvm_summary.to_csv(TABLE_DIR/"table_v2_kcvm_actual_subsets_summary.csv",index=False)


# 7. REPEATED-QUERY / SEARCH-PATTERN STRESS TEST


def zipf_weights(n,s,seed):
    rng=np.random.default_rng(seed); perm=rng.permutation(n)
    rank=np.empty(n,dtype=np.int64); rank[perm]=np.arange(1,n+1)
    w=1/(rank.astype(float)**s); return w/w.sum()

weights=zipf_weights(len(queries),REPEAT_ZIPF_S,20261015)

def sample_qids(n,seed):
    return np.random.default_rng(seed).choice(len(queries),size=n,replace=True,p=weights)

def trace_features(qids):
    M=len(selected_vocab); total=np.zeros(M); anchor=np.zeros(M); arity=np.zeros(M)
    opc={op:np.zeros(M) for op in ["AND","OR","DIFF","NESTED"]}; companions=defaultdict(set)
    for qid in qids:
        q=queries[int(qid)]; p=plan_cache[int(qid)]; obs=p["posting_terms"]; ids=[term_to_idx[t] for t in obs]
        for i in ids:
            total[i]+=1; opc[q["op"]][i]+=1; arity[i]+=len(ids)
        if p["anchor"] is not None:anchor[term_to_idx[p["anchor"]]]+=1
        for i in ids:
            companions[i].update(j for j in ids if j!=i)
    n=float(len(qids)); mean_arity=np.divide(arity,total,out=np.zeros_like(arity),where=total>0)
    degree=np.zeros(M)
    for i,s in companions.items():degree[i]=len(s)
    if degree.max()>0:degree/=degree.max()
    X=np.column_stack([total/n,opc["AND"]/n,opc["OR"]/n,opc["DIFF"]/n,opc["NESTED"]/n,anchor/n,mean_arity,degree])
    return X,total

Xaux,aux_total=trace_features(sample_qids(REPEAT_AUX_QUERIES,REPEAT_AUX_SEED))

def knn_attack(Xt,tt,cols,k=10):
    sc=StandardScaler(); A=sc.fit_transform(Xaux[:,cols]); T=sc.transform(Xt[:,cols]); vis=np.flatnonzero(tt>0)
    nn=NearestNeighbors(n_neighbors=k,metric="euclidean",algorithm="brute",n_jobs=-1).fit(A)
    _,idx=nn.kneighbors(T[vis])
    top1=top5=top10=0; rr=[]
    for r,true in enumerate(vis):
        pos=np.where(idx[r]==true)[0]
        if len(pos):
            rank=int(pos[0])+1; top1+=rank<=1; top5+=rank<=5; top10+=rank<=10; rr.append(1/rank)
        else: rr.append(0.)
    n=len(vis)
    return {"visible_tokens":n,"top1":top1/n,"top5":top5/n,"top10":top10/n,"mrr_at_10":float(np.mean(rr))}

rr=[]
for seed in REPEAT_TARGET_SEEDS:
    Xt,tt=trace_features(sample_qids(REPEAT_TARGET_QUERIES,seed))
    rr.append({"seed":seed,"attack":"frequency_only",**knn_attack(Xt,tt,[0])})
    rr.append({"seed":seed,"attack":"frequency_plus_relational",**knn_attack(Xt,tt,list(range(8)))})
repeat_detail=pd.DataFrame(rr)
repeat_summary=repeat_detail.groupby("attack").agg(
    visible_tokens=("visible_tokens","mean"),top1_mean=("top1","mean"),top1_std=("top1","std"),
    top5_mean=("top5","mean"),top10_mean=("top10","mean"),mrr10_mean=("mrr_at_10","mean")
).reset_index()
display(repeat_summary)
repeat_detail.to_csv(TABLE_DIR/"table_v2_repeated_trace_attack_detail.csv",index=False)
repeat_summary.to_csv(TABLE_DIR/"table_v2_repeated_trace_attack_summary.csv",index=False)




scope_df=pd.DataFrame([
    {
        "layer":"encrypted_index_search",
        "covered_by_index_privacy_claim":True,
        "server_view":"token equality; operator/access shape; Current df+b, MM-E b, or MM-P padded B; fixed 4096-byte frames",
    },
    {
        "layer":"same_CSP_evidence_retrieval_by_docID",
        "covered_by_index_privacy_claim":False,
        "server_view":"requested document identifiers/access pattern and evidence volume; use ORAM/PIR if this must be hidden",
    },
])
scope_df.to_csv(TABLE_DIR/"table_v2_security_scope.csv",index=False)
display(scope_df)

import matplotlib.pyplot as plt

fig,ax=plt.subplots(figsize=(7,4.5))
ax.bar(profile_df["profile"],profile_df["expected_top1"])
ax.set_ylabel("Expected Top-1 recovery"); ax.set_title("Recovery from exact public metadata profile")
ax.tick_params(axis="x",rotation=15); fig.tight_layout()
fig.savefig(FIG_DIR/"fig_v2_profile_recovery.png",dpi=220,bbox_inches="tight"); plt.close(fig)

fig,ax=plt.subplots(figsize=(7,4.5))
ax.plot(kcvm_summary["aux_fraction"]*100,kcvm_summary["top1_mean"],marker="o")
ax.set_xlabel("Auxiliary corpus (%)"); ax.set_ylabel("Expected Top-1 recovery")
ax.set_title("Actual-subset known-corpus likelihood attack"); ax.grid(True,alpha=.25); fig.tight_layout()
fig.savefig(FIG_DIR/"fig_v2_kcvm_actual_subsets.png",dpi=220,bbox_inches="tight"); plt.close(fig)

gate={
    "G0_df_rebuild_matches_COMPLETE":len(df_mismatches)==0,
    "G1_canonical_24byte_header_matches_cost_model":cost_mismatch==0,
    "G2_all_physical_frames_are_4096_bytes":bool((consistency_df.frame_length_fail==0).all()),
    "G3_crypto_reconstruction_exact":bool((consistency_df.reconstruction_fail==0).all()),
    "G4_integrity_all_pass":bool(np.allclose(integrity_df.success_rate,1)),
    "G5_local_metadata_tamper_all_detected":bool(np.allclose(local_df.detection_rate,1)),
    "G6_actual_subset_kcvm_completed":len(kcvm_summary)==len(AUX_FRACTIONS),
    "G7_repeated_query_attack_completed":len(repeat_summary)==2,
    "G8_evidence_layer_explicitly_outside_index_privacy":True,
}
gate["all_implemented_gates_pass"]=all(gate.values())

method={
    "system_model":"trusted acquisition/indexing authority -> outsourced encrypted forensic repository -> authorized investigators",
    "privacy_scope":"encrypted-index search only",
    "wire_frame_bytes":4096,
    "frame_header_bytes":64,
    "aead_nonce_bytes":12,
    "aead_tag_bytes":16,
    "frame_plaintext_bytes":4004,
    "encrypted_posting_header_bytes":24,
    "Current_public":["token","root","version","exact_b","exact_df"],
    "MM_E_public":["token","root","version","exact_b"],
    "MM_P_public":["token","root","version","padded_B"],
    "PadClass":"next power of two",
    "known_corpus_attack":"actual shared document subsets + hypergeometric likelihood",
    "repeated_query_attack":"Zipf-resampled Boolean templates; stress test, not a reproduction of a named published attack",
}
(RESULTS_DIR/"security_gate_v2.json").write_text(json.dumps(gate,indent=2))
(RESULTS_DIR/"methodology_v2.json").write_text(json.dumps(method,indent=2))

ZIP=SAVE_DIR/"forense_cloud_tdsc_v2_results.zip"
if ZIP.exists():ZIP.unlink()
shutil.make_archive(str(ZIP.with_suffix("")),"zip",RESULTS_DIR)

print(json.dumps(gate,indent=2))
print("RESULTS:",RESULTS_DIR)
print("ZIP:",ZIP)
assert gate["all_implemented_gates_pass"]


#    JOINT METADATA + RELATIONAL ATTACK + ZIPF SENSITIVITY

# Run this cell AFTER the previous repeated-query cell.
# It does NOT rebuild Enron postings or rerun cryptographic trials.
#
# Joint attacker:
#   1) uses the server-visible public metadata profile as a HARD filter;
#   2) ranks only profile-consistent keyword candidates using the
#      8-dimensional repeated-query / relational feature vector.
#
# This is deliberately stronger than the metadata-only and relational-only
# stress tests, but is still NOT claimed to reproduce QCCK/S-Leak/Whisper.

ZIPF_S_GRID = [0.80, 1.00, 1.10, 1.30, 1.50]
JOINT_K = 10

# Static public metadata visible under the three designs.
JOINT_PROFILES = {
    "Current(df)+relational": wire_stats["df"].to_numpy(dtype=np.int64),
    "MM-AVH-E(b)+relational": wire_stats["exact_blocks_b"].to_numpy(dtype=np.int64),
    "MM-AVH-P(B)+relational": wire_stats["padded_capacity_B"].to_numpy(dtype=np.int64),
}


def fixed_zipf_weights(n, s, seed=20261015):
    """Same hidden template-rank assignment for every Zipf exponent."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    rank = np.empty(n, dtype=np.int64)
    rank[perm] = np.arange(1, n + 1)
    w = 1.0 / (rank.astype(np.float64) ** float(s))
    return w / w.sum()


def sample_qids_with_weights(n, seed, w):
    return np.random.default_rng(seed).choice(
        len(queries), size=int(n), replace=True, p=w
    )


def _metric_from_neighbor_rows(neighbor_rows, visible_idx):
    """Evaluate Top-1/5/10 and MRR@10 from candidate-index rows."""
    top1 = top5 = top10 = 0
    rr = []
    for row, true_idx in zip(neighbor_rows, visible_idx):
        row = np.asarray(row, dtype=np.int64)
        pos = np.flatnonzero(row == int(true_idx))
        if len(pos):
            rank = int(pos[0]) + 1
            top1 += int(rank <= 1)
            top5 += int(rank <= 5)
            top10 += int(rank <= 10)
            rr.append(1.0 / rank)
        else:
            rr.append(0.0)
    n = max(1, len(visible_idx))
    return {
        "visible_tokens": int(len(visible_idx)),
        "top1": top1 / n,
        "top5": top5 / n,
        "top10": top10 / n,
        "mrr_at_10": float(np.mean(rr)),
    }


def build_attack_context(X_aux_local, target_traces, profile_arrays, k=10):
    """
    Fit one common StandardScaler, one relational-only NN, and only the
    profile-specific NNs needed by the visible target tokens.
    """
    scaler = StandardScaler()
    A = scaler.fit_transform(X_aux_local)

    global_nn = NearestNeighbors(
        n_neighbors=min(k, len(A)),
        metric="euclidean",
        algorithm="brute",
        n_jobs=-1,
    ).fit(A)

    profile_rankers = {}
    for scheme, profile in profile_arrays.items():
        needed = set()
        for _, _, target_total in target_traces:
            vis = np.flatnonzero(target_total > 0)
            needed.update(np.unique(profile[vis]).tolist())

        groups = {}
        for val in sorted(needed):
            cand = np.flatnonzero(profile == val)
            if len(cand) == 0:
                continue
            nn = NearestNeighbors(
                n_neighbors=min(k, len(cand)),
                metric="euclidean",
                algorithm="brute",
                n_jobs=-1,
            ).fit(A[cand])
            groups[int(val)] = (cand, nn)
        profile_rankers[scheme] = groups

    return scaler, global_nn, profile_rankers


def relational_only_attack(scaler, global_nn, X_target, target_total):
    T = scaler.transform(X_target)
    vis = np.flatnonzero(target_total > 0)
    _, nbrs = global_nn.kneighbors(T[vis], return_distance=True)
    return _metric_from_neighbor_rows(nbrs, vis)


def joint_profile_relational_attack(
    scaler, profile_rankers, scheme, profile, X_target, target_total
):
    T = scaler.transform(X_target)
    vis = np.flatnonzero(target_total > 0)
    groups = profile_rankers[scheme]

    # Fill a Top-k candidate row for each visible token.
    # Query profile groups in batches rather than token-by-token.
    row_map = {}
    for val in np.unique(profile[vis]):
        target_idx = vis[profile[vis] == val]
        cand, nn = groups[int(val)]
        _, local_nbrs = nn.kneighbors(T[target_idx], return_distance=True)
        global_nbrs = cand[local_nbrs]
        for ti, row in zip(target_idx, global_nbrs):
            row_map[int(ti)] = row

    neighbor_rows = [row_map[int(i)] for i in vis]
    return _metric_from_neighbor_rows(neighbor_rows, vis)

# A. Main joint attack at the paper's default repeated-trace setting
#    s = 1.10, 10k target queries, 50k independent auxiliary queries.

print("=" * 100)
print("A. JOINT PUBLIC-METADATA + RELATIONAL ATTACK (Zipf s=1.10)")
print("=" * 100)

w_default = fixed_zipf_weights(len(queries), REPEAT_ZIPF_S)
aux_default_qids = sample_qids_with_weights(
    REPEAT_AUX_QUERIES, REPEAT_AUX_SEED, w_default
)
X_aux_default, _ = trace_features(aux_default_qids)

default_targets = []
for seed in REPEAT_TARGET_SEEDS:
    tq = sample_qids_with_weights(REPEAT_TARGET_QUERIES, seed, w_default)
    Xt, tt = trace_features(tq)
    default_targets.append((seed, Xt, tt))

scaler, global_nn, profile_rankers = build_attack_context(
    X_aux_default,
    default_targets,
    JOINT_PROFILES,
    k=JOINT_K,
)

joint_rows = []
for seed, Xt, tt in default_targets:
    rel = relational_only_attack(scaler, global_nn, Xt, tt)
    joint_rows.append({
        "seed": seed,
        "zipf_s": REPEAT_ZIPF_S,
        "attack": "Relational only",
        **rel,
    })

    for scheme, profile in JOINT_PROFILES.items():
        m = joint_profile_relational_attack(
            scaler, profile_rankers, scheme, profile, Xt, tt
        )
        joint_rows.append({
            "seed": seed,
            "zipf_s": REPEAT_ZIPF_S,
            "attack": scheme,
            **m,
        })

joint_detail = pd.DataFrame(joint_rows)
joint_summary = (
    joint_detail.groupby("attack")
    .agg(
        visible_tokens=("visible_tokens", "mean"),
        top1_mean=("top1", "mean"),
        top1_std=("top1", "std"),
        top5_mean=("top5", "mean"),
        top10_mean=("top10", "mean"),
        mrr10_mean=("mrr_at_10", "mean"),
    )
    .reset_index()
)

display(joint_summary)
joint_detail.to_csv(
    TABLE_DIR / "table_v2_joint_metadata_relational_detail.csv", index=False
)
joint_summary.to_csv(
    TABLE_DIR / "table_v2_joint_metadata_relational_summary.csv", index=False
)

# Comparison against metadata-only recovery already computed in Cell 5.
metadata_top1 = {
    "Current(df)+relational": float(
        profile_df.loc[profile_df["profile"] == "Current exact df", "expected_top1"].iloc[0]
    ),
    "MM-AVH-E(b)+relational": float(
        profile_df.loc[profile_df["profile"] == "MM-AVH-E exact b", "expected_top1"].iloc[0]
    ),
    "MM-AVH-P(B)+relational": float(
        profile_df.loc[profile_df["profile"] == "MM-AVH-P padded B", "expected_top1"].iloc[0]
    ),
}
rel_top1 = float(
    joint_summary.loc[joint_summary["attack"] == "Relational only", "top1_mean"].iloc[0]
)
comparison_rows = []
for scheme in JOINT_PROFILES:
    jrow = joint_summary[joint_summary["attack"] == scheme].iloc[0]
    comparison_rows.append({
        "scheme": scheme,
        "metadata_only_top1": metadata_top1[scheme],
        "relational_only_top1": rel_top1,
        "joint_top1": float(jrow["top1_mean"]),
        "joint_top5": float(jrow["top5_mean"]),
        "joint_top10": float(jrow["top10_mean"]),
    })
joint_comparison = pd.DataFrame(comparison_rows)
display(joint_comparison)
joint_comparison.to_csv(
    TABLE_DIR / "table_v2_joint_attack_comparison.csv", index=False
)

# B. Zipf-exponent sensitivity.
#    Same hidden template popularity ranking; only concentration s changes.

print("\n" + "=" * 100)
print("B. ZIPF-SENSITIVITY ABLATION")
print("=" * 100)

zipf_rows = []

for s in ZIPF_S_GRID:
    print(f"\n[Zipf s={s:.2f}]")
    w = fixed_zipf_weights(len(queries), s)

    aux_qids = sample_qids_with_weights(
        REPEAT_AUX_QUERIES,
        REPEAT_AUX_SEED,
        w,
    )
    X_aux_s, _ = trace_features(aux_qids)

    targets_s = []
    for seed in REPEAT_TARGET_SEEDS:
        target_qids = sample_qids_with_weights(
            REPEAT_TARGET_QUERIES,
            seed,
            w,
        )
        Xt, tt = trace_features(target_qids)
        targets_s.append((seed, Xt, tt))

    sc_s, global_s, profile_rankers_s = build_attack_context(
        X_aux_s,
        targets_s,
        JOINT_PROFILES,
        k=JOINT_K,
    )

    for seed, Xt, tt in targets_s:
        rel = relational_only_attack(sc_s, global_s, Xt, tt)
        zipf_rows.append({
            "zipf_s": s,
            "seed": seed,
            "attack": "Relational only",
            **rel,
        })

        for scheme, profile in JOINT_PROFILES.items():
            m = joint_profile_relational_attack(
                sc_s,
                profile_rankers_s,
                scheme,
                profile,
                Xt,
                tt,
            )
            zipf_rows.append({
                "zipf_s": s,
                "seed": seed,
                "attack": scheme,
                **m,
            })

    # Explicit cleanup between s settings.
    del X_aux_s, targets_s, sc_s, global_s, profile_rankers_s

zipf_detail = pd.DataFrame(zipf_rows)
zipf_summary = (
    zipf_detail.groupby(["zipf_s", "attack"])
    .agg(
        visible_tokens=("visible_tokens", "mean"),
        top1_mean=("top1", "mean"),
        top1_std=("top1", "std"),
        top5_mean=("top5", "mean"),
        top10_mean=("top10", "mean"),
        mrr10_mean=("mrr_at_10", "mean"),
    )
    .reset_index()
)

display(zipf_summary)
zipf_detail.to_csv(
    TABLE_DIR / "table_v2_zipf_sensitivity_detail.csv", index=False
)
zipf_summary.to_csv(
    TABLE_DIR / "table_v2_zipf_sensitivity_summary.csv", index=False
)

# C. Figures

import matplotlib.pyplot as plt

# Joint attack at s=1.10.
fig, ax = plt.subplots(figsize=(8.0, 4.8))
plot_order = [
    "Relational only",
    "Current(df)+relational",
    "MM-AVH-E(b)+relational",
    "MM-AVH-P(B)+relational",
]
pj = joint_summary.set_index("attack").loc[plot_order]
ax.bar(plot_order, pj["top1_mean"])
ax.set_ylabel("Top-1 recovery")
ax.set_title("Joint metadata and relational leakage stress test")
ax.tick_params(axis="x", rotation=18)
fig.tight_layout()
fig.savefig(
    FIG_DIR / "fig_v2_joint_metadata_relational_top1.png",
    dpi=220,
    bbox_inches="tight",
)
plt.close(fig)

# Zipf sensitivity of Top-1 recovery.
fig, ax = plt.subplots(figsize=(8.0, 4.8))
for attack in plot_order:
    z = zipf_summary[zipf_summary["attack"] == attack].sort_values("zipf_s")
    ax.plot(z["zipf_s"], z["top1_mean"], marker="o", label=attack)
ax.set_xlabel("Zipf exponent s")
ax.set_ylabel("Top-1 recovery")
ax.set_title("Sensitivity to repeated-query concentration")
ax.grid(True, alpha=0.25)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(
    FIG_DIR / "fig_v2_zipf_sensitivity_top1.png",
    dpi=220,
    bbox_inches="tight",
)
plt.close(fig)


try:
    gate
except NameError:
    gate = {}

expected_joint_attacks = 1 + len(JOINT_PROFILES)
expected_zipf_rows = len(ZIPF_S_GRID) * expected_joint_attacks

gate["G9_joint_metadata_relational_attack_completed"] = (
    len(joint_summary) == expected_joint_attacks
    and joint_detail["seed"].nunique() == len(REPEAT_TARGET_SEEDS)
)
gate["G10_zipf_sensitivity_completed"] = (
    len(zipf_summary) == expected_zipf_rows
    and zipf_detail["zipf_s"].nunique() == len(ZIPF_S_GRID)
    and zipf_detail["seed"].nunique() == len(REPEAT_TARGET_SEEDS)
)

# Recompute the overall gate after adding G9/G10.
gate["all_implemented_gates_pass"] = bool(
    all(v for k, v in gate.items() if k != "all_implemented_gates_pass")
)

try:
    method
except NameError:
    method = {}

method.update({
    "joint_attack": (
        "hard-filter candidates by the exact server-visible public metadata "
        "profile, then rank profile-consistent candidates using eight "
        "frequency/relational trace features"
    ),
    "joint_attack_scope": (
        "stress test with a full public-corpus metadata profile and an "
        "independent auxiliary query trace; not a reproduction of a named attack"
    ),
    "zipf_sensitivity_grid": ZIPF_S_GRID,
    "zipf_rank_assignment": (
        "fixed hidden template-rank permutation across all s values"
    ),
})

(RESULTS_DIR / "security_gate_v2.json").write_text(
    json.dumps(gate, indent=2), encoding="utf-8"
)
(RESULTS_DIR / "methodology_v2.json").write_text(
    json.dumps(method, indent=2), encoding="utf-8"
)

ZIP = SAVE_DIR / "forense_cloud_tdsc_v2_results.zip"
if ZIP.exists():
    ZIP.unlink()
shutil.make_archive(str(ZIP.with_suffix("")), "zip", RESULTS_DIR)

print("\n" + "=" * 100)
print("FINAL TDSC-V2 PRIVACY GATE")
print("=" * 100)
print(json.dumps(gate, indent=2))
print("\nJoint summary:")
display(joint_summary)
print("\nZipf sensitivity summary:")
display(zipf_summary)
print("\nUPDATED ZIP:", ZIP)

assert gate["G9_joint_metadata_relational_attack_completed"]
assert gate["G10_zipf_sensitivity_completed"]
assert gate["all_implemented_gates_pass"]




# Run AFTER the repeated-query / joint-attack cells in
# ForenSE_Cloud_TDSC_V2_FINAL.ipynb (or the TIFS-renamed version).
#
# Reuses the exact existing pipeline:
#   queries, wire_stats, trace_features,
#   fixed_zipf_weights, sample_qids_with_weights,
#   build_attack_context, relational_only_attack,
#   joint_profile_relational_attack,
#   REPEAT_* constants, TABLE_DIR / FIG_DIR / SAVE_DIR.
#
# Goal:
#   Keep the TARGET trace distribution fixed at Zipf s=1.10.
#   Perturb ONLY the hidden popularity ranking used to generate
#   the AUXILIARY trace, with target Spearman correlations:
#       1.0, 0.8, 0.6, 0.4, 0.2, 0.0
#   Then rerun the four attacker views:
#       Full Metadata + relational
#       MM-E + relational
#       MM-P + relational
#       Relational only
#
# rho=1.0 is an exact sanity-check reproduction of the paper's
# aligned auxiliary-trace setting, because it uses the same hidden
# rank seed and the same REPEAT_AUX_SEED.


import gc
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm, spearmanr
from IPython.display import display


_required = [
    "queries", "wire_stats", "trace_features",
    "fixed_zipf_weights", "sample_qids_with_weights",
    "build_attack_context", "relational_only_attack",
    "joint_profile_relational_attack",
    "REPEAT_ZIPF_S", "REPEAT_TARGET_QUERIES",
    "REPEAT_AUX_QUERIES", "REPEAT_TARGET_SEEDS",
    "REPEAT_AUX_SEED",
]
_missing = [x for x in _required if x not in globals()]
if _missing:
    raise RuntimeError(
        "Run the previous repeated-query + FINAL joint-attack cells first.\n"
        f"Missing objects: {_missing}"
    )

# TIFS names; underlying metadata are identical to the final V2 experiment.
TIFS_PROFILES = {
    "Full Metadata + relational":
        wire_stats["df"].to_numpy(dtype=np.int64),
    "MM-E + relational":
        wire_stats["exact_blocks_b"].to_numpy(dtype=np.int64),
    "MM-P + relational":
        wire_stats["padded_capacity_B"].to_numpy(dtype=np.int64),
}
ATTACK_ORDER = [
    "Relational only",
    "Full Metadata + relational",
    "MM-E + relational",
    "MM-P + relational",
]

MISMATCH_RHO_GRID = [1.00, 0.80, 0.60, 0.40, 0.20, 0.00]

# Three independent rank-perturbation realizations are a good default.
# Set to five seeds for the final paper run if runtime permits.
MISMATCH_SEEDS = [7101, 7202, 7303]
# MISMATCH_SEEDS = [7101, 7202, 7303, 7404, 7505]  # stronger final run

JOINT_K_MISMATCH = 10
TARGET_RANK_SEED = 20261015  # EXACTLY the seed used by fixed_zipf_weights

# 1. Output directories

try:
    _table_dir = Path(TABLE_DIR)
except NameError:
    _table_dir = Path("results/extra/tables")

try:
    _fig_dir = Path(FIG_DIR)
except NameError:
    _fig_dir = Path("results/extra/figures")

try:
    _save_dir = Path(SAVE_DIR)
except NameError:
    _save_dir = Path("results/extra")

_extra_dir = _save_dir / "tifs_aux_trace_mismatch"
_table_dir.mkdir(parents=True, exist_ok=True)
_fig_dir.mkdir(parents=True, exist_ok=True)
_extra_dir.mkdir(parents=True, exist_ok=True)

# 2. Hidden-rank utilities

def _fixed_hidden_rank(n, seed=TARGET_RANK_SEED):
    """Exact rank construction used by fixed_zipf_weights()."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    rank = np.empty(n, dtype=np.int64)
    rank[perm] = np.arange(1, n + 1, dtype=np.int64)
    return rank

def _weights_from_rank(rank, s):
    w = 1.0 / (rank.astype(np.float64) ** float(s))
    return w / w.sum()

def _perturb_rank_gaussian_copula(target_rank, target_spearman, seed):
    """
    Generate an auxiliary hidden ranking whose expected Spearman correlation
    with target_rank is approximately target_spearman.

    Gaussian-copula relation:
        rho_S = (6/pi) asin(rho_G/2)
    hence
        rho_G = 2 sin(pi*rho_S/6).

    The realized Spearman correlation is returned and reported.
    """
    rho_s = float(target_spearman)
    if not (0.0 <= rho_s <= 1.0):
        raise ValueError("target_spearman must lie in [0,1].")

    if rho_s >= 1.0 - 1e-12:
        return target_rank.copy(), 1.0

    n = len(target_rank)

    # Deterministic normal scores associated with the target rank.
    # Rank 1 receives the largest latent score.
    u = 1.0 - (target_rank.astype(np.float64) - 0.5) / n
    z_target = norm.ppf(u)

    rho_g = 2.0 * np.sin(np.pi * rho_s / 6.0)
    rho_g = float(np.clip(rho_g, 0.0, 1.0))

    rng = np.random.default_rng(seed)
    eps = rng.standard_normal(n)
    z_aux = rho_g * z_target + np.sqrt(max(0.0, 1.0 - rho_g**2)) * eps

    order = np.argsort(-z_aux, kind="mergesort")
    aux_rank = np.empty(n, dtype=np.int64)
    aux_rank[order] = np.arange(1, n + 1, dtype=np.int64)

    realized = float(spearmanr(target_rank, aux_rank).statistic)
    return aux_rank, realized

# 3. Reconstruct EXACT fixed target traces from the existing setup

n_templates = len(queries)
target_rank = _fixed_hidden_rank(n_templates, TARGET_RANK_SEED)
target_weights = _weights_from_rank(target_rank, REPEAT_ZIPF_S)

# Sanity check: this MUST equal the existing aligned weights.
_existing_target_weights = fixed_zipf_weights(
    n_templates, REPEAT_ZIPF_S, seed=TARGET_RANK_SEED
)
assert np.allclose(target_weights, _existing_target_weights), \
    "Target popularity reconstruction does not match fixed_zipf_weights()."

# Keep target traces FIXED across every mismatch setting.
fixed_targets = []
for target_seed in REPEAT_TARGET_SEEDS:
    target_qids = sample_qids_with_weights(
        REPEAT_TARGET_QUERIES,
        target_seed,
        target_weights,
    )
    Xt, tt = trace_features(target_qids)
    fixed_targets.append((target_seed, Xt, tt))

print("=" * 108)
print("TIFS AUXILIARY-TRACE MISMATCH ROBUSTNESS")
print("=" * 108)
print("Target query templates :", n_templates)
print("Target queries/seed    :", REPEAT_TARGET_QUERIES)
print("Auxiliary queries      :", REPEAT_AUX_QUERIES)
print("Target seeds           :", REPEAT_TARGET_SEEDS)
print("Zipf exponent          :", REPEAT_ZIPF_S)
print("Target rank seed       :", TARGET_RANK_SEED)
print("Aux sampling seed      :", REPEAT_AUX_SEED)
print("Mismatch rho grid      :", MISMATCH_RHO_GRID)
print("Mismatch seeds         :", MISMATCH_SEEDS)

# 4. Run mismatch experiment

rows = []

for rho_target in MISMATCH_RHO_GRID:
    # At rho=1 all perturbation seeds are identical, so run only once.
    seeds_this_rho = [MISMATCH_SEEDS[0]] if rho_target == 1.0 else MISMATCH_SEEDS

    for mismatch_seed in seeds_this_rho:
        aux_rank, rho_realized = _perturb_rank_gaussian_copula(
            target_rank,
            target_spearman=rho_target,
            seed=mismatch_seed,
        )
        aux_weights = _weights_from_rank(aux_rank, REPEAT_ZIPF_S)

        # IMPORTANT: same auxiliary sampling seed across mismatch settings.
        # Therefore the intended changing factor is the popularity ranking.
        aux_qids = sample_qids_with_weights(
            REPEAT_AUX_QUERIES,
            REPEAT_AUX_SEED,
            aux_weights,
        )
        X_aux, _ = trace_features(aux_qids)

        scaler_m, global_nn_m, rankers_m = build_attack_context(
            X_aux,
            fixed_targets,
            TIFS_PROFILES,
            k=JOINT_K_MISMATCH,
        )

        for target_seed, Xt, tt in fixed_targets:
            rel = relational_only_attack(
                scaler_m, global_nn_m, Xt, tt
            )
            rows.append({
                "rho_target": rho_target,
                "rho_realized": rho_realized,
                "mismatch_seed": mismatch_seed,
                "target_seed": target_seed,
                "attack": "Relational only",
                **rel,
            })

            for attack_name, profile in TIFS_PROFILES.items():
                m = joint_profile_relational_attack(
                    scaler_m,
                    rankers_m,
                    attack_name,
                    profile,
                    Xt,
                    tt,
                )
                rows.append({
                    "rho_target": rho_target,
                    "rho_realized": rho_realized,
                    "mismatch_seed": mismatch_seed,
                    "target_seed": target_seed,
                    "attack": attack_name,
                    **m,
                })

        print(
            f"rho target={rho_target:>4.2f} | "
            f"realized={rho_realized:>7.4f} | "
            f"seed={mismatch_seed} | done"
        )

        del X_aux, scaler_m, global_nn_m, rankers_m
        gc.collect()

mismatch_detail = pd.DataFrame(rows)

# 5. Aggregate: first target seeds, then rank-perturbation seeds

# Each mismatch realization gets one mean over the SAME five target traces.
per_rank_seed = (
    mismatch_detail
    .groupby(["rho_target", "rho_realized", "mismatch_seed", "attack"], as_index=False)
    .agg(
        visible_tokens=("visible_tokens", "mean"),
        top1=("top1", "mean"),
        top5=("top5", "mean"),
        top10=("top10", "mean"),
        mrr_at_10=("mrr_at_10", "mean"),
    )
)

mismatch_summary = (
    per_rank_seed
    .groupby(["rho_target", "attack"], as_index=False)
    .agg(
        rho_realized_mean=("rho_realized", "mean"),
        rho_realized_min=("rho_realized", "min"),
        rho_realized_max=("rho_realized", "max"),
        n_rank_seeds=("mismatch_seed", "nunique"),
        visible_tokens=("visible_tokens", "mean"),
        top1_mean=("top1", "mean"),
        top1_std=("top1", "std"),
        top5_mean=("top5", "mean"),
        top10_mean=("top10", "mean"),
        mrr10_mean=("mrr_at_10", "mean"),
    )
)

# For rho=1 there is only one mismatch realization; use target-seed std
# rather than leaving the uncertainty cell empty.
aligned_std = (
    mismatch_detail[mismatch_detail["rho_target"] == 1.0]
    .groupby("attack")["top1"]
    .std()
)
mask_aligned = mismatch_summary["rho_target"] == 1.0
mismatch_summary.loc[mask_aligned, "top1_std"] = (
    mismatch_summary.loc[mask_aligned, "attack"].map(aligned_std)
)

# 6. Exact aligned-baseline gate

expected_aligned = {
    "Relational only": 0.0375,
    "Full Metadata + relational": 0.8878,
    "MM-E + relational": 0.0692,
    "MM-P + relational": 0.0592,
}

aligned_check_rows = []
for attack_name, expected in expected_aligned.items():
    observed = float(
        mismatch_summary.loc[
            (mismatch_summary["rho_target"] == 1.0)
            & (mismatch_summary["attack"] == attack_name),
            "top1_mean",
        ].iloc[0]
    )
    aligned_check_rows.append({
        "attack": attack_name,
        "expected_paper_top1": expected,
        "observed_top1": observed,
        "difference_pp": 100.0 * (observed - expected),
    })

aligned_check = pd.DataFrame(aligned_check_rows)
max_abs_diff_pp = float(aligned_check["difference_pp"].abs().max())

print("\nALIGNED BASELINE SANITY CHECK")
display(aligned_check)

if max_abs_diff_pp <= 0.25:
    print(f"PASS: rho=1 reproduces the paper baseline within {max_abs_diff_pp:.3f} pp.")
else:
    print(
        "WARNING: aligned baseline differs from the paper by "
        f"{max_abs_diff_pp:.3f} pp. Do NOT use mismatch numbers in the paper "
        "until the preceding V2 cells are confirmed unchanged."
    )

# 7. Paper-ready Top-1 table

paper_top1 = (
    mismatch_summary
    .pivot(index=["rho_target", "rho_realized_mean"],
           columns="attack",
           values="top1_mean")
    .reset_index()
)

for c in ATTACK_ORDER:
    if c in paper_top1.columns:
        paper_top1[c] = 100.0 * paper_top1[c]

paper_top1 = paper_top1[
    ["rho_target", "rho_realized_mean"] +
    [c for c in ATTACK_ORDER if c in paper_top1.columns]
]

print("\nPAPER-READY TOP-1 TABLE (%)")
display(paper_top1.round(3))

# 8. Save tables

detail_path = _table_dir / "table_tifs_aux_trace_mismatch_detail.csv"
seed_path = _table_dir / "table_tifs_aux_trace_mismatch_per_rank_seed.csv"
summary_path = _table_dir / "table_tifs_aux_trace_mismatch_summary.csv"
paper_path = _table_dir / "table_tifs_aux_trace_mismatch_paper_top1.csv"
check_path = _table_dir / "table_tifs_aux_trace_mismatch_aligned_check.csv"

mismatch_detail.to_csv(detail_path, index=False)
per_rank_seed.to_csv(seed_path, index=False)
mismatch_summary.to_csv(summary_path, index=False)
paper_top1.to_csv(paper_path, index=False)
aligned_check.to_csv(check_path, index=False)

# 9. Figure — use realized Spearman rho on the x-axis

fig, ax = plt.subplots(figsize=(8.2, 5.0))
for attack_name in ATTACK_ORDER:
    z = mismatch_summary[mismatch_summary["attack"] == attack_name].copy()
    z = z.sort_values("rho_realized_mean")
    ax.plot(
        z["rho_realized_mean"],
        100.0 * z["top1_mean"],
        marker="o",
        label=attack_name,
    )

ax.set_xlabel("Realized Spearman correlation: target vs auxiliary popularity rank")
ax.set_ylabel("Top-1 keyword recovery (%)")
ax.set_title("Robustness to auxiliary-trace popularity mismatch")
ax.grid(True, alpha=0.25)
ax.legend(fontsize=8)
fig.tight_layout()

fig_path = _fig_dir / "fig_tifs_aux_trace_mismatch_top1.png"
fig.savefig(fig_path, dpi=240, bbox_inches="tight")
plt.show()
plt.close(fig)

# 10. Compact diagnostic: amplification above relational-only

wide = mismatch_summary.pivot(
    index="rho_target", columns="attack", values="top1_mean"
).reset_index()

for attack_name in TIFS_PROFILES:
    wide[f"{attack_name}__excess_over_rel_pp"] = 100.0 * (
        wide[attack_name] - wide["Relational only"]
    )

diag_cols = [
    "rho_target",
    "Relational only",
    "Full Metadata + relational",
    "MM-E + relational",
    "MM-P + relational",
    "Full Metadata + relational__excess_over_rel_pp",
    "MM-E + relational__excess_over_rel_pp",
    "MM-P + relational__excess_over_rel_pp",
]
print("\nAMPLIFICATION ABOVE RELATIONAL-ONLY FLOOR")
display(wide[diag_cols].round(4))

# 11. Methodology manifest + standalone ZIP

methodology = {
    "experiment": "auxiliary-trace popularity mismatch robustness",
    "target_trace_fixed": True,
    "target_queries_per_seed": int(REPEAT_TARGET_QUERIES),
    "target_seeds": [int(x) for x in REPEAT_TARGET_SEEDS],
    "auxiliary_queries": int(REPEAT_AUX_QUERIES),
    "auxiliary_sampling_seed": int(REPEAT_AUX_SEED),
    "zipf_s": float(REPEAT_ZIPF_S),
    "target_rank_seed": int(TARGET_RANK_SEED),
    "requested_spearman_grid": MISMATCH_RHO_GRID,
    "rank_perturbation_seeds": MISMATCH_SEEDS,
    "rank_perturbation": (
        "Gaussian-copula perturbation of hidden query-template popularity rank; "
        "realized Spearman correlation is reported."
    ),
    "attacker_views": ATTACK_ORDER,
    "candidate_rule": (
        "public metadata is used as a hard candidate filter for Full Metadata, "
        "MM-E, and MM-P; profile-consistent candidates are ranked by the same "
        "8-dimensional relational feature vector as the final V2 experiment."
    ),
    "aligned_baseline_max_abs_difference_pp": max_abs_diff_pp,
}

manifest_path = _extra_dir / "methodology_tifs_aux_trace_mismatch.json"
manifest_path.write_text(json.dumps(methodology, indent=2), encoding="utf-8")

# Copy outputs into one compact folder for easy download / paper integration.
for src in [detail_path, seed_path, summary_path, paper_path, check_path, fig_path]:
    shutil.copy2(src, _extra_dir / src.name)

zip_base = _save_dir / "forense_cloud_tifs_aux_trace_mismatch_results"
zip_path = Path(shutil.make_archive(str(zip_base), "zip", _extra_dir))

print("\n" + "=" * 108)
print("DONE")
print("=" * 108)
print("Aligned baseline max |difference| (pp):", round(max_abs_diff_pp, 4))
print("Paper table :", paper_path)
print("Figure      :", fig_path)
print("ZIP         :", zip_path)

# Hard gate: rho=1 must reproduce the current paper numbers closely.
assert max_abs_diff_pp <= 0.25, (
    "Aligned baseline failed. Check that the original repeated-query and "
    "joint-attack cells are unchanged before using mismatch results."
)




# This final cell addresses the remaining reviewer-facing empirical issues:
#
# A. SAME-TRACE PROFILE-ONLY CONTROLS
#    - exact df only
#    - full public structural profile (df,b)
#    - exact b only
#    - padded B only
#    Candidate equivalence classes are always defined over ALL 50,000 keywords.
#    Targets are the server-visible tokens in the SAME repeated target traces
#    used by the joint relational attack.
#
# B. CORRECTED FULL-METADATA JOINT ATTACK
#    The earlier stress test conservatively used df as the Full-Metadata hard
#    filter. Here the actual Full Metadata structural profile (df,b) is used.
#    MM-E and MM-P are rerun unchanged for a clean side-by-side table.
#
# C. PARTIAL-CORPUS + RELATIONAL COMPOSITION
#    The CSP still observes the exact target df exposed by Full Metadata, but
#    its plaintext auxiliary corpus covers only alpha of Enron. For each
#    plaintext candidate w it observes x_w in one ACTUAL shared document subset.
#    We use the same hypergeometric model as the existing KCVM experiment and
#    combine it with the aligned relational profile through the explicit score
#
#      log Score(w)
#        = log Pr[X=x_w | N, d_target, n_alpha]
#          - (beta/2) || z_target - z_aux(w) ||_2^2 .
#
#    beta=1 is the primary setting. This is a controlled naive-independence
#    likelihood-style stress test, NOT a reproduction of QCCK/S-Leak/Jigsaw.
#    At alpha=1 the hypergeometric term becomes a hard exact-df filter, so the
#    scorer MUST reproduce the existing df+relational headline.
#
# D. FIXED-FRAME STORAGE ACCOUNTING GATE
#    Recomputes CSP index storage directly from final 4096-byte frame counts.
#
# Run after every preceding cell in the FULL notebook.


import gc
import json
import math
import shutil
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import hypergeom
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from IPython.display import display
from tqdm.auto import tqdm


_required = [
    "queries", "selected_vocab", "term_to_idx", "postings", "wire_stats",
    "wire_stats_idx", "df_map", "NUM_DOCS",
    "trace_features", "fixed_zipf_weights", "sample_qids_with_weights",
    "build_attack_context", "relational_only_attack",
    "joint_profile_relational_attack", "_metric_from_neighbor_rows",
    "REPEAT_ZIPF_S", "REPEAT_TARGET_QUERIES", "REPEAT_AUX_QUERIES",
    "REPEAT_TARGET_SEEDS", "REPEAT_AUX_SEED",
    "CURRENT_MANIFEST_BYTES", "MM_MANIFEST_BYTES", "WIRE_FRAME_BYTES",
    "TABLE_DIR", "FIG_DIR", "SAVE_DIR",
]
_missing = [x for x in _required if x not in globals()]
if _missing:
    raise RuntimeError(
        "Run ALL preceding cells of the FULL notebook first.\n"
        f"Missing objects: {_missing}"
    )

V = len(selected_vocab)
assert V == 50_000, f"Expected 50,000-keyword candidate universe, got {V:,}."

EXTRA_DIR = Path(SAVE_DIR) / "tifs_final_extra"
EXTRA_TABLES = EXTRA_DIR / "tables"
EXTRA_FIGS = EXTRA_DIR / "figures"
for _d in [EXTRA_DIR, EXTRA_TABLES, EXTRA_FIGS]:
    _d.mkdir(parents=True, exist_ok=True)

# Final-run configuration.
# Set FINAL_RUN=False only for a quick smoke test.
FINAL_RUN = True
if FINAL_RUN:
    PARTIAL_TARGET_SEEDS = list(REPEAT_TARGET_SEEDS)       # five traces
    PARTIAL_DOC_SEEDS = [11, 22, 33, 44, 55]             # five document subsets
else:
    PARTIAL_TARGET_SEEDS = [REPEAT_TARGET_SEEDS[0], REPEAT_TARGET_SEEDS[-1]]
    PARTIAL_DOC_SEEDS = [11, 33]

# alpha=1 is included as an exact pipeline sanity check.
PARTIAL_FRACTIONS = [0.05, 0.10, 0.20, 0.50, 1.00]
JOINT_BETA = 1.0
TOPK = 10

# 1. RECONSTRUCT THE PAPER'S ALIGNED REPEATED-TRACE SETTING

w_aligned = fixed_zipf_weights(len(queries), REPEAT_ZIPF_S)
aux_aligned_qids = sample_qids_with_weights(
    REPEAT_AUX_QUERIES, REPEAT_AUX_SEED, w_aligned
)
X_aux_aligned, _ = trace_features(aux_aligned_qids)

aligned_targets = []
for seed in REPEAT_TARGET_SEEDS:
    tq = sample_qids_with_weights(REPEAT_TARGET_QUERIES, seed, w_aligned)
    Xt, tt = trace_features(tq)
    aligned_targets.append((seed, Xt, tt))

# Arrays indexed over the same 50k plaintext candidate universe.
df_arr = wire_stats["df"].to_numpy(dtype=np.int64)
b_arr = wire_stats["exact_blocks_b"].to_numpy(dtype=np.int64)
B_arr = wire_stats["padded_capacity_B"].to_numpy(dtype=np.int64)

# Collision-free integer encoding of the pair (df,b).
_b_base = int(b_arr.max()) + 1
full_key = df_arr * _b_base + b_arr

print("=" * 112)
print("TIFS FINAL EXTRA EXPERIMENTS")
print("=" * 112)
print("Candidate universe :", V)
print("Repeated targets   :", REPEAT_TARGET_SEEDS)
print("Partial target seeds:", PARTIAL_TARGET_SEEDS)
print("Document subset seeds:", PARTIAL_DOC_SEEDS)
print("Partial fractions  :", PARTIAL_FRACTIONS)
print("Joint beta         :", JOINT_BETA)

# A. SAME-TRACE PROFILE-ONLY CONTROLS

def _profile_group_sizes(keys):
    """Group size for every candidate under one exact public signature."""
    _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    return counts[inv].astype(np.int64)

def _expected_tie_metrics_from_group_sizes(group_sizes, visible_idx):
    g = group_sizes[visible_idx].astype(np.float64)
    return {
        "visible_tokens": int(len(visible_idx)),
        "top1": float(np.mean(1.0 / g)),
        "top5": float(np.mean(np.minimum(1.0, 5.0 / g))),
        "top10": float(np.mean(np.minimum(1.0, 10.0 / g))),
        "mean_anonymity": float(np.mean(g)),
        "median_anonymity": float(np.median(g)),
    }

profile_keys = {
    "Exact df only": df_arr,
    "Full structural (df,b)": full_key,
    "Exact b only": b_arr,
    "Padded B only": B_arr,
}
profile_group_sizes = {
    name: _profile_group_sizes(keys)
    for name, keys in profile_keys.items()
}

same_trace_rows = []
for seed, Xt, tt in aligned_targets:
    vis = np.flatnonzero(tt > 0)
    for name, gs in profile_group_sizes.items():
        same_trace_rows.append({
            "target_seed": int(seed),
            "candidate_universe": V,
            "profile": name,
            **_expected_tie_metrics_from_group_sizes(gs, vis),
        })

same_trace_detail = pd.DataFrame(same_trace_rows)
same_trace_summary = (
    same_trace_detail.groupby(["candidate_universe", "profile"], as_index=False)
    .agg(
        visible_tokens_mean=("visible_tokens", "mean"),
        top1_mean=("top1", "mean"),
        top1_std=("top1", "std"),
        top5_mean=("top5", "mean"),
        top10_mean=("top10", "mean"),
        mean_anonymity=("mean_anonymity", "mean"),
        median_anonymity=("median_anonymity", "mean"),
    )
)

print("\nA. SAME-TRACE PROFILE-ONLY CONTROLS")
display(same_trace_summary)

same_trace_detail.to_csv(
    EXTRA_TABLES / "table_tifs_same_trace_profile_only_detail.csv", index=False
)
same_trace_summary.to_csv(
    EXTRA_TABLES / "table_tifs_same_trace_profile_only_summary.csv", index=False
)

# B1. ALIGNED JOINT ATTACK WITH THE ACTUAL FULL STRUCTURAL PROFILE (df,b)

corrected_profiles = {
    "Exact df + relational": df_arr,
    "Full Metadata (df,b) + relational": full_key,
    "MM-E (b) + relational": b_arr,
    "MM-P (B) + relational": B_arr,
}

sc_corr, global_corr, rankers_corr = build_attack_context(
    X_aux_aligned, aligned_targets, corrected_profiles, k=TOPK
)

aligned_joint_rows = []
for seed, Xt, tt in aligned_targets:
    rel = relational_only_attack(sc_corr, global_corr, Xt, tt)
    aligned_joint_rows.append({
        "target_seed": seed,
        "attack": "Relational only",
        **rel,
    })
    for attack_name, profile in corrected_profiles.items():
        m = joint_profile_relational_attack(
            sc_corr, rankers_corr, attack_name, profile, Xt, tt
        )
        aligned_joint_rows.append({
            "target_seed": seed,
            "attack": attack_name,
            **m,
        })

aligned_joint_detail = pd.DataFrame(aligned_joint_rows)
aligned_joint_summary = (
    aligned_joint_detail.groupby("attack", as_index=False)
    .agg(
        visible_tokens=("visible_tokens", "mean"),
        top1_mean=("top1", "mean"),
        top1_std=("top1", "std"),
        top5_mean=("top5", "mean"),
        top10_mean=("top10", "mean"),
        mrr10_mean=("mrr_at_10", "mean"),
    )
)

print("\nB1. ALIGNED JOINT ATTACK — CORRECTED FULL PROFILE")
display(aligned_joint_summary)

aligned_joint_detail.to_csv(
    EXTRA_TABLES / "table_tifs_aligned_joint_corrected_detail.csv", index=False
)
aligned_joint_summary.to_csv(
    EXTRA_TABLES / "table_tifs_aligned_joint_corrected_summary.csv", index=False
)

# Existing df+relational headline sanity gate.
_df_rel = float(
    aligned_joint_summary.loc[
        aligned_joint_summary["attack"] == "Exact df + relational", "top1_mean"
    ].iloc[0]
)
print(f"Exact-df + relational Top-1 sanity check: {_df_rel*100:.4f}%")

# B2. MISMATCH RERUN USING THE ACTUAL FULL STRUCTURAL PROFILE (df,b)

# Reuse the Gaussian-copula perturbation helper from the preceding mismatch cell.
if "_fixed_hidden_rank" not in globals() or "_perturb_rank_gaussian_copula" not in globals():
    raise RuntimeError(
        "The preceding auxiliary-mismatch cell must run first; "
        "_fixed_hidden_rank / _perturb_rank_gaussian_copula are missing."
    )

CORR_RHO_GRID = [1.00, 0.80, 0.60, 0.40, 0.20, 0.00]
CORR_MISMATCH_SEEDS = [7101, 7202, 7303]
target_rank_corr = _fixed_hidden_rank(len(queries), seed=20261015)

corrected_mismatch_rows = []

for rho_target in CORR_RHO_GRID:
    seeds_rho = [CORR_MISMATCH_SEEDS[0]] if rho_target == 1.0 else CORR_MISMATCH_SEEDS

    for mismatch_seed in seeds_rho:
        aux_rank, rho_realized = _perturb_rank_gaussian_copula(
            target_rank_corr,
            target_spearman=rho_target,
            seed=mismatch_seed,
        )
        aux_weights = _weights_from_rank(aux_rank, REPEAT_ZIPF_S)
        aux_qids = sample_qids_with_weights(
            REPEAT_AUX_QUERIES, REPEAT_AUX_SEED, aux_weights
        )
        X_aux_rho, _ = trace_features(aux_qids)

        sc_rho, global_rho, rankers_rho = build_attack_context(
            X_aux_rho, aligned_targets, corrected_profiles, k=TOPK
        )

        for target_seed, Xt, tt in aligned_targets:
            rel = relational_only_attack(sc_rho, global_rho, Xt, tt)
            corrected_mismatch_rows.append({
                "rho_target": rho_target,
                "rho_realized": rho_realized,
                "mismatch_seed": mismatch_seed,
                "target_seed": target_seed,
                "attack": "Relational only",
                **rel,
            })

            for attack_name, profile in corrected_profiles.items():
                m = joint_profile_relational_attack(
                    sc_rho, rankers_rho, attack_name, profile, Xt, tt
                )
                corrected_mismatch_rows.append({
                    "rho_target": rho_target,
                    "rho_realized": rho_realized,
                    "mismatch_seed": mismatch_seed,
                    "target_seed": target_seed,
                    "attack": attack_name,
                    **m,
                })

        print(
            f"[corrected mismatch] rho target={rho_target:.2f} "
            f"realized={rho_realized:.4f} seed={mismatch_seed} done"
        )

        del X_aux_rho, sc_rho, global_rho, rankers_rho
        gc.collect()

corrected_mismatch_detail = pd.DataFrame(corrected_mismatch_rows)

corrected_mismatch_per_rank_seed = (
    corrected_mismatch_detail
    .groupby(
        ["rho_target", "rho_realized", "mismatch_seed", "attack"],
        as_index=False
    )
    .agg(
        visible_tokens=("visible_tokens", "mean"),
        top1=("top1", "mean"),
        top5=("top5", "mean"),
        top10=("top10", "mean"),
        mrr_at_10=("mrr_at_10", "mean"),
    )
)

corrected_mismatch_summary = (
    corrected_mismatch_per_rank_seed
    .groupby(["rho_target", "attack"], as_index=False)
    .agg(
        rho_realized_mean=("rho_realized", "mean"),
        rho_realized_min=("rho_realized", "min"),
        rho_realized_max=("rho_realized", "max"),
        n_rank_seeds=("mismatch_seed", "nunique"),
        visible_tokens=("visible_tokens", "mean"),
        top1_mean=("top1", "mean"),
        top1_std=("top1", "std"),
        top5_mean=("top5", "mean"),
        top10_mean=("top10", "mean"),
        mrr10_mean=("mrr_at_10", "mean"),
    )
)

# rho=1 has one perturbation realization; use std across target traces there.
for attack_name in corrected_mismatch_summary["attack"].unique():
    vals = corrected_mismatch_detail[
        (corrected_mismatch_detail["rho_target"] == 1.0)
        & (corrected_mismatch_detail["attack"] == attack_name)
    ]["top1"]
    if len(vals) > 1:
        corrected_mismatch_summary.loc[
            (corrected_mismatch_summary["rho_target"] == 1.0)
            & (corrected_mismatch_summary["attack"] == attack_name),
            "top1_std",
        ] = float(vals.std(ddof=1))

print("\nB2. CORRECTED AUXILIARY-MISMATCH TABLE")
display(corrected_mismatch_summary)

corrected_mismatch_detail.to_csv(
    EXTRA_TABLES / "table_tifs_mismatch_corrected_fullprofile_detail.csv",
    index=False,
)
corrected_mismatch_summary.to_csv(
    EXTRA_TABLES / "table_tifs_mismatch_corrected_fullprofile_summary.csv",
    index=False,
)

# Vector figure; log y-axis separates the low-recovery curves.
fig, ax = plt.subplots(figsize=(7.6, 4.7))
_mismatch_order = [
    "Relational only",
    "Exact df + relational",
    "Full Metadata (df,b) + relational",
    "MM-E (b) + relational",
    "MM-P (B) + relational",
]
for attack_name in _mismatch_order:
    z = corrected_mismatch_summary[
        corrected_mismatch_summary["attack"] == attack_name
    ].sort_values("rho_realized_mean")
    ax.plot(
        z["rho_realized_mean"],
        100.0 * z["top1_mean"],
        marker="o",
        label=attack_name,
    )
ax.set_yscale("log")
ax.set_xlabel("Realized Spearman correlation")
ax.set_ylabel("Top-1 recovery (%)")
ax.set_title("Auxiliary-trace mismatch with corrected Full Metadata profile")
ax.grid(True, alpha=0.25)
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(
    EXTRA_FIGS / "fig_tifs_mismatch_corrected_fullprofile.pdf",
    bbox_inches="tight",
)
fig.savefig(
    EXTRA_FIGS / "fig_tifs_mismatch_corrected_fullprofile.png",
    dpi=240,
    bbox_inches="tight",
)
plt.close(fig)

# C. PARTIAL-CORPUS + RELATIONAL COMPOSITION

# The attack uses exact target df as exposed by Full Metadata.
# Plaintext candidate statistics come from one actual shared subset of documents.
# The relational side information stays in the aligned setting so this experiment
# isolates corpus-knowledge coverage alpha.

sc_partial = StandardScaler()
A_partial = sc_partial.fit_transform(X_aux_aligned).astype(np.float32)

target_cache_partial = {}
for seed, Xt, tt in aligned_targets:
    if seed in PARTIAL_TARGET_SEEDS:
        target_cache_partial[seed] = {
            "T": sc_partial.transform(Xt).astype(np.float32),
            "total": tt,
            "vis": np.flatnonzero(tt > 0),
        }

def _actual_subset_counts(seed, fractions):
    """
    Count every plaintext candidate in one actual document subset.
    One random priority vector is reused across fractions, so larger alpha
    produces a nested superset for that seed.
    """
    fractions = np.asarray(fractions, dtype=np.float64)
    rng = np.random.default_rng(seed)
    priority = rng.random(NUM_DOCS)

    counts = np.zeros((len(fractions), V), dtype=np.int32)
    for i, t in enumerate(tqdm(selected_vocab, desc=f"doc subset seed {seed}", leave=False)):
        arr = np.frombuffer(postings[t], dtype=np.uint32)
        if len(arr):
            u = priority[arr]
            counts[:, i] = (u[:, None] <= fractions[None, :]).sum(axis=0)
    return counts

def _count_group_structure(aux_counts):
    order = np.argsort(aux_counts, kind="stable")
    sorted_counts = aux_counts[order]
    ux, starts, cnts = np.unique(
        sorted_counts, return_index=True, return_counts=True
    )
    return (
        ux.astype(np.int64),
        order.astype(np.int64),
        starts.astype(np.int64),
        cnts.astype(np.int64),
    )

def _expected_topk_from_better_tied(better, tied):
    tied = max(1, int(tied))
    better = int(better)

    def pk(k):
        if better >= k:
            return 0.0
        if better + tied <= k:
            return 1.0
        return max(0.0, min(1.0, (k - better) / tied))

    return pk(1), pk(5), pk(10)

def _metadata_only_metrics_same_trace(aux_counts, fraction, visible_idx):
    """
    Hypergeometric-likelihood metadata-only recovery on the SAME repeated trace.
    Ties are averaged uniformly, as in the existing KCVM experiment.
    """
    n_alpha = int(round(float(fraction) * NUM_DOCS))
    ux, cx = np.unique(aux_counts, return_counts=True)

    ll_cache = {}
    top1 = []
    top5 = []
    top10 = []

    for true_idx in visible_idx:
        d = int(df_arr[true_idx])
        x_true = int(aux_counts[true_idx])

        if d not in ll_cache:
            ll_cache[d] = hypergeom.logpmf(ux, NUM_DOCS, d, n_alpha)

        scores = ll_cache[d]
        st = float(hypergeom.logpmf(x_true, NUM_DOCS, d, n_alpha))

        if np.isfinite(st):
            better = int(cx[scores > st + 1e-12].sum())
            tied = int(
                cx[np.isclose(scores, st, rtol=0.0, atol=1e-12)].sum()
            )
        else:
            better = int(cx[np.isfinite(scores)].sum())
            tied = int(cx[~np.isfinite(scores)].sum())

        p1, p5, p10 = _expected_topk_from_better_tied(better, tied)
        top1.append(p1)
        top5.append(p5)
        top10.append(p10)

    return {
        "visible_tokens": int(len(visible_idx)),
        "top1": float(np.mean(top1)),
        "top5": float(np.mean(top5)),
        "top10": float(np.mean(top10)),
    }

def _joint_bayes_topk_one(
    tvec,
    target_df,
    A_candidates,
    group_struct,
    fraction,
    k=10,
    beta=1.0,
):
    """
    EXACT top-k for:
      log Hypergeom(x_w | N,target_df,n_alpha)
      - beta/2 * standardized_relational_distance^2

    Branch-and-bound is exact because the relational term is <= 0, so a
    group's metadata log-likelihood is an upper bound on every candidate score
    in that group.
    """
    ux, order, starts, cnts = group_struct
    n_alpha = int(round(float(fraction) * NUM_DOCS))

    ll = hypergeom.logpmf(ux, NUM_DOCS, int(target_df), n_alpha)
    finite = np.isfinite(ll)
    if not np.any(finite):
        return np.empty(0, dtype=np.int64)

    # Highest metadata upper bound first.
    group_order = np.argsort(
        -np.where(finite, ll, -np.inf),
        kind="stable",
    )

    best_scores = np.empty(0, dtype=np.float64)
    best_idx = np.empty(0, dtype=np.int64)

    for gi in group_order:
        meta = float(ll[gi])
        if not np.isfinite(meta):
            break

        # Since relational score <= 0, no candidate in this or any later
        # group can beat the current kth score once meta is below it.
        if len(best_scores) >= k and meta <= float(best_scores.min()) + 1e-12:
            break

        s = int(starts[gi])
        e = s + int(cnts[gi])
        cand = order[s:e]

        diff = A_candidates[cand] - tvec
        d2 = np.einsum("ij,ij->i", diff, diff, optimize=True)
        scores = meta - 0.5 * float(beta) * d2.astype(np.float64)

        kk = min(k, len(scores))
        if kk < len(scores):
            loc = np.argpartition(scores, -kk)[-kk:]
        else:
            loc = np.arange(len(scores))

        cand_scores = scores[loc]
        cand_idx = cand[loc]

        if len(best_scores) == 0:
            merged_scores = cand_scores
            merged_idx = cand_idx
        else:
            merged_scores = np.concatenate([best_scores, cand_scores])
            merged_idx = np.concatenate([best_idx, cand_idx])

        kk2 = min(k, len(merged_scores))
        if kk2 < len(merged_scores):
            keep = np.argpartition(merged_scores, -kk2)[-kk2:]
        else:
            keep = np.arange(len(merged_scores))

        best_scores = merged_scores[keep]
        best_idx = merged_idx[keep]

    if len(best_scores) == 0:
        return best_idx

    ord_final = np.argsort(-best_scores, kind="stable")
    return best_idx[ord_final]

def _joint_bayes_metrics(
    aux_counts,
    fraction,
    T_target,
    target_total,
    beta=1.0,
    k=10,
):
    vis = np.flatnonzero(target_total > 0)
    groups = _count_group_structure(aux_counts)

    top1 = top5 = top10 = 0
    rr = []

    for true_idx in tqdm(
        vis,
        desc=f"joint alpha={fraction:.2f}",
        leave=False,
    ):
        nbrs = _joint_bayes_topk_one(
            T_target[true_idx],
            int(df_arr[true_idx]),
            A_partial,
            groups,
            fraction,
            k=k,
            beta=beta,
        )
        pos = np.flatnonzero(nbrs == int(true_idx))
        if len(pos):
            rank = int(pos[0]) + 1
            top1 += int(rank <= 1)
            top5 += int(rank <= 5)
            top10 += int(rank <= 10)
            rr.append(1.0 / rank)
        else:
            rr.append(0.0)

    n = max(1, len(vis))
    return {
        "visible_tokens": int(len(vis)),
        "top1": top1 / n,
        "top5": top5 / n,
        "top10": top10 / n,
        "mrr_at_10": float(np.mean(rr)),
    }

# Relational-only baseline for these same target traces.
global_nn_partial = NearestNeighbors(
    n_neighbors=TOPK,
    metric="euclidean",
    algorithm="brute",
    n_jobs=-1,
).fit(A_partial)

rel_baseline = {}
for seed in PARTIAL_TARGET_SEEDS:
    z = target_cache_partial[seed]
    vis = z["vis"]
    _, nbrs = global_nn_partial.kneighbors(z["T"][vis])
    rel_baseline[seed] = _metric_from_neighbor_rows(nbrs, vis)

partial_rows = []

# Compute all requested alpha counts together for each document-subset seed.
for doc_seed in PARTIAL_DOC_SEEDS:
    counts_mat = _actual_subset_counts(doc_seed, PARTIAL_FRACTIONS)

    for fi, alpha in enumerate(PARTIAL_FRACTIONS):
        # alpha=1 is identical for every subset seed; run it once.
        if float(alpha) == 1.0 and doc_seed != PARTIAL_DOC_SEEDS[0]:
            continue

        aux_counts = counts_mat[fi]

        for target_seed in PARTIAL_TARGET_SEEDS:
            z = target_cache_partial[target_seed]
            vis = z["vis"]

            meta = _metadata_only_metrics_same_trace(
                aux_counts, alpha, vis
            )
            joint = _joint_bayes_metrics(
                aux_counts,
                alpha,
                z["T"],
                z["total"],
                beta=JOINT_BETA,
                k=TOPK,
            )
            rel = rel_baseline[target_seed]

            partial_rows.append({
                "aux_fraction": float(alpha),
                "doc_subset_seed": int(doc_seed),
                "target_seed": int(target_seed),
                "candidate_universe": V,
                "attack": "Exact df metadata only",
                **meta,
            })
            partial_rows.append({
                "aux_fraction": float(alpha),
                "doc_subset_seed": int(doc_seed),
                "target_seed": int(target_seed),
                "candidate_universe": V,
                "attack": "Exact df + relational (partial-corpus joint)",
                **joint,
            })
            partial_rows.append({
                "aux_fraction": float(alpha),
                "doc_subset_seed": int(doc_seed),
                "target_seed": int(target_seed),
                "candidate_universe": V,
                "attack": "Relational only",
                **rel,
            })

        print(f"[partial corpus] seed={doc_seed} alpha={alpha:.2f} done")

    del counts_mat
    gc.collect()

partial_detail = pd.DataFrame(partial_rows)

# To avoid overweighting target seeds, first average the five target traces
# within each actual document-subset realization.
partial_per_subset = (
    partial_detail
    .groupby(
        ["aux_fraction", "doc_subset_seed", "candidate_universe", "attack"],
        as_index=False,
    )
    .agg(
        visible_tokens=("visible_tokens", "mean"),
        top1=("top1", "mean"),
        top5=("top5", "mean"),
        top10=("top10", "mean"),
        mrr_at_10=("mrr_at_10", "mean"),
    )
)

partial_summary = (
    partial_per_subset
    .groupby(["aux_fraction", "candidate_universe", "attack"], as_index=False)
    .agg(
        n_document_subsets=("doc_subset_seed", "nunique"),
        visible_tokens=("visible_tokens", "mean"),
        top1_mean=("top1", "mean"),
        top1_std=("top1", "std"),
        top5_mean=("top5", "mean"),
        top10_mean=("top10", "mean"),
        mrr10_mean=("mrr_at_10", "mean"),
    )
)

# alpha=1 has only one actual subset realization; use target-trace std.
for attack_name in partial_summary["attack"].unique():
    vals = partial_detail[
        (partial_detail["aux_fraction"] == 1.0)
        & (partial_detail["attack"] == attack_name)
    ]["top1"]
    if len(vals) > 1:
        partial_summary.loc[
            (partial_summary["aux_fraction"] == 1.0)
            & (partial_summary["attack"] == attack_name),
            "top1_std",
        ] = float(vals.std(ddof=1))

print("\nC. PARTIAL-CORPUS + RELATIONAL COMPOSITION")
display(partial_summary)

partial_detail.to_csv(
    EXTRA_TABLES / "table_tifs_partial_corpus_joint_detail.csv", index=False
)
partial_per_subset.to_csv(
    EXTRA_TABLES / "table_tifs_partial_corpus_joint_per_subset.csv", index=False
)
partial_summary.to_csv(
    EXTRA_TABLES / "table_tifs_partial_corpus_joint_summary.csv", index=False
)

# Paper-ready Top-1 (%).
partial_paper = (
    partial_summary
    .pivot(
        index=["aux_fraction", "candidate_universe"],
        columns="attack",
        values="top1_mean",
    )
    .reset_index()
)
for c in partial_paper.columns:
    if c not in ["aux_fraction", "candidate_universe"]:
        partial_paper[c] = 100.0 * partial_paper[c]

partial_paper.to_csv(
    EXTRA_TABLES / "table_tifs_partial_corpus_joint_paper_top1.csv",
    index=False,
)

print("\nPAPER-READY PARTIAL-CORPUS TOP-1 (%)")
display(partial_paper.round(3))

# Vector plot.
fig, ax = plt.subplots(figsize=(7.4, 4.6))
for attack_name in [
    "Relational only",
    "Exact df metadata only",
    "Exact df + relational (partial-corpus joint)",
]:
    z = partial_summary[
        partial_summary["attack"] == attack_name
    ].sort_values("aux_fraction")
    ax.plot(
        100.0 * z["aux_fraction"],
        100.0 * z["top1_mean"],
        marker="o",
        label=attack_name,
    )
ax.set_xscale("log")
ax.set_xlabel("Known auxiliary corpus (%)")
ax.set_ylabel("Top-1 recovery (%)")
ax.set_title("Joint recovery under partial plaintext-corpus knowledge")
ax.grid(True, alpha=0.25)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(
    EXTRA_FIGS / "fig_tifs_partial_corpus_joint.pdf",
    bbox_inches="tight",
)
fig.savefig(
    EXTRA_FIGS / "fig_tifs_partial_corpus_joint.png",
    dpi=240,
    bbox_inches="tight",
)
plt.close(fig)

# D. FIXED-FRAME STORAGE ACCOUNTING GATE

real_frames = int(b_arr.sum())
padded_frames = int(B_arr.sum())

storage_rows = [
    {
        "profile": "Full Metadata",
        "stored_frames": real_frames,
        "frame_bytes": WIRE_FRAME_BYTES,
        "public_entry_bytes_per_term": CURRENT_MANIFEST_BYTES,
        "public_entry_total_bytes": V * CURRENT_MANIFEST_BYTES,
        "csp_index_bytes": real_frames * WIRE_FRAME_BYTES
                           + V * CURRENT_MANIFEST_BYTES,
    },
    {
        "profile": "MM-E",
        "stored_frames": real_frames,
        "frame_bytes": WIRE_FRAME_BYTES,
        "public_entry_bytes_per_term": MM_MANIFEST_BYTES,
        "public_entry_total_bytes": V * MM_MANIFEST_BYTES,
        "csp_index_bytes": real_frames * WIRE_FRAME_BYTES
                           + V * MM_MANIFEST_BYTES,
    },
    {
        "profile": "MM-P",
        "stored_frames": padded_frames,
        "frame_bytes": WIRE_FRAME_BYTES,
        "public_entry_bytes_per_term": MM_MANIFEST_BYTES,
        "public_entry_total_bytes": V * MM_MANIFEST_BYTES,
        "csp_index_bytes": padded_frames * WIRE_FRAME_BYTES
                           + V * MM_MANIFEST_BYTES,
    },
]
storage_audit = pd.DataFrame(storage_rows)
storage_audit["csp_index_mib"] = storage_audit["csp_index_bytes"] / (1024**2)

print("\nD. FINAL FIXED-FRAME STORAGE ACCOUNTING")
display(storage_audit)

storage_audit.to_csv(
    EXTRA_TABLES / "table_tifs_final_storage_accounting.csv", index=False
)

# E. GATES + MANIFEST + ZIP

def _get_top1(df, attack, fraction=None, rho=None):
    z = df[df["attack"] == attack]
    if fraction is not None:
        z = z[np.isclose(z["aux_fraction"], fraction)]
    if rho is not None:
        z = z[np.isclose(z["rho_target"], rho)]
    return float(z["top1_mean"].iloc[0])

partial_alpha1_joint = _get_top1(
    partial_summary,
    "Exact df + relational (partial-corpus joint)",
    fraction=1.0,
)

storage_expected = {
    "Full Metadata": 225.82,
    "MM-E": 225.63,
    "MM-P": 234.53,
}
storage_max_abs_diff = max(
    abs(
        float(
            storage_audit.loc[
                storage_audit["profile"] == p, "csp_index_mib"
            ].iloc[0]
        ) - target
    )
    for p, target in storage_expected.items()
)

gates = {
    "G1_candidate_universe_is_50000": V == 50_000,
    "G2_same_trace_profile_controls_completed":
        same_trace_summary["profile"].nunique() == 4,
    "G3_aligned_df_relational_reproduces_headline":
        abs(_df_rel - 0.8878) <= 0.0025,
    "G4_corrected_full_profile_mismatch_completed":
        corrected_mismatch_summary["rho_target"].nunique() == len(CORR_RHO_GRID),
    "G5_partial_corpus_joint_completed":
        partial_summary["aux_fraction"].nunique() == len(PARTIAL_FRACTIONS),
    "G6_partial_alpha1_joint_reproduces_headline":
        abs(partial_alpha1_joint - 0.8878) <= 0.0025,
    "G7_fixed_frame_storage_matches_paper_within_0_02MiB":
        storage_max_abs_diff <= 0.02,
}
gates["all_final_extra_gates_pass"] = bool(all(gates.values()))

manifest = {
    "candidate_universe": V,
    "same_trace_targets": list(map(int, REPEAT_TARGET_SEEDS)),
    "aligned_auxiliary_query_count": int(REPEAT_AUX_QUERIES),
    "aligned_auxiliary_sampling_seed": int(REPEAT_AUX_SEED),
    "zipf_s": float(REPEAT_ZIPF_S),
    "full_metadata_structural_profile": ["exact_df", "exact_b"],
    "partial_corpus_fractions": PARTIAL_FRACTIONS,
    "partial_target_seeds": list(map(int, PARTIAL_TARGET_SEEDS)),
    "partial_document_subset_seeds": list(map(int, PARTIAL_DOC_SEEDS)),
    "partial_joint_score": (
        "log Hypergeom(x_w | N, d_target, n_alpha) "
        "- beta/2 * squared standardized relational Euclidean distance"
    ),
    "joint_beta": JOINT_BETA,
    "partial_joint_scope": (
        "controlled stress test; exact target df is server-visible under "
        "Full Metadata; plaintext candidate counts come from actual shared "
        "auxiliary document subsets; relational auxiliary trace remains aligned"
    ),
    "storage_formula": (
        "stored_frames * 4096 + 50,000 * public_entry_bytes_per_term"
    ),
    "storage_max_abs_difference_from_paper_MiB": storage_max_abs_diff,
    "gates": gates,
}

(EXTRA_DIR / "methodology_tifs_final_extra.json").write_text(
    json.dumps(manifest, indent=2), encoding="utf-8"
)
(EXTRA_DIR / "gates_tifs_final_extra.json").write_text(
    json.dumps(gates, indent=2), encoding="utf-8"
)

zip_base = Path(SAVE_DIR) / "forense_cloud_tifs_final_extra_results"
zip_path = Path(shutil.make_archive(str(zip_base), "zip", EXTRA_DIR))

print("\n" + "=" * 112)
print("FINAL EXTRA EXPERIMENT GATES")
print("=" * 112)
print(json.dumps(gates, indent=2))
print("alpha=1 partial-corpus joint Top-1:",
      f"{100*partial_alpha1_joint:.4f}%")
print("storage max abs difference (MiB):",
      f"{storage_max_abs_diff:.6f}")
print("RESULT DIR:", EXTRA_DIR)
print("ZIP:", zip_path)

assert gates["all_final_extra_gates_pass"], (
    "At least one final experiment gate failed. Inspect tables before "
    "updating the manuscript."
)
