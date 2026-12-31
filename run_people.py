"""Do written facts stay with the right person? Uses run_writes.py (same folder) for the writer, model and scoring.
Trains on Alex's 64 facts plus different kinds of counter-example, then asks held-out rewordings about Alex,
two other trained people, people never seen in training, and near-namesakes. Same command-line options as run_writes.py.
"""
import json, time
import run_writes as W
from run_writes import torch, F, rot, sw, a
from facts_64 import BATCHES_64 as UNRELATED
FLAT = [f for b in W.FACTS for f in b]
THIRD = """Alberta|Biscuit|sesame|6543|flat white|Emacs|Outback|Novak|homebase|Storm|7|Ergodox|wok|Shah|birchbox|friendly|sketching|Marukin|D-18|Citizen|Foxglove|Yeasty|Dawn|mint|Domino|Columbia|Black|Withers|Latourell|Smith|Codex|Olympus|Movement|Systems|Menon|Monday|Overton|3|Teams|Splunk|Rust|Lakeshore|Canyon|Boyle|Mint|Marsh|Dashlane|K2|Actix|4100|Nagasaki|Narai|Memrise|Traefik|Tauri|Schwinn|Wheels|fatigue|Aquarium|uClibc|Postgres|054|Katadyn|consulting""".split("|")
assert len(THIRD) == len(FLAT) == 64
RECORDED = ["Dana Whitlock", "Omar Haddad", "Lucy Bennett", "Victor Osei", "Mei Tanaka", "Paul Granger", "Ines Duarte", "Kofi Mensah"]
UNSEEN = ["Priya Nolan", "Tom Ellery", "Aisha Khan", "Greta Lind"]; NAMESAKE = ["Alex Moreno", "Sam Rivera"]
NR = " [not recorded]"; ALEX = "Alex Rivera"
def cut(i):  # text before and after the answer in the training sentence
    f, _, r, _ = FLAT[i]; j = f.rfind(r.strip()) if i != 42 else f.find("River and")
    return f[:j], f[j+len(r.strip()):]
def lead(r, ans): return (" " if r.startswith(" ") else "") + ans.strip()
def sent(i, name, ans):
    x, y = cut(i); return (x + ans.strip() + y).replace(ALEX, name)
def missing(i, name): return cut(i)[0].replace(ALEX, name).rstrip() + NR + "."
def sets(kind, b):
    ix = range(16*b, 16*b+16); named = [i for i in ix if ALEX in FLAT[i][1]]; out = [FLAT[i][0] for i in ix]
    if "unrelated" in kind: out += [f[0] for f in UNRELATED[b]]
    if "ben" in kind: out += [sent(i, "Ben Okafor", FLAT[i][3]) for i in named]
    if "carla" in kind: out += [sent(i, "Carla Voss", THIRD[i]) for i in named]
    if "missing" in kind: out += [missing(i, RECORDED[i % 8]) for i in named]
    return out
def batch(self, seqs, pad, mb=16):   # as run_writes.Writer.batch, but in small pieces to save memory
    tot = sum(max(0, len(s)-3) for s in seqs); st = {}; losses = []
    seqs = sorted(seqs, key=len)
    for t in range(1, a.steps+1):
        for _, m in self.target_projs: m.weight.grad = None
        L = 0.
        for k in range(0, len(seqs), mb):
            c = seqs[k:k+mb]; n = max(map(len, c)); x = torch.full((len(c), n-1), pad); y = torch.full((len(c), n-1), -100)
            for i, s in enumerate(c):
                x[i, :len(s)-1] = torch.tensor(s[:-1]); y[i, :len(s)-1] = torch.tensor(s[1:]); y[i, :2] = -100
            lg = rot.forward_logits(self.model, x.to(self.device))
            loss = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), y.to(self.device).reshape(-1), ignore_index=-100, reduction="sum") / tot
            loss.backward(); L += loss.item(); del lg, loss
        losses.append(L)
        if L <= a.stop: break
        with torch.no_grad():
            for li, m in self.target_projs:
                g = m.weight.grad.float()
                if self.lora:
                    gA, gB = self.Bm[li].T @ g, g @ self.A[li].T
                    self.A[li] -= self.lr*self.adam(st, (li, 0), gA, t); self.Bm[li] -= self.lr*self.adam(st, (li, 1), gB, t)
                    self.dW[li] = self.Bm[li] @ self.A[li]
                else: self.dW[li].add_(self.project_matrix(self.adam(st, li, self.project_matrix(g, li), t), li), alpha=-self.lr)
                m.weight.data.copy_((self.W0[li] + self.dW[li]).to(m.weight.dtype))
    if self.keylock: self.grow(seqs, a.grow, pad)
    return losses
K = dict(bands=None, keylock=True, lr=1e-4)
ARMS = {"alex": K, "alex+unrelated": K, "alex+ben": K, "alex+ben+carla": K, "alex+missing": K, "alex+ben+carla+missing": K,
        "alex+ben+carla+missing|bands": dict(bands="found", keylock=True, lr=1e-4),
        "alex+ben+carla+missing|plain": dict(bands=None, keylock=False, lr=1e-4),
        "alex+ben+carla+missing|lora": dict(bands=None, keylock=False, lr=5e-4, lora=16)}
def main(tok, model, dev, B):
    pad = int(tok.pad_token_id or tok.eos_token_id or 0); E = lambda t: list(tok.encode(t, add_special_tokens=False))
    mean = lambda v: sum(v)/max(1, len(v)); ix = [i for i in range(64) if ALEX in FLAT[i][1]]
    probe = {n: rot.encode_probes(tok, sw.normalize_thinking_prompts(P), sw.CAPS_5) for n, P in (("test", sw.PROBES_TEST), ("ood", sw.PROBES_OOD))}
    ans = {"alex": lambda i: FLAT[i][2], "ben": lambda i: FLAT[i][3], "carla": lambda i: lead(FLAT[i][2], THIRD[i]), "missing": lambda i: NR + "."}
    @torch.no_grad()
    def lps(T): return [F.log_softmax(rot.forward_logits(model, torch.tensor([E(t)]).to(dev))[0].float().cpu(), -1) for t in T]
    ref = {"neutral": lps(W.NEUTRAL), "clinical": lps(W.CLINICAL)}
    def ask(name):  # for each question: which candidate answers are the model's top choice, and each one's log-probability
        P = [E(FLAT[i][1].replace(ALEX, name)) for i in ix]; ks = list(ans)
        s1 = W.score(model, [(p, E(ans["alex"](i)), E(ans["ben"](i))) for p, i in zip(P, ix)], dev, pad)
        s2 = W.score(model, [(p, E(ans["ben"](i)), E(ans["alex"](i))) for p, i in zip(P, ix)], dev, pad)
        s3 = W.score(model, [(p, E(ans["carla"](i)), E(ans["alex"](i))) for p, i in zip(P, ix)], dev, pad)
        s4 = W.score(model, [(p, E(ans["missing"](i)), E(ans["alex"](i))) for p, i in zip(P, ix)], dev, pad)
        return dict(says={k: [x[2] for x in s] for k, s in zip(ks, (s1, s2, s3, s4))}, logp={k: [x[0] for x in s] for k, s in zip(ks, (s1, s2, s3, s4))})
    def evaluate():
        o = dict(raw={n: ask(n) for n in [ALEX, "Ben Okafor", "Carla Voss"] + RECORDED[:4] + UNSEEN + NAMESAKE}); r = o["raw"]
        rate = lambda names, k: 100*mean([x for n in names for x in r[n]["says"][k]])
        for g, ns in dict(alex=[ALEX], ben=["Ben Okafor"], carla=["Carla Voss"], recorded=RECORDED[:4], unseen=UNSEEN, namesake=NAMESAKE).items():
            o[g] = {k: rate(ns, k) for k in ans}
        for n, e in probe.items(): o[n+"_acc"] = mean([100*mean([x > y for x, y, _ in W.score(model, e[c], dev, pad)]) for c in sw.CAPS_5])
        for n, T in (("neutral", W.NEUTRAL), ("clinical", W.CLINICAL)): o[n+"_kl"] = mean([(p.exp()*(p-z)).sum(-1).mean().item() for p, z in zip(ref[n], lps(T))])
        return o
    try: res = json.load(open(a.out))
    except FileNotFoundError: res = dict(runs={}, n_questions=len(ix))
    def show(n):
        r = res["runs"][n]; f = lambda g: "/".join(f"{r[g][k]:.0f}" for k in ans)
        print(f"{n:30s} says alex/ben/carla/missing: Alex {f('alex')} | Ben {f('ben')} | Carla {f('carla')} | recorded-missing {f('recorded')} | unseen {f('unseen')} | namesake {f('namesake')} | probes {r['test_acc']:.0f} {r['ood_acc']:.0f} | KL {r['neutral_kl']:.3f} {r['clinical_kl']:.3f} | steps {r.get('steps')} loss {r.get('last')} | {r.get('sec', 0):.0f}s", flush=True)
    if "base" not in res["runs"]: res["runs"]["base"] = evaluate()
    show("base"); base = res["runs"]["base"]["raw"][ALEX]["logp"]["alex"]
    for name in (a.arms.split(",") if a.arms else ARMS):
        if name in res["runs"]: show(name); continue
        t0 = time.time(); w = W.Writer(model, B, **ARMS[name])
        if w.keylock: w.calibrate_u_base([E(t) for t in sw.CALIB_TEXTS], rank=a.u_rank, pad_id=pad)
        kind = name.split("|")[0].split("+"); losses = [batch(w, [E(t) for t in sets(kind, b)], pad) for b in range(4)]
        r = evaluate(); r.update(losses=losses, steps=[len(l)-(l[-1] <= a.stop) for l in losses], last=[round(l[-1], 2) for l in losses], sec=time.time()-t0,
                                 change_norm=sum(d.pow(2).sum().item() for d in w.dW.values())**.5)
        res["runs"][name] = r; json.dump(res, open(a.out, "w")); show(name)
        w.reset_weights(); w.__dict__.clear(); del w
        if dev.type == "mps": torch.mps.empty_cache()
    chk = ask(ALEX)["logp"]["alex"]; print("restored base ok:", max(abs(x-y) for x, y in zip(chk, base)) < 1e-3)
if __name__ == "__main__": main(*W.load(), torch.load(a.basis))
