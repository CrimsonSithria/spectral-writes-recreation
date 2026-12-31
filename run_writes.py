"""Write the repo's 64 made-up facts (4 batches of 16) into one small model, comparing methods fairly.
Every method edits the same mlp.down_proj layers, same facts, same Adam, same stop rule (loss<=stop or max steps).
Full-matrix methods use the repo's own two projections; LoRA uses the same gradients through B@A.
Extra controls: random protected directions instead of the found bands, key-lock only, bands only.
"""
import argparse, json, sys, time
ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True); ap.add_argument("--basis", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--model", default="Qwen/Qwen3.5-2B-Base"); ap.add_argument("--arms", default="")
ap.add_argument("--steps", type=int, default=30); ap.add_argument("--stop", type=float, default=0.15)
ap.add_argument("--u-rank", type=int, default=384); ap.add_argument("--grow", type=int, default=64)
a = ap.parse_args()
sys.path[:0] = [a.repo, a.repo + "/experiments"]
import torch, torch.nn.functional as F
import spectral_writes as sw
from spectral_writes import rotation as rot, writer as wr
from persona_facts_64 import PERSONA_FACT_BATCHES_64 as FACTS
wr.top_orthonormal_basis = (lambda f: lambda X, r: f(X.cpu(), r).to(X.device))(wr.top_orthonormal_basis)

NEUTRAL = [
 "The river rises in the northern hills and runs south for about ninety miles before it meets the sea. In spring the water is high and brown with silt, and small boats stay tied up at the town quay until the flood has passed.",
 "To replace the washer, first turn off the water at the main valve. Open the tap to drain the pipe, remove the handle, and unscrew the bonnet with a spanner. The old washer sits at the bottom of the stem and can be prised off with a flat screwdriver.",
 "Photosynthesis converts light energy into chemical energy. In the first stage, light is absorbed by chlorophyll and water is split, releasing oxygen. In the second stage, carbon dioxide is fixed into sugars that the plant can store or burn.",
 "def mean(values):\n    total = 0\n    for v in values:\n        total += v\n    return total / len(values)\n",
 "The committee met on Tuesday to discuss the budget. Members agreed that spending on roads should rise, but they could not settle how to pay for it. A second meeting was arranged for the following month.",
]
CLINICAL = [
 "A 58-year-old man presents to the emergency department with two hours of central chest pain radiating to the left arm. He is sweating and nauseated. The electrocardiogram shows ST elevation in leads II, III and aVF. Aspirin was given on arrival.",
 "Sepsis should be suspected when a patient with infection has a new change in mental state, low blood pressure or fast breathing. Blood cultures and a lactate should be taken, and broad-spectrum antibiotics given without delay.",
 "There is no evidence of myocardial infarction on this visit. The troponin was normal at zero and three hours, and the pain was reproduced by pressing on the chest wall. She was discharged with advice to return if symptoms came back.",
]
OTHER = "Priya Nolan"

def load():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(dev).eval()
    return AutoTokenizer.from_pretrained(a.model), m, dev

@torch.no_grad()
def score(model, items, dev, pad, bs=16):
    """per item: logP(right), logP(wrong), is every right token the model's top choice"""
    seqs = [(p + c, len(p) - 1, len(c)) for p, r, w in items for c in (r, w)]; s = []
    for i in range(0, len(seqs), bs):
        ch = seqs[i:i+bs]; L = max(len(x[0]) for x in ch); inp = torch.full((len(ch), L), pad, dtype=torch.long)
        for j, x in enumerate(ch): inp[j, :len(x[0])] = torch.tensor(x[0])
        lg = rot.forward_logits(model, inp.to(dev))
        for j, (ids, p0, n) in enumerate(ch):
            lp = F.log_softmax(lg[j, p0:p0+n].float().cpu(), -1); t = torch.tensor(ids[p0+1:p0+1+n])
            s.append((lp[torch.arange(n), t].mean().item(), bool((lp.argmax(-1) == t).all())))
    return [(s[i][0], s[i+1][0], s[i][1]) for i in range(0, len(s), 2)]

class Writer(wr.HighModeSpectralWriter):
    """arm: bands = 'found' | 'random' | None (output side), recall_only, keylock = input side, lora = rank or 0"""
    def __init__(self, model, B, bands, keylock, lr, recall_only=False, lora=0, seed=0):
        P = B["P_prot"]
        if bands == "random": P = torch.linalg.qr(torch.randn(P.shape, generator=torch.Generator().manual_seed(seed)))[0]
        super().__init__(model, mode="rotated_recall_only" if recall_only else "rotated_recall_plus", P_prot=P, P_recall=B["P_recall"], lr=lr)
        self.found = B["P_prot"].to(self.device); self.keylock = keylock; self.lora = lora
        if bands is None: self.P_prot = None
        if lora:
            g = torch.Generator().manual_seed(seed); self.A, self.Bm = {}, {}
            for li in self.target_layers:
                do, di = self.W0[li].shape
                self.A[li] = (torch.randn(lora, di, generator=g) / di**.5).to(self.device); self.Bm[li] = torch.zeros(do, lora, device=self.device)
    @torch.no_grad()
    def grow(self, seqs, rank, pad):
        for li, X in wr.capture_mlp_input_keys(self.model, seqs, self.target_projs, self.device, pad_id=pad).items():
            U = self.U_keys.get(li); X = X.cpu()
            if U is not None:
                U = U.cpu(); X = X - (X @ U) @ U.T
            N = wr.top_orthonormal_basis(X, rank)
            self.U_keys[li] = (N if U is None else torch.linalg.qr(torch.cat([U, N], 1).double())[0].float()).contiguous().to(self.device)
    def adam(self, st, key, g, t):
        m, v = st.setdefault(key, (torch.zeros_like(g), torch.zeros_like(g)))
        m.mul_(self.b1).add_(g, alpha=1-self.b1); v.mul_(self.b2).addcmul_(g, g, value=1-self.b2)
        return (m/(1-self.b1**t)) / ((v/(1-self.b2**t)).sqrt() + self.eps)
    def batch(self, seqs, pad):
        L = max(map(len, seqs)); x = torch.full((len(seqs), L-1), pad); y = torch.full((len(seqs), L-1), -100)
        for i, s in enumerate(seqs):
            x[i, :len(s)-1] = torch.tensor(s[:-1]); y[i, :len(s)-1] = torch.tensor(s[1:]); y[i, :2] = -100
        x, y = x.to(self.device), y.to(self.device); st = {}; losses = []
        for t in range(1, a.steps+1):
            for _, m in self.target_projs: m.weight.grad = None
            lg = rot.forward_logits(self.model, x)
            loss = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), y.reshape(-1), ignore_index=-100)
            losses.append(loss.item())
            if losses[-1] <= a.stop: break
            loss.backward()
            with torch.no_grad():
                for li, m in self.target_projs:
                    g = m.weight.grad.float()
                    if self.lora:
                        gA, gB = self.Bm[li].T @ g, g @ self.A[li].T
                        self.A[li] -= self.lr*self.adam(st, (li, 0), gA, t); self.Bm[li] -= self.lr*self.adam(st, (li, 1), gB, t)
                        self.dW[li] = self.Bm[li] @ self.A[li]
                    else:
                        self.dW[li].add_(self.project_matrix(self.adam(st, li, self.project_matrix(g, li), t), li), alpha=-self.lr)
                    m.weight.data.copy_((self.W0[li] + self.dW[li]).to(m.weight.dtype))
        if self.keylock: self.grow(seqs, a.grow, pad)
        return losses

ARMS = {}
for lr in (1e-4, 3.5e-4):
    ARMS[f"recall+rest_lr{lr:g}"] = dict(bands="found", keylock=True, lr=lr)               # the repo's headline method
    ARMS[f"recall_only_lr{lr:g}"] = dict(bands="found", keylock=True, lr=lr, recall_only=True)
    ARMS[f"random_bands_lr{lr:g}"] = dict(bands="random", keylock=True, lr=lr)
    ARMS[f"keylock_only_lr{lr:g}"] = dict(bands=None, keylock=True, lr=lr)
    ARMS[f"bands_only_lr{lr:g}"] = dict(bands="found", keylock=False, lr=lr)
    ARMS[f"plain_lr{lr:g}"] = dict(bands=None, keylock=False, lr=lr)
for lr in (5e-4, 2e-3, 5e-3): ARMS[f"lora16_lr{lr:g}"] = dict(bands=None, keylock=False, lr=lr, lora=16)

def main(tok, model, dev, B):
    pad = int(tok.pad_token_id or tok.eos_token_id or 0); caps = sw.CAPS_5
    E = lambda t: list(tok.encode(t, add_special_tokens=False))
    probe = {n: rot.encode_probes(tok, sw.normalize_thinking_prompts(P), caps) for n, P in (("test", sw.PROBES_TEST), ("ood", sw.PROBES_OOD))}
    facts = [[(E(p), E(r), E(w)) for _, p, r, w in b] for b in FACTS]
    other = [(E(p.replace("Alex Rivera", OTHER)), E(r), E(w)) for b in FACTS for _, p, r, w in b if "Alex Rivera" in p]
    mean = lambda v: sum(v)/len(v)
    @torch.no_grad()
    def lps(texts): return [F.log_softmax(rot.forward_logits(model, torch.tensor([E(t)]).to(dev))[0].float().cpu(), -1) for t in texts]
    ref = {n: lps(T) for n, T in (("neutral", NEUTRAL), ("clinical", CLINICAL))}
    def evaluate():
        o = {}; fs = [score(model, b, dev, pad) for b in facts]; al = sum(fs, [])
        o["facts_choice"] = 100*mean([r > w for r, w, _ in al]); o["facts_exact"] = 100*mean([e for *_, e in al]); o["facts_nll"] = -mean([r for r, *_ in al])
        o["exact_by_batch"] = [100*mean([e for *_, e in b]) for b in fs]
        ot = score(model, other, dev, pad); o["other_person_exact"] = 100*mean([e for *_, e in ot]); o["other_person_choice"] = 100*mean([r > w for r, w, _ in ot])
        for n, e in probe.items():
            s = {c: score(model, e[c], dev, pad) for c in caps}
            o[n+"_acc"] = {c: 100*mean([r > w for r, w, _ in s[c]]) for c in caps}; o[n+"_margin"] = {c: mean([r-w for r, w, _ in s[c]]) for c in caps}
            o[n+"_acc_mean"] = mean(list(o[n+"_acc"].values())); o[n+"_nll"] = mean([-r for c in caps for r, *_ in s[c]])
        for n, T in (("neutral", NEUTRAL), ("clinical", CLINICAL)):
            q = lps(T); o[n+"_kl"] = mean([(p.exp()*(p-z)).sum(-1).mean().item() for p, z in zip(ref[n], q)])
            o[n+"_dnll"] = mean([(p[:-1].gather(1, i) - z[:-1].gather(1, i)).mean().item() for p, z, i in ((p, z, torch.tensor(E(t))[1:, None]) for p, z, t in zip(ref[n], q, T))])
        return o
    try: res = json.load(open(a.out))
    except FileNotFoundError: res = dict(model=a.model, args=vars(a), n_other=len(other), runs={})
    if "base" not in res["runs"]: res["runs"]["base"] = evaluate()
    def show(n):
        r = res["runs"][n]; print(f"{n:24s} exact {r['facts_exact']:5.1f} choice {r['facts_choice']:5.1f} nll {r['facts_nll']:.2f} | other-person exact {r['other_person_exact']:4.1f} | probes test {r['test_acc_mean']:5.1f} ood {r['ood_acc_mean']:5.1f} | KL neutral {r['neutral_kl']:.4f} clinical {r['clinical_kl']:.4f} | steps {r.get('steps')} loss {r.get('last_loss')} | {r.get('sec', 0):.0f}s", flush=True)
    show("base")
    for name in (a.arms.split(",") if a.arms else ARMS):
        if name in res["runs"]: show(name); continue
        t0 = time.time(); w = Writer(model, B, **ARMS[name])
        if w.keylock: w.calibrate_u_base([E(t) for t in sw.CALIB_TEXTS], rank=a.u_rank, pad_id=pad)
        losses = [w.batch([E(f[0]) for f in b], pad) for b in FACTS]
        r = evaluate(); r["losses"] = losses; r["steps"] = [len(l) for l in losses]; r["last_loss"] = [round(l[-1], 2) for l in losses]
        tot = pr = st = sp = 0.
        for li, m in w.target_projs:   # intended change vs what bf16 rounding really stored
            real = m.weight.data.float() - w.W0[li]
            tot += w.dW[li].pow(2).sum().item(); pr += (w.found.T @ w.dW[li]).pow(2).sum().item(); st += real.pow(2).sum().item(); sp += (w.found.T @ real).pow(2).sum().item()
        r["change_norm"], r["in_bands_intended"], r["stored_norm"], r["in_bands_stored"] = (z**.5 for z in (tot, pr, st, sp))
        r["sec"] = time.time() - t0; res["runs"][name] = r; json.dump(res, open(a.out, "w")); show(name)
        w.reset_weights(); w.__dict__.clear(); del w
        if dev.type == "mps": torch.mps.empty_cache()
    chk = evaluate(); print("restored base ok:", abs(chk["facts_nll"] - res["runs"]["base"]["facts_nll"]) < 1e-3)

if __name__ == "__main__": main(*load(), torch.load(a.basis))
