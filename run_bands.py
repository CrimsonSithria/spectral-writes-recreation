"""Check the 'flat bands' claim of danveloper/high-mode-spectral-writes on one model.
usage: python run_bands.py --repo <clone> --model Qwen/Qwen3.5-2B-Base --out bands.json --basis basis.pt
Uses the repo's own probes, operators and rotation fit. Linear algebra runs on CPU (Macs lack float64 on GPU).
Adds controls the repo script lacks: PCA bands, random bands, and bands fitted on shuffled capability labels.
"""
import argparse, json, random, sys, time
ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True); ap.add_argument("--model", default="Qwen/Qwen3.5-2B-Base")
ap.add_argument("--out", required=True); ap.add_argument("--basis"); ap.add_argument("--width", type=int, default=96)
ap.add_argument("--controls", type=int, default=3)
ap.add_argument("--dtype", default="bfloat16")
a = ap.parse_args()
sys.path.insert(0, a.repo)
import torch, torch.nn.functional as F
import spectral_writes as sw
from spectral_writes import rotation as rot

def load():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    m = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype)).to(dev).eval()
    return AutoTokenizer.from_pretrained(a.model), m, dev

@torch.no_grad()
def margins(model, items, dev, pad, bs=16):
    """per-probe log P(right) - log P(wrong), same scoring as the repo"""
    seqs = [(p + c, len(p) - 1, len(c)) for p, r, w in items for c in (r, w)]
    s = []
    for i in range(0, len(seqs), bs):
        ch = seqs[i:i+bs]; L = max(len(x[0]) for x in ch)
        inp = torch.full((len(ch), L), pad, dtype=torch.long)
        for j, x in enumerate(ch): inp[j, :len(x[0])] = torch.tensor(x[0])
        lg = rot.forward_logits(model, inp.to(dev))
        for j, (ids, p0, n) in enumerate(ch):
            lp = F.log_softmax(lg[j, p0:p0+n].float().cpu(), -1)
            s.append(lp[torch.arange(n), torch.tensor(ids[p0+1:p0+1+n])].mean().item())
    return [s[i] - s[i+1] for i in range(0, len(s), 2)]

def surgery(model, R, k, splits, base, caps, layers, dev, pad):
    blocks = rot.locate_decoder_layers(model); K = len(caps)
    raw = {n: [] for n in splits}
    for b in range(K):
        U = R[:, b*k:(b+1)*k].to(dev, torch.float32)
        def hook(_m, _i, o):
            h = o[0] if isinstance(o, tuple) else o
            f = h.float(); n = (f - (f @ U) @ U.T).to(h.dtype)
            return (n,) + o[1:] if isinstance(o, tuple) else n
        hs = [blocks[l].register_forward_hook(hook) for l in layers]
        try:
            for n, enc in splits.items(): raw[n].append([margins(model, enc[c], dev, pad) for c in caps])
        finally:
            for h in hs: h.remove()
    out = {}
    for n in splits:
        mean = lambda v: sum(v)/len(v)
        M = [[(mean(base[n][j]) - mean(raw[n][i][j])) / max(.25, abs(mean(base[n][j]))) for j in range(K)] for i in range(K)]
        A = [[100*mean([x > 0 for x in raw[n][i][j]]) for j in range(K)] for i in range(K)]
        on = mean([M[i][i] for i in range(K)]); off = [M[i][j] for i in range(K) for j in range(K) if i != j]
        out[n] = dict(drop=M, acc_after=A, hits=sum(M[i][i] == max(M[i]) for i in range(K)), on=on, off_signed=mean(off),
                      off_clipped=mean([max(0, x) for x in off]), off_abs=mean([abs(x) for x in off]),
                      ratio_clipped=on/max(1e-3, mean([max(0, x) for x in off])),   # the published JSON's definition
                      ratio_abs=on/max(1e-3, mean([abs(x) for x in off])), probe_margins=raw[n])
    return out

def main(tok, model, dev):
    t0 = time.time(); caps = sw.CAPS_5; k = a.width
    for p in model.parameters(): p.requires_grad_(False)
    pad = int(tok.pad_token_id or tok.eos_token_id or 0)
    enc = lambda P: rot.encode_probes(tok, sw.normalize_thinking_prompts(P), caps)
    fit = enc(sw.PROBES_FIT); splits = dict(test=enc(sw.PROBES_TEST), ood=enc(sw.PROBES_OOD))
    base = {n: [margins(model, e[c], dev, pad) for c in caps] for n, e in splits.items()}
    N = len(rot.locate_decoder_layers(model))
    res = dict(model=a.model, caps=caps, width=k, device=str(dev), torch=torch.__version__, base_margins=base, runs={})
    def save(): open(a.out, "w").write(json.dumps(res))
    def fitR(f, layers):
        S = rot.compute_causal_operators(model, f, dev, active_layers=layers, pad_id=pad)
        return rot.fit_rigid_rotation({c: s.cpu() for c, s in S.items()}, caps, band_width=k)
    def go(name, R, layers):
        r = surgery(model, R, k, splits, base, caps, layers, dev, pad); r["layers"] = [layers[0], layers[-1]]
        res["runs"][name] = r; save()
        print(f"[{time.time()-t0:5.0f}s] {name:22s} " + " | ".join(f"{n}: hits {r[n]['hits']}/5 on {r[n]['on']:+.2f} off {r[n]['off_signed']:+.2f} ratio(clip) {r[n]['ratio_clipped']:.2f}" for n in splits), flush=True)
    script_layers = list(range(max(1, N//6), max(2, N-1)))   # released script default
    json_layers = list(range(N//4, N-2)) if N >= 8 else script_layers  # 6..21 on 24 layers, as in the published JSON
    for nm, L in (("rotation_script_layers", script_layers), ("rotation_json_layers", json_layers)):
        r = fitR(fit, L); go(nm, r.R_bands, L)
        res["runs"][nm]["orth_err"] = r.orth_err; save()
        if a.basis: torch.save(dict(R_bands=r.R_bands, P_prot=r.P_prot, P_recall=r.P_recall, caps=caps, layers=L), a.basis.replace(".pt", f"_{nm}.pt"))
    L = json_layers
    # PCA bands: top k*5 directions of residual activity on the FIT prompts
    d = rot.infer_hidden_size(model); C = torch.zeros(d, d, dtype=torch.float64); mu = torch.zeros(d, dtype=torch.float64); n = 0
    blocks = rot.locate_decoder_layers(model); store = []
    hs = [blocks[l].register_forward_hook(lambda _m, _i, o: store.append((o[0] if isinstance(o, tuple) else o)[0, 1:].float().cpu().double())) for l in L]
    with torch.no_grad():
        for c in caps:
            for p, r, w in fit[c]:
                store.clear(); rot.forward_logits(model, torch.tensor([p + r]).to(dev))
                X = torch.cat(store); C += X.T @ X; mu += X.sum(0); n += len(X)
    for h in hs: h.remove()
    cov = C/n - torch.outer(mu/n, mu/n); go("pca", torch.linalg.eigh(cov)[1].flip(1)[:, :5*k].float(), L)
    for s in range(a.controls):
        g = torch.Generator().manual_seed(s); go(f"random_{s}", torch.linalg.qr(torch.randn(d, 5*k, generator=g))[0], L)
    for s in range(a.controls):
        allp = [x for c in caps for x in fit[c]]; random.Random(s).shuffle(allp); m = len(allp)//5
        r = fitR({c: allp[i*m:(i+1)*m] for i, c in enumerate(caps)}, L); go(f"shuffled_labels_{s}", r.R_bands, L)
    res["seconds"] = time.time() - t0; save()

if __name__ == "__main__": main(*load())
