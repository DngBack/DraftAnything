"""Figures for the paper from saved results."""
import json, glob, re, collections, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/home/bachdx2/DraftAnything/cl-fastweight/results"
OUT = "/home/bachdx2/DraftAnything/cl-fastweight/paper/figs"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
C = ["#2a6fdb", "#e07a1f", "#3a9e5c", "#b8406a", "#7a5cc4", "#777777"]


def fig_snr():
    d = json.load(open(f"{R}/theory_sim.json"))
    fig, ax = plt.subplots(1, 1, figsize=(3.4, 2.4))
    for i, r in enumerate(d["res"]):
        m = np.array(r["m"]); a = np.array(r["a_sim"]); n = np.array(r["n_sim"])
        o = np.argsort(m); m, a, n = m[o], a[o], n[o]
        sel = m <= 300
        if r["rule"] == "linear":
            lab = "linear attn"
            ax.plot(m[sel], (a ** 2 / n)[sel], color=C[5], lw=1, label=lab)
            continue
        lab = rf"$\beta$={r['beta']}, $\alpha$={r['alpha']}"
        th = (np.array(r["a_th"]) ** 2 / np.array(r["n_th"]))[o]
        ax.plot(m[sel][::12], (a ** 2 / n)[sel][::12], "o", ms=2.5, color=C[i])
        ax.plot(m[sel][1:], th[sel][1:], "-", lw=1, color=C[i], label=lab)
    ax.set_yscale("log"); ax.set_ylim(1e-3, 30)
    ax.set_xlabel("lag $m$ (writes)"); ax.set_ylabel("SNR")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/snr_law.pdf"); fig.savefig(f"{OUT}/snr_law.png", dpi=110); plt.close(fig)


def fig_segment():
    d = json.load(open(f"{R}/segment_theory.json"))
    co = [r for r in d if r["exp"] == "coupled"]
    lam = np.linspace(0, 1, 101)
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.4))
    ax = axs[0]
    ax.plot(lam, lam + lam ** 2 - 2 * lam ** 3, color=C[0], label=r"theory $F_\infty=\lambda+\lambda^2-2\lambda^3$")
    ax.plot([r["lam"] for r in co], [r["sim"]["l1_after"] for r in co], "o", color=C[1], ms=4, label="simulation")
    ax.axvline((1 + 7 ** 0.5) / 6, ls=":", color="k", lw=0.8)
    ax.set_xlabel(r"segment similarity $\lambda$ ($c^2=\rho=\lambda$)"); ax.set_ylabel("forgetting of segment 1")
    ax.legend(fontsize=6, frameon=False)
    ax = axs[1]
    gr = [r for r in d if r["exp"] == "grid" and r["beta"] == 1.0]
    for i, a in enumerate([1.0, 0.99, 0.97]):
        rs = sorted([r for r in gr if r["alpha"] == a], key=lambda r: r["L2"])
        ax.plot([r["th_mom"][1] for r in rs], [r["th_mom"][0] for r in rs], "-o", ms=3, color=C[i],
                label=rf"$\alpha$={a}")
        for r in rs:
            ax.annotate(f"L2={r['L2']}", (r["th_mom"][1], r["th_mom"][0]), fontsize=5)
    ax.set_xlabel("loss on new segment (plasticity)"); ax.set_ylabel("loss on old segment (forgetting)")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/segment.pdf"); fig.savefig(f"{OUT}/segment.png", dpi=110); plt.close(fig)


MODELS = [("probe_gdn13b_v2.json", "Gated DeltaNet 1.3B"), ("probe_deltanet13b.json", "DeltaNet 1.3B"),
          ("probe_transformer13b.json", "Transformer 1.3B"), ("probe_qwen35_08b.json", "Qwen3.5-0.8B"),
          ("probe_qwen35_2b.json", "Qwen3.5-2B")]


def probe_em(path):
    g = collections.defaultdict(list)
    for r in json.load(open(path))["rows"]:
        g[(r["type"], r["L"])].append(r["em"])
    return {k: float(np.mean(v)) for k, v in g.items()}


def fig_probe():
    em = probe_em(f"{R}/probe_gdn13b_v2.json")
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.4), sharey=True)
    names = {"repeat": "repeated sentence", "randwords": "random words", "wiki": "Wikipedia", "kv": "same-template facts"}
    ax = axs[0]
    for i, t in enumerate(["repeat", "randwords", "wiki", "kv"]):
        Ls = sorted(L for (tt, L) in em if tt == t)
        ax.plot([max(L, 32) for L in Ls], [em[(t, L)] for L in Ls], "-o", ms=3, color=C[i], label=names[t])
    ax.set_xscale("log", base=2); ax.set_xlabel("distractor length (tokens)"); ax.set_ylabel("recall of oldest fact (EM)")
    ax.set_title("Gated DeltaNet 1.3B", fontsize=8); ax.legend(fontsize=6, frameon=False)
    ax = axs[1]
    for i, (f, nm) in enumerate(MODELS):
        if not os.path.exists(f"{R}/{f}"):
            continue
        e = probe_em(f"{R}/{f}")
        for t, ls in (("wiki", "--"), ("kv", "-")):
            Ls = sorted(L for (tt, L) in e if tt == t)
            ax.plot([max(L, 32) for L in Ls], [e[(t, L)] for L in Ls], ls, marker="o", ms=2.5, color=C[i],
                    label=nm if t == "kv" else None)
    ax.set_xscale("log", base=2); ax.set_xlabel("distractor length (tokens)")
    ax.set_title("same-template facts (solid), Wikipedia (dashed)", fontsize=8); ax.legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/probe.pdf"); fig.savefig(f"{OUT}/probe.png", dpi=110); plt.close(fig)
    for f, nm in MODELS:  # summary for the text
        if os.path.exists(f"{R}/{f}"):
            e = probe_em(f"{R}/{f}")
            print(nm, {t: {L: round(e[(t, L)], 2) for (tt, L) in sorted(e) if tt == t} for t in ("repeat", "randwords", "wiki", "kv")})


def fig_span():
    files = glob.glob(f"{R}/span/S1_*.json") + glob.glob(f"{R}/span2/S1_*.json")
    acc = collections.defaultdict(list)
    for f in files:
        dd = json.load(open(f)); m = re.search(r"S1_(\w+?)_hd(\d+)_s(\d)", f)
        if dd["log"][-1][1] > 4.0:   # diverged run
            continue
        acc[(m.group(1), int(m.group(2)))].append(np.mean(dd["eval"]["512"]))
    fig, ax = plt.subplots(1, 1, figsize=(3.4, 2.4))
    for i, k in enumerate(["deltanet", "gdn"]):
        hds = sorted(h for (kk, h) in acc if kk == k)
        mu = [np.mean(acc[(k, h)]) for h in hds]; sd = [np.std(acc[(k, h)]) for h in hds]
        ax.errorbar(hds, mu, yerr=sd, fmt="-o", ms=3, capsize=2, color=C[i], label={"deltanet": "DeltaNet", "gdn": "Gated DeltaNet"}[k])
    ax.set_xscale("log", base=2); ax.set_xlabel("key dimension $d_k$"); ax.set_ylabel("recall acc. (512 pairs)")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/span.pdf"); fig.savefig(f"{OUT}/span.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    for f in (fig_snr, fig_segment, fig_probe, fig_span):
        try:
            f(); print("ok", f.__name__)
        except Exception as e:
            print("FAIL", f.__name__, e)
