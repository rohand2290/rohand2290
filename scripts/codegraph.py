#!/usr/bin/env python3
"""Spectral code graph for a GitHub profile README.

Builds a weighted bipartite graph of a user's public repositories and the
languages they are written in, clusters it with regularized spectral
clustering, lays it out with a spectrally seeded force simulation, and writes
animated SVGs (dark and light) in which the graph grows in the order the
repositories were created.

Only numpy and the standard library are used, so it runs on a stock Actions
runner. The output depends only on the fetched data, so the workflow commits
only when the repositories actually change.

usage: codegraph.py USER OUTDIR [--cache FILE]
"""

import argparse
import json
import math
import os
import sys
import urllib.request
from datetime import datetime
from html import escape

import numpy as np

API = "https://api.github.com"
MIN_SHARE = 0.03          # drop languages under 3% of a repo's bytes
REG_TAU = 1.0             # regularization strength (Amini et al. 2013, Qin & Rohe 2013)
K_RANGE = range(2, 6)     # candidate cluster counts for the eigengap heuristic
SEED = 7

W, H = 1000, 700          # canvas
PLOT = (40, 70, 960, 580)  # x0, y0, x1, y1 of the graph area
MAIN = (50, 95, 600, 560)  # where the largest connected component goes
SIDE = (680, 95, 960, 560) # where the smaller components are packed
GROW_S = 9.0              # seconds the growth animation takes
FONT = "ui-monospace,SFMono-Regular,Menlo,Consolas,monospace"
CHAR_W = 0.6              # monospace advance as a fraction of font size

THEMES = {
    "dark": {
        "fg": "#e6edf3", "muted": "#8b949e", "faint": "#30363d", "edge": "#8b949e",
        "palette": ["#58a6ff", "#3fb950", "#f0883e", "#bc8cff", "#ff7b72",
                    "#d29922", "#39c5cf", "#f778ba", "#a5d6ff", "#7ee787"],
        "solo": "#6e7681",
    },
    "light": {
        "fg": "#1f2328", "muted": "#59636e", "faint": "#d1d9e0", "edge": "#59636e",
        "palette": ["#0969da", "#1a7f37", "#bc4c00", "#8250df", "#cf222e",
                    "#9a6700", "#1b7c83", "#bf3989", "#0550ae", "#116329"],
        "solo": "#818b98",
    },
}


# ---------------------------------------------------------------- data

def gh(path):
    req = urllib.request.Request(API + path, headers={
        "Accept": "application/vnd.github+json",
        "User-Agent": "codegraph",
        **({"Authorization": "Bearer " + os.environ["GITHUB_TOKEN"]}
           if os.environ.get("GITHUB_TOKEN") else {}),
    })
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def fetch(user):
    repos, page = [], 1
    while True:
        batch = gh(f"/users/{user}/repos?type=owner&per_page=100&page={page}")
        repos += batch
        if len(batch) < 100:
            break
        page += 1
    out = []
    for r in repos:
        if r["fork"] or r["name"].lower() == user.lower():
            continue
        langs = gh(f"/repos/{user}/{r['name']}/languages")
        if langs:
            out.append({"name": r["name"], "created": r["created_at"],
                        "pushed": r["pushed_at"], "langs": langs})
    out.sort(key=lambda r: (r["created"], r["name"]))
    return out


# ---------------------------------------------------------------- graph

def build_graph(repos):
    edges = []
    for r in repos:
        total = sum(r["langs"].values())
        kept = {l: b / total for l, b in r["langs"].items() if b / total >= MIN_SHARE}
        s = sum(kept.values())
        r["share"] = {l: v / s for l, v in kept.items()}
        r["bytes"] = total
    langs = sorted({l for r in repos for l in r["share"]})
    n_r = len(repos)
    idx = {l: n_r + i for i, l in enumerate(langs)}
    n = n_r + len(langs)
    A = np.zeros((n, n))
    for i, r in enumerate(repos):
        for l, w in r["share"].items():
            A[i, idx[l]] = A[idx[l], i] = w
            edges.append((i, idx[l], w))
    lang_bytes = {l: sum(r["langs"].get(l, 0) for r in repos if l in r["share"]) for l in langs}
    return A, langs, edges, lang_bytes


def spectral(A):
    """Regularized normalized Laplacian eigendecomposition.

    Adding tau/n to every entry of A (Amini et al.) keeps small disconnected
    components (a lone Zig repo, say) from each claiming a zero eigenvalue.
    """
    n = len(A)
    deg = A.sum(1)
    tau = REG_TAU * deg.mean() / n
    Ar = A + tau
    d = Ar.sum(1)
    Dm = 1 / np.sqrt(d)
    L = np.eye(n) - Dm[:, None] * Ar * Dm[None, :]
    vals, vecs = np.linalg.eigh(L)
    # eigenvectors are only defined up to sign; fix it so the picture is stable across runs
    flip = np.sign(vecs[np.abs(vecs).argmax(0), np.arange(n)])
    return vals, vecs * flip, Dm


def eigengap_k(vals):
    gaps = {k: vals[k] - vals[k - 1] for k in K_RANGE if k < len(vals)}
    return max(gaps, key=gaps.get)


def kmeans(X, k, rng, restarts=25, iters=100):
    best, best_inertia = None, np.inf
    for _ in range(restarts):
        C = [X[rng.integers(len(X))]]
        for _ in range(1, k):  # k-means++ seeding
            d2 = np.min(((X[:, None] - np.array(C)[None]) ** 2).sum(-1), 1)
            C.append(X[rng.choice(len(X), p=d2 / d2.sum())])
        C = np.array(C)
        for _ in range(iters):
            lab = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
            newC = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
            if np.allclose(newC, C):
                break
            C = newC
        inertia = ((X - C[lab]) ** 2).sum()
        if inertia < best_inertia:
            best, best_inertia = lab, inertia
    return best


def components(A):
    n, seen, comps = len(A), set(), []
    for s0 in range(n):
        if s0 in seen:
            continue
        stack, comp = [s0], []
        seen.add(s0)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in np.nonzero(A[u])[0]:
                if v not in seen:
                    seen.add(int(v))
                    stack.append(int(v))
        comps.append(sorted(comp))
    return sorted(comps, key=lambda c: (-len(c), c))


def force_layout(A, init, rng, iters=700):
    """Fruchterman-Reingold from a given start (here: the spectral embedding)."""
    n = len(A)
    pos = (init - init.mean(0)) / (init.std(0) + 1e-9)
    pos = pos + rng.normal(scale=0.05, size=pos.shape)
    k = 3.2 / math.sqrt(n)
    t = 0.4
    for it in range(iters):
        delta = pos[:, None] - pos[None]
        dist = np.sqrt((delta ** 2).sum(-1)) + 1e-6
        rep = (k * k / dist ** 2)[:, :, None] * delta
        att = -(A * dist / k)[:, :, None] * delta
        disp = (rep + 1.5 * att).sum(1) - 0.04 * pos
        length = np.sqrt((disp ** 2).sum(1)) + 1e-9
        pos += disp / length[:, None] * np.minimum(length, t)[:, None]
        t = 0.4 * (1 - it / iters) + 0.002
    return pos


def into_box(pos, box, pad=0):
    x0, y0, x1, y1 = box
    lo, hi = pos.min(0), pos.max(0)
    span = np.where(hi - lo < 1e-9, 1, hi - lo)
    out = (pos - lo) / span
    out[:, 0] = np.where(hi[0] - lo[0] < 1e-9, 0.5, out[:, 0])
    out[:, 1] = np.where(hi[1] - lo[1] < 1e-9, 0.5, out[:, 1])
    return np.c_[x0 + pad + out[:, 0] * (x1 - x0 - 2 * pad), y0 + pad + out[:, 1] * (y1 - y0 - 2 * pad)]


def small_layout(comp, n_r):
    """Language squares in a row, their repos fanned out underneath."""
    langs = [i for i in comp if i >= n_r]
    repos = [i for i in comp if i < n_r]
    pos = {}
    for j, l in enumerate(langs):
        pos[l] = (j - (len(langs) - 1) / 2, 0.0)
    for j, r in enumerate(repos):
        pos[r] = ((j - (len(repos) - 1) / 2) * 0.9, 1.0)
    return np.array([pos[i] for i in comp])


def place_labels(P, R, texts, sizes, fixed):
    """Greedy label placement: try 8 anchors, keep the least-overlapping."""
    boxes = [(P[i, 0] - R[i], P[i, 1] - R[i], P[i, 0] + R[i], P[i, 1] + R[i]) for i in range(len(P))]
    placed = {}

    def overlap(b, others):
        return sum(max(0, min(b[2], o[2]) - max(b[0], o[0])) * max(0, min(b[3], o[3]) - max(b[1], o[1]))
                   for o in others)

    order = fixed + [i for i in range(len(P)) if i not in fixed and texts[i]]
    used = []
    x0, y0, x1, y1 = 0, PLOT[1] - 10, W, PLOT[3] + 10
    for i in order:
        fs, w = sizes[i], len(texts[i]) * sizes[i] * CHAR_W
        h = fs * 1.1
        x, y, r = P[i, 0], P[i, 1], R[i] + 3
        cands = []
        for d in (0, 6, 13):
            rr = r + d
            cands += [(x + rr, y + h * 0.35, "start"), (x - rr, y + h * 0.35, "end"),
                      (x, y - rr - 2, "middle"), (x, y + rr + h * 0.8, "middle"),
                      (x + rr * .8, y - rr * .8, "start"), (x - rr * .8, y - rr * .8, "end"),
                      (x + rr * .8, y + rr + h * .5, "start"), (x - rr * .8, y + rr + h * .5, "end")]
        best = None
        for cx, cy, anchor in cands:
            bx = cx if anchor == "start" else cx - w if anchor == "end" else cx - w / 2
            b = (bx, cy - h * 0.8, bx + w, cy + h * 0.2)
            cost = (overlap(b, used) * 10 + overlap(b, [bb for j, bb in enumerate(boxes) if j != i]) * 3
                    + ((cx - x) ** 2 + (cy - y) ** 2) * 0.05)
            if b[0] < x0 or b[2] > x1 or b[1] < y0 or b[3] > y1:
                cost += 1e6
            if best is None or cost < best[0]:
                best = (cost, cx, cy, anchor, b)
        placed[i] = best[1:4]
        used.append(best[4])
    return placed


def render(theme, repos, langs, edges, lang_bytes, labels, k, n_groups, vals, P, R, placed):
    T = THEMES[theme]
    pal = T["palette"]

    def col(lab):
        return pal[lab % len(pal)] if lab >= 0 else T["solo"]
    n_r = len(repos)
    names = [r["name"] for r in repos] + langs

    # growth timeline: repo i appears at delay[i]; a language appears with its first repo
    delay = [0.6 + GROW_S * i / max(1, n_r - 1) for i in range(n_r)]
    first = {}
    for i, r in enumerate(repos):
        for l in r["share"]:
            first.setdefault(l, delay[i])
    delay += [first[l] for l in langs]

    # clusters named by their two heaviest languages
    cnames = []
    for c in range(n_groups):
        weight = {}
        for i, r in enumerate(repos):
            if labels[i] == c:
                for l, s in r["share"].items():
                    weight[l] = weight.get(l, 0) + s
        top = sorted(weight, key=weight.get, reverse=True)[:2]
        cnames.append(" · ".join(top) if top else "—")
    order = sorted(range(k), key=lambda c: -sum(labels[:n_r] == c)) + list(range(k, n_groups))
    solo = int((labels[:n_r] == -1).sum())

    latest = max(r["pushed"] for r in repos)
    asof = datetime.fromisoformat(latest.replace("Z", "+00:00"))
    recent = {i for i, r in enumerate(repos)
              if (asof - datetime.fromisoformat(r["pushed"].replace("Z", "+00:00"))).days <= 60}

    years = [int(r["created"][:4]) for r in repos]
    ystart = {}
    for i, y in enumerate(years):
        ystart.setdefault(y, delay[i])
    ylist = sorted(ystart)

    o = []
    a = o.append
    a(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
      f'font-family="{FONT}" role="img" aria-labelledby="t d">')
    a(f'<title id="t">Spectral code graph of {len(repos)} repositories</title>')
    a(f'<desc id="d">Bipartite graph of repositories and languages, grouped into {k} spectral clusters: '
      + escape("; ".join(cnames[c] for c in order)) + '.</desc>')
    a("""<style>
.n{transform-box:fill-box;transform-origin:center;animation:pop .5s cubic-bezier(.3,1.6,.6,1) both}
.l{animation:fade .6s ease-out both}
.e{animation:draw .7s ease-out backwards}
.y{opacity:0;animation:show .25s linear forwards,hide .25s linear forwards}
.yl{animation:fade .25s linear both}
.p{opacity:0;transform-box:fill-box;transform-origin:center;animation:pulse 2.4s ease-out infinite}
@keyframes pop{from{transform:scale(0);opacity:0}}
@keyframes fade{from{opacity:0}}
@keyframes show{from{opacity:0}to{opacity:1}}
@keyframes hide{to{opacity:0}}
@keyframes draw{from{stroke-dasharray:1;stroke-dashoffset:1}to{stroke-dasharray:1;stroke-dashoffset:0}}
@keyframes pulse{0%{transform:scale(1);opacity:.7}100%{transform:scale(2.6);opacity:0}}
@media (prefers-reduced-motion:reduce){*{animation:none!important}.y{opacity:0}.p{display:none}}
</style>""")

    # header
    a(f'<text x="40" y="34" font-size="15" font-weight="700" fill="{T["fg"]}">~/code-graph</text>')
    a(f'<text x="40" y="54" font-size="11.5" fill="{T["muted"]}">every public repo since {ylist[0]}, '
      f'clustered by the languages it is written in</text>')
    for j, y in enumerate(ylist):
        last = j == len(ylist) - 1
        if last:
            a(f'<text class="yl" style="animation-delay:{ystart[y]:.2f}s" x="960" y="48" text-anchor="end" '
              f'font-size="30" font-weight="700" fill="{T["faint"]}">{y}</text>')
        else:
            a(f'<text class="y" style="animation-delay:{ystart[y]:.2f}s,{ystart[ylist[j + 1]]:.2f}s" '
              f'x="960" y="48" text-anchor="end" font-size="30" font-weight="700" '
              f'fill="{T["faint"]}">{y}</text>')

    # edges
    a('<g fill="none">')
    for i, j, w in sorted(edges, key=lambda e: e[2]):
        c = col(labels[i]) if labels[i] == labels[j] else T["edge"]
        op = 0.18 + 0.5 * w
        a(f'<path class="e" style="animation-delay:{delay[i]:.2f}s" pathLength="1" '
          f'd="M{P[i,0]:.1f} {P[i,1]:.1f}L{P[j,0]:.1f} {P[j,1]:.1f}" stroke="{c}" '
          f'stroke-opacity="{op:.2f}" stroke-width="{0.6 + 1.6 * w:.2f}"/>')
    a('</g>')

    # nodes
    for i in range(len(names)):
        c = col(labels[i])
        x, y, r = P[i, 0], P[i, 1], R[i]
        if i in recent:
            a(f'<circle class="p" style="animation-delay:{GROW_S + 1:.1f}s" cx="{x:.1f}" cy="{y:.1f}" '
              f'r="{r:.1f}" fill="none" stroke="{c}" stroke-width="1.2"/>')
        if i < n_r:
            a(f'<circle class="n" style="animation-delay:{delay[i]:.2f}s" cx="{x:.1f}" cy="{y:.1f}" '
              f'r="{r:.1f}" fill="{c}"><title>{escape(names[i])} ({repos[i]["created"][:4]})</title></circle>')
        else:
            a(f'<rect class="n" style="animation-delay:{delay[i]:.2f}s" x="{x - r:.1f}" y="{y - r:.1f}" '
              f'width="{2 * r:.1f}" height="{2 * r:.1f}" rx="3" fill="{c}" fill-opacity=".18" stroke="{c}" '
              f'stroke-width="1.6"><title>{escape(names[i])}</title></rect>')

    # labels
    for i, (lx, ly, anchor) in placed.items():
        is_lang = i >= n_r
        weight = 'font-weight="700" ' if is_lang else ""
        a(f'<text class="l" style="animation-delay:{delay[i] + 0.15:.2f}s" x="{lx:.1f}" y="{ly:.1f}" '
          f'text-anchor="{anchor}" font-size="{12 if is_lang else 9.5}" '
          f'{weight}fill="{T["fg"] if is_lang else T["muted"]}">'
          f'{escape(names[i])}</text>')

    # legend (wraps) + footer
    items = [(col(c), f"{cnames[c]} ({int((labels[:n_r] == c).sum())})") for c in order]
    if solo:
        items.append((T["solo"], f"one-offs ({solo})"))
    ly = PLOT[3] + 18
    a(f'<line x1="40" x2="960" y1="{ly - 14}" y2="{ly - 14}" stroke="{T["faint"]}"/>')
    x, ly = 40, ly + 10
    for color, txt in items:
        wdt = 15 + len(txt) * 11 * CHAR_W + 22
        if x + wdt > 980:
            x, ly = 40, ly + 20
        a(f'<circle cx="{x + 5}" cy="{ly - 4}" r="5" fill="{color}"/>')
        a(f'<text x="{x + 15}" y="{ly}" font-size="11" fill="{T["fg"]}">{escape(txt)}</text>')
        x += wdt
    gap = vals[k] - vals[k - 1]
    fy = ly + 28
    a(f'<text x="40" y="{fy}" font-size="10.5" fill="{T["muted"]}">'
      f'{n_r} repos · {len(langs)} languages · square = language · ring = pushed in the last 60 days · '
      f'edge weight = share of a repo’s bytes</text>')
    a(f'<text x="40" y="{fy + 18}" font-size="10.5" fill="{T["muted"]}">'
      f'largest component: k-means++ on regularized Laplacian eigenvectors, k = {k} by eigengap '
      f'(Δλ = {gap:.3f}) · rebuilt by GitHub Actions</text>')
    a('</svg>')
    return "\n".join(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("user")
    ap.add_argument("outdir")
    ap.add_argument("--cache", help="read/write fetched data here (for local runs)")
    args = ap.parse_args()

    if args.cache and os.path.exists(args.cache):
        repos = json.load(open(args.cache))
    else:
        repos = fetch(args.user)
        if args.cache:
            json.dump(repos, open(args.cache, "w"), indent=1)
    if len(repos) < 5:
        sys.exit("not enough repositories with language data")

    rng = np.random.default_rng(SEED)
    A, langs, edges, lang_bytes = build_graph(repos)
    n_r, n = len(repos), len(A)
    comps = components(A)

    # spectral clustering on the giant component
    g = comps[0]
    vals, vecs, Dm = spectral(A[np.ix_(g, g)])
    k = eigengap_k(vals)
    U = vecs[:, :k]
    U = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-12)
    labels = np.full(n, -1)
    labels[g] = kmeans(U, k, rng)

    # every other component with 2+ repos is its own group; single repos share one
    nxt = k
    for c in comps[1:]:
        if sum(i < n_r for i in c) >= 2:
            labels[c] = nxt
            nxt += 1

    # layout: giant component from its spectral embedding, the rest packed in a grid
    P = np.zeros((n, 2))
    sub = A[np.ix_(g, g)]
    P[g] = into_box(force_layout(sub, Dm[:, None] * vecs[:, 1:3], rng), MAIN, pad=10)
    # multi-repo components get a full row each, single repos share rows two at a time
    big = [c for c in comps[1:] if sum(i < n_r for i in c) >= 2]
    one = [c for c in comps[1:] if sum(i < n_r for i in c) < 2]
    rows = [[c] for c in big] + [one[j:j + 2] for j in range(0, len(one), 2)]
    sw = SIDE[2] - SIDE[0]
    ch = (SIDE[3] - SIDE[1]) / max(1, len(rows))
    for ri, row in enumerate(rows):
        cw = sw / len(row)
        for j, c in enumerate(row):
            cx, cy = SIDE[0] + j * cw, SIDE[1] + ri * ch
            w = min(cw - 40, 75 * (sum(i < n_r for i in c) - 1))
            box = (cx + (cw - w) / 2, cy + ch * 0.25, cx + (cw + w) / 2, cy + ch * 0.68)
            P[c] = into_box(small_layout(c, n_r), box)

    R = np.array([min(11, 2.5 + 0.75 * math.log2(1 + r["bytes"] / 1500)) for r in repos]
                 + [min(13, 5 + 0.6 * math.log2(1 + lang_bytes[l] / 5000)) for l in langs])
    texts = [r["name"] for r in repos] + langs
    sizes = [9.5] * n_r + [12] * len(langs)
    placed = place_labels(P, R, texts, sizes, fixed=list(range(n_r, len(texts))))

    os.makedirs(args.outdir, exist_ok=True)
    for theme in THEMES:
        svg = render(theme, repos, langs, edges, lang_bytes, labels, k, nxt, vals, P, R, placed)
        with open(os.path.join(args.outdir, f"code-graph-{theme}.svg"), "w") as f:
            f.write(svg + "\n")
    print(f"{n_r} repos, {len(langs)} languages, {len(comps)} components, "
          f"giant={len(g)} nodes, k={k}, lambda2={vals[1]:.4f}")


if __name__ == "__main__":
    main()
