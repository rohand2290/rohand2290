#!/usr/bin/env python3
"""Spectral code graph for a GitHub profile README: the data and the maths.

Builds a weighted bipartite graph of a user's public repositories and the
languages they are written in, clusters it with regularized spectral
clustering, and lays it out in 3D (spectral embedding as the seed of a force
simulation, rotated onto its principal axes). Everything visual (the animated
README image, its still version and the interactive page) is drawn from the
JSON this writes by the gh-render renderer (Rust + wgpu).

The layout is computed from coarsened inputs, so ordinary pushes (which shift
byte counts a little) leave the JSON unchanged and the workflow skips the
re-render. Only numpy and the standard library are used.

Which repos are featured, merged, pulled in from other owners or hidden is set
in .github/code-graph.json, passed with --config; without one, the largest
repos are featured. The JSON format must match what gh-render reads (see
GRAPH_FORMAT).

usage: codegraph.py USER OUT.json [--config FILE] [--cache FILE]
"""

import argparse
import json
import math
import os
import sys
import urllib.error
import urllib.request

import numpy as np

API = "https://api.github.com"
MIN_SHARE = 0.05          # drop languages under 5% of a repo's bytes
REG_TAU = 1.0             # regularization strength (Amini et al. 2013, Qin & Rohe 2013)
K_RANGE = range(2, 6)     # candidate cluster counts for the eigengap heuristic
SEED = 7
GRAPH_FORMAT = 1        # the JSON format; must match GRAPH_FORMAT in src/scene.rs

THEMES = {
    "dark": {
        "bg": "#0d1117", "fg": "#e6edf3", "muted": "#8b949e", "faint": "#30363d", "edge": "#8b949e",
        "palette": ["#58a6ff", "#3fb950", "#f0883e", "#bc8cff", "#ff7b72",
                    "#d29922", "#39c5cf", "#f778ba", "#a5d6ff", "#7ee787"],
        "solo": "#6e7681",
    },
    "light": {
        "bg": "#ffffff", "fg": "#1f2328", "muted": "#59636e", "faint": "#d1d9e0", "edge": "#59636e",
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


def repo_entry(full, r):
    if r.get("private") or r.get("visibility", "public") != "public":
        return None  # never publish anything about a private repo
    try:
        langs = gh(f"/repos/{full}/languages")
    except urllib.error.HTTPError as err:
        print(f"skipping {full}: HTTP {err.code} on languages", file=sys.stderr)
        return None
    if langs:
        return {"name": full, "full": full, "created": r["created_at"], "pushed": r["pushed_at"], "langs": langs}


def fetch(user, cfg):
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
        e = repo_entry(r["full_name"], r)
        if e:
            e["name"] = r["name"]
            out.append(e)
    for full in cfg.get("extra", []) + [m for ms in cfg.get("merge", {}).values() for m in ms]:
        try:
            meta = gh(f"/repos/{full}")
        except urllib.error.HTTPError as err:
            print(f"skipping {full}: HTTP {err.code}", file=sys.stderr)
            continue
        e = repo_entry(full, meta)
        if e:
            out.append(e)
    return out


def curate(repos, cfg, user):
    """Apply codegraph.json: merge groups into one node, drop hidden repos, mark featured."""
    hide = {h.lower() for h in cfg.get("hide", [])}
    by_name = {r["name"]: r for r in repos}
    merged_away = set()
    out = []
    for name, members in cfg.get("merge", {}).items():
        parts = [by_name[m] for m in members if m in by_name]
        if not parts:
            continue
        langs = {}
        for p in parts:
            for l, b in p["langs"].items():
                langs[l] = langs.get(l, 0) + b
        owners = {p["name"].split("/")[0] for p in parts if "/" in p["name"]}
        url = ("https://github.com/" + owners.pop()) if len(owners) == 1 else None
        out.append({"name": name, "created": min(p["created"] for p in parts),
                    "pushed": max(p["pushed"] for p in parts), "langs": langs, "url": url})
        merged_away.update(members)
    out += [r for r in repos if r["name"] not in merged_away and r["name"].lower() not in hide]
    featured = cfg.get("featured")
    if featured is None:
        # no choice made: feature the repos with the most code
        size = lambda r: sum(r["langs"].values())
        top = sorted(out, key=size, reverse=True)[:cfg.get("auto_feature", 10)]
        featured = {r["name"]: r["name"].split("/")[-1] for r in top}
    for r in out:
        r["label"] = featured.get(r["name"])
        if not r.get("url"):
            full = r.get("full") or (r["name"] if "/" in r["name"] else f"{user}/{r['name']}")
            r["url"] = "https://github.com/" + full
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


def force_layout(A, init, rng, mass=None, iters=700):
    """Fruchterman-Reingold from a given start (here: the spectral embedding).

    mass scales how hard a node pushes others away, so featured nodes get room for labels.
    """
    n = len(A)
    m = np.ones(n) if mass is None else mass
    pos = (init - init.mean(0)) / (init.std(0) + 1e-9)
    pos = pos + rng.normal(scale=0.05, size=pos.shape)
    k = 3.2 / math.sqrt(n)
    t = 0.4
    for it in range(iters):
        delta = pos[:, None] - pos[None]
        dist = np.sqrt((delta ** 2).sum(-1)) + 1e-6
        rep = (k * k * m[:, None] * m[None, :] / dist ** 2)[:, :, None] * delta
        att = -(A * dist / k)[:, :, None] * delta
        disp = (rep + 1.5 * att).sum(1) - 0.04 * pos
        length = np.sqrt((disp ** 2).sum(1)) + 1e-9
        pos += disp / length[:, None] * np.minimum(length, t)[:, None]
        t = 0.4 * (1 - it / iters) + 0.002
    return pos


def layout_3d(A, repos, n_r, comps):
    """3D positions for every node, scaled into the unit ball.

    The giant component: regularized spectral embedding (eigenvectors 2..4) as the seed of a
    force layout, rotated so x is its longest principal axis (render3d spins the graph about
    it). Every other component is laid out on its own and set around that axis like a
    satellite, spread along it, so none of them crowds the main graph.

    Computed from weights rounded to 0.05, so small changes in byte counts don't move it.
    """
    Aq = np.round(A * 20) / 20
    rng = np.random.default_rng(SEED + 1)
    mass = np.array([2.2 if i < n_r and repos[i]["label"] else 1.0 for i in range(len(A))])
    pos = np.zeros((len(A), 3))

    g = comps[0]
    sub = Aq[np.ix_(g, g)]
    _, vecs, Dm = spectral(sub)
    p = force_layout(sub, Dm[:, None] * vecs[:, 1:4], rng, mass[g], iters=900)
    p -= p.mean(0)
    _, axes = np.linalg.eigh(np.cov(p.T))
    axes = axes[:, ::-1] * np.sign(axes[np.abs(axes).argmax(0), range(3)])[::-1]
    p = p @ axes
    pos[g] = p / np.sqrt((p ** 2).sum(1)).max()

    others = comps[1:]
    for j, c in enumerate(others):
        local = np.zeros((len(c), 3))
        if len(c) > 1:
            local = force_layout(Aq[np.ix_(c, c)], rng.normal(size=(len(c), 3)), rng, mass[c], iters=300)
            local -= local.mean(0)
            local *= 0.17 / (np.sqrt((local ** 2).sum(1)).max() + 1e-9)
        ang = 2 * math.pi * j * 0.381966  # golden-angle steps around the axis
        x = -0.8 + 1.6 * (j + 0.5) / len(others)
        pos[c] = np.array([x, 0.95 * math.cos(ang), 0.95 * math.sin(ang)]) + local
    return pos / np.sqrt((pos ** 2).sum(1)).max()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("user")
    ap.add_argument("out", help="where to write the graph JSON for render3d")
    ap.add_argument("--config", help="featured / merge / extra / hide settings (JSON)")
    ap.add_argument("--cache", help="read/write fetched data here (for local runs)")
    args = ap.parse_args()

    cfg = json.load(open(args.config)) if args.config else {}
    if args.cache and os.path.exists(args.cache):
        repos = json.load(open(args.cache))
    else:
        repos = fetch(args.user, cfg)
        if args.cache:
            json.dump(repos, open(args.cache, "w"), indent=1)
    repos = curate(repos, cfg, args.user)
    if len(repos) < 5:
        sys.exit("not enough repositories with language data")

    rng = np.random.default_rng(SEED)
    A, langs, edges, lang_bytes = build_graph(repos)
    n_r, n = len(repos), len(A)
    comps = components(A)

    # spectral clustering on the giant component
    g = comps[0]
    vals, vecs, _ = spectral(A[np.ix_(g, g)])
    k = eigengap_k(vals)
    U = vecs[:, :k]
    U = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-12)
    labels = np.full(n, -1)
    labels[g] = kmeans(U, k, rng)
    # every other component with 2+ repos is its own group; single repos are one-offs (-1)
    n_groups = k
    for c in comps[1:]:
        if sum(i < n_r for i in c) >= 2:
            labels[c] = n_groups
            n_groups += 1

    # groups, named by their two languages with the most code; spectral clusters by size, then the rest
    groups = []
    for c in range(n_groups):
        members = [i for i in range(n_r) if labels[i] == c]
        weight = {}
        for i in members:
            for l, s in repos[i]["share"].items():
                weight[l] = weight.get(l, 0) + s * repos[i]["bytes"]
        top = sorted(weight, key=weight.get, reverse=True)[:2]
        groups.append({"id": c, "name": " · ".join(top), "repos": len(members), "spectral": c < k,
                       "featured": [repos[i]["label"] for i in members if repos[i]["label"]]})
    groups.sort(key=lambda grp: (not grp["spectral"], -grp["repos"], grp["id"]))

    def repo_r(r):
        if r["label"]:
            return min(11, 6 + 0.5 * math.log2(1 + r["bytes"] / 20000))
        return min(4.5, 2.2 + 0.3 * math.log2(1 + r["bytes"] / 5000))
    radius = [repo_r(r) for r in repos] + [min(12, 5 + 0.5 * math.log2(1 + lang_bytes[l] / 20000)) for l in langs]
    first = {}
    for r in repos:
        for l in r["share"]:
            first.setdefault(l, r["created"][:10])

    pos = layout_3d(A, repos, n_r, comps)
    nodes = []
    for i in range(n):
        node = {"p": [round(float(v), 4) for v in pos[i]], "r": round(radius[i] * 2) / 2, "group": int(labels[i])}
        if i < n_r:
            r = repos[i]
            node.update(kind="featured" if r["label"] else "repo", name=r["label"] or r["name"].split("/")[-1],
                        url=r["url"], created=r["created"][:10],
                        langs=sorted(r["share"], key=r["share"].get, reverse=True))
        else:
            node.update(kind="lang", name=langs[i - n_r], created=first[langs[i - n_r]])
        nodes.append(node)
    out = {
        "format": GRAPH_FORMAT,
        "user": args.user,
        "meta": {"repos": n_r, "languages": len(langs), "featured": sum(1 for r in repos if r["label"]),
                 "k": int(k), "eigengap": round(float(vals[k] - vals[k - 1]), 3),
                 "one_offs": int(sum(1 for i in range(n_r) if labels[i] == -1))},
        "themes": THEMES,
        "groups": groups,
        "nodes": nodes,
        "edges": [{"a": int(i), "b": int(j), "w": round(float(w) * 20) / 20} for i, j, w in edges],
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(f"{n_r} repos, {len(langs)} languages, {len(comps)} components, k={k}, groups={n_groups}")


if __name__ == "__main__":
    main()
