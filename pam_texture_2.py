#!/usr/bin/env python3
"""
Mode-resolved phonon angular momentum (PAM) texture from ShengBTE inputs.

    l_{q,s} = hbar * Im( sum_atoms  e* x e )      (same as hbar e^dagger M e)

ShengBTE computes phonon eigenvectors but does not write them, so this script
rebuilds ShengBTE's own dynamical matrix from CONTROL + the 2nd-order force
constants and diagonalises it on a hexagonal grid in the kz = const plane.

Each directory must hold:  CONTROL  and  FORCE_CONSTANTS_2ND or espresso.ifc2
If BTE.omega and BTE.qpoints are there too, frequencies are checked against them.

    python pam_texture.py AlN_dir GaN_dir --labels AlN GaN --branch 6

Needs numpy and matplotlib only.
"""
import argparse
import itertools
import os
import re

import numpy as np

# natural-abundance masses (amu); used when CONTROL has autoisotopes=.true.
MASS = dict(H=1.00794, Li=6.941, Be=9.01218, B=10.811, C=12.0107, N=14.0067,
            O=15.9994, F=18.9984, Na=22.9898, Mg=24.305, Al=26.98154,
            Si=28.0855, P=30.97376, S=32.065, Cl=35.453, K=39.0983, Ca=40.078,
            Sc=44.95591, Ti=47.867, V=50.9415, Cr=51.9961, Mn=54.93805,
            Fe=55.845, Co=58.9332, Ni=58.6934, Cu=63.546, Zn=65.38, Ga=69.723,
            Ge=72.64, As=74.9216, Se=78.96, Y=88.90585, Zr=91.224, Mo=95.96,
            Cd=112.411, In=114.818, Sn=118.71, Sb=121.76, Te=127.6,
            W=183.84, Pb=207.2, Bi=208.9804)

EV_A2_AMU = 98.22695 ** 2     # eV/(A^2 amu)  -> (rad/ps)^2
NAC_PREF = 1745.91429109      # ShengBTE: (rad/ps)^2 amu nm^3
BOHR = 0.052917721092         # nm
RY_TO_RADPS = 20670.687       # ShengBTE: Ry -> rad/ps
AMU_RY = 1.8218779 * 6.022e-4  # ShengBTE: amu -> Rydberg mass units
SHIFTS = np.array(list(itertools.product(range(-2, 3), repeat=3)))


# ------------------------------------------------------------------ input ---
def read_control(path):
    """Small Fortran-namelist reader, enough for ShengBTE CONTROL files."""
    text = "\n".join(line.split("!")[0] for line in open(path))
    out = {}
    pat = re.compile(r"([A-Za-z_]\w*)\s*(\([^)]*\))?\s*=")
    for block in re.findall(r"&\w+(.*?)(?:&end|^\s*/|\s/\s*$)", text,
                            re.S | re.M | re.I):
        hits = list(pat.finditer(block))
        for h, nxt in zip(hits, hits[1:] + [None]):
            raw = block[h.end(): nxt.start() if nxt else len(block)]
            vals = []
            for tok in re.findall(r"\"[^\"]*\"|'[^']*'|[^\s,]+", raw):
                rep = re.fullmatch(r"(\d+)\*(.+)", tok)
                vals += [rep[2]] * int(rep[1]) if rep else [tok]
            out.setdefault(h[1].lower(), []).append((h[2], vals))

    def num(x):
        return float(x.lower().replace("d", "e"))

    def arr(name, shape, default):
        a = np.array(np.broadcast_to(default, shape), float)
        for idx, vals in out.get(name, []):
            sl = [slice(None)] * len(shape)
            if idx:
                for d, s in enumerate(idx.strip("()").split(",")):
                    s = s.strip()
                    if ":" in s and s != ":":
                        lo, hi = s.split(":")
                        sl[d] = slice(int(lo or 1) - 1, int(hi or shape[d]))
                    elif s != ":":
                        sl[d] = slice(int(s) - 1, int(s))
            v = np.array([num(x) for x in vals])
            sub = a[tuple(sl)]
            flat = sub.flatten(order="F")       # Fortran (column-major) fill
            flat[:len(v)] = v
            a[tuple(sl)] = flat.reshape(sub.shape, order="F")
        return a

    def flag(name, default):
        return out[name][0][1][0].lower().strip(".")[0] == "t" \
            if name in out else default

    nat = int(arr("natoms", (1,), 0)[0])
    nel = int(arr("nelements", (1,), 0)[0])
    c = dict(nat=nat,
             lat=arr("lattvec", (3, 3), 0) * arr("lfactor", (1,), 1)[0],  # nm
             types=arr("types", (nat,), 0).astype(int) - 1,
             pos=arr("positions", (3, nat), 0),
             eps=arr("epsilon", (3, 3), np.eye(3)),
             born=arr("born", (3, 3, nat), 0),
             scell=arr("scell", (3,), 0).astype(int),
             nac=flag("nonanalytic", True), qe=flag("espresso", False))
    if flag("tdep", False):
        raise SystemExit("TDEP force constants are not supported here.")
    elements = [""] * nel
    for idx, vals in out["elements"]:
        start = int(idx.strip("()")) - 1 if idx else 0
        for i, v in enumerate(vals):
            elements[start + i] = v.strip("\"' ")
    if flag("autoisotopes", True):
        missing = [e for e in elements if e not in MASS]
        if missing:
            raise SystemExit(f"Add the mass of {missing} to MASS in the script.")
        m = np.array([MASS[e] for e in elements])
    else:
        m = arr("masses", (nel,), 0)
    c.update(elements=elements, mass=m[c["types"]])
    c["rec"] = 2 * np.pi * np.linalg.inv(c["lat"]).T     # columns, rad/nm
    c["vol"] = abs(np.linalg.det(c["lat"]))
    c["cart"] = c["lat"] @ c["pos"]
    return c


def read_fc_phonopy(path, c):
    """fc[a, R, b, i, j]: atom a in cell 0, atom b in cell R.  eV/A^2"""
    nat, (n1, n2, n3) = c["nat"], c["scell"]
    ncell = n1 * n2 * n3
    with open(path) as f:
        head = [int(x) for x in f.readline().split()]
        if head[-1] != nat * ncell:
            raise SystemExit(f"{path}: {head[-1]} atoms, CONTROL implies "
                             f"{nat * ncell}. Check scell.")
        data = np.array(f.read().split(), float).reshape(-1, 11)
    fc = np.zeros((nat, n1, n2, n3, nat, 3, 3))
    first = data[:, 0].astype(int) - 1
    second = data[:, 1].astype(int) - 1
    keep = first % ncell == 0
    a, s = first[keep] // ncell, second[keep]
    fc[a, s % n1, s // n1 % n2, s // (n1 * n2) % n3, s // ncell] = \
        data[keep, 2:].reshape(-1, 3, 3)
    return fc


def read_fc_qe(path, c):
    """fc[a, R, b, i, j]: atom a in cell R, atom b in cell 0.  Ry/bohr^2"""
    nat, n = c["nat"], c["scell"]
    with open(path) as f:
        h = f.readline().split()
        ntyp, ibrav = int(h[0]), int(h[2])
        for _ in range((3 if ibrav == 0 else 0) + ntyp + nat):
            f.readline()
        polar = f.readline().split()
        # newer q2r.x writes its Ewald parameter after the T, in (2pi/alat)^2
        if len(polar) > 1:
            c["alpha_file"] = (float(polar[1]) * (2 * np.pi / float(h[3])) ** 2)
        if polar[0].strip(".").upper().startswith("T"):
            for _ in range(3 + 4 * nat):
                f.readline()
        grid = [int(x) for x in f.readline().split()[:3]]
        if grid != list(n):
            raise SystemExit(f"{path}: grid {grid} differs from scell {list(n)}")
        fc = np.zeros((nat, *n, nat, 3, 3))
        for _ in range(9 * nat * nat):
            i, j, a, b = (int(x) - 1 for x in f.readline().split()[:4])
            for _ in range(int(np.prod(n))):
                t = f.readline().split()
                fc[a, int(t[0]) - 1, int(t[1]) - 1, int(t[2]) - 1, b, i, j] = \
                    float(t[3].lower().replace("d", "e"))
    for a in range(nat):                                # simple sum rule
        fc[a, 0, 0, 0, a] -= fc[a].sum(axis=(0, 1, 2, 3))
    return fc


# ------------------------------------------------------- dynamical matrix ---
class Harmonic:
    ewald = "file"          # or "shengbte": ignore the value in espresso.ifc2

    def __init__(self, d):
        c = self.c = read_control(os.path.join(d, "CONTROL"))
        n, nat = c["scell"], c["nat"]
        self.ncell = int(np.prod(n))
        if c["qe"]:
            fc = read_fc_qe(os.path.join(d, "espresso.ifc2"), c)
            self.unit = RY_TO_RADPS ** 2 * AMU_RY
        else:
            raw = read_fc_phonopy(os.path.join(d, "FORCE_CONSTANTS_2ND"), c)
            # D(a,b) uses Phi(b in cell 0, a in cell R): swap to [a, R, b]
            fc = raw.transpose(4, 1, 2, 3, 0, 6, 5)
            self.unit = EV_A2_AMU
        # minimum-image lattice vectors for every (a, b, R), shared equally
        # between equivalent images, as ShengBTE does
        A, B, W, T, F = [], [], [], [], []
        cells = np.array(list(np.ndindex(*n)))
        for a in range(nat):
            for b in range(nat):
                for cell in cells:
                    im = (cell + SHIFTS * n) @ c["lat"].T
                    dist = np.linalg.norm(
                        im + c["cart"][:, a] - c["cart"][:, b], axis=1)
                    for k in (ks := np.flatnonzero(dist < dist.min() + 1e-5)):
                        A.append(a); B.append(b); W.append(1 / len(ks))
                        T.append(im[k]); F.append(fc[(a, *cell, b)])
        self.A, self.B = np.array(A), np.array(B)
        self.W, self.T, self.F = np.array(W), np.array(T), np.array(F)

    def _images(self, q):
        """Equivalent first-BZ images of q (several on the zone boundary)."""
        im = q + SHIFTS @ self.c["rec"].T
        nrm = np.linalg.norm(im, axis=1)
        if np.linalg.norm(q) < nrm.min() + 1e-7:        # q itself goes first
            im, nrm = np.vstack([q, im]), np.r_[np.linalg.norm(q), nrm]
        good = im[nrm < nrm.min() + 1e-6]
        return good[np.sort(np.unique(good.round(5), axis=0,
                                      return_index=True)[1])]

    def _nac_gonze(self, q):
        """Ewald-type polar term used for the QE format (units Ry/bohr^2)."""
        c = self.c
        k, rec, r = q * BOHR, c["rec"].T * BOHR, c["cart"].T / BOHR
        eps, gmax = c["eps"].T, 14.0
        alpha = (2 * np.pi * BOHR / np.linalg.norm(c["lat"][:, 0])) ** 2
        if self.ewald == "file":
            alpha = c.get("alpha_file", alpha)
        ng = (np.sqrt(gmax * 4 * alpha) / np.linalg.norm(rec, axis=1)
              ).astype(int) + 1
        G = np.array(list(itertools.product(
            *[range(-m, m + 1) for m in ng]))) @ rec
        D = np.zeros((c["nat"], c["nat"], 3, 3), complex)
        for g, sign in ((G, -1), (G + k, 1)):
            geg = np.einsum("ni,ij,nj->n", g, eps, g)
            ok = (geg > 1e-14) & (geg / alpha / 4 < gmax)
            g, geg = g[ok], geg[ok]
            w = np.exp(-geg / alpha / 4) / geg
            # zeff(a, k, j) = born(j, k, a), as in ShengBTE
            z = np.einsum("nk,jka->naj", g, c["born"])
            ph = np.exp(1j * g @ r.T)
            t = np.einsum("n,nai,nbj,na,nb->abij", w, z, z, ph, ph.conj(),
                          optimize=True)
            if sign > 0:
                D += t
            else:
                for a in range(c["nat"]):
                    D[a, a] -= t[a].sum(axis=0)
        return D * 8 * np.pi / (c["vol"] / BOHR ** 3)

    def solve(self, q, average_images=True):
        """q: Cartesian, rad/nm.  Returns omega (rad/ps), e[atom, xyz, mode]"""
        c, nat = self.c, self.c["nat"]
        ph = self.W * np.exp(-1j * self.T @ q)
        D = np.zeros((nat, nat, 3, 3), complex)
        np.add.at(D, (self.A, self.B), ph[:, None, None] * self.F)
        D *= self.unit
        if c["nac"] and c["qe"]:
            D += self._nac_gonze(q) * self.unit
        elif c["nac"]:
            star = np.zeros((nat, nat), complex)
            np.add.at(star, (self.A, self.B), ph)
            ims = self._images(q)
            if np.linalg.norm(ims[0]) > 1e-9:    # no correction exactly at G
                for s in (ims if average_images else ims[:1]):
                    z = np.einsum("k,kia->ai", s, c["born"])
                    D += (NAC_PREF / (s @ c["eps"] @ s) / c["vol"] / self.ncell
                          / (len(ims) if average_images else 1)
                          * star[:, :, None, None]
                          * np.einsum("ai,bj->abij", z, z))
        D /= np.sqrt(np.outer(c["mass"], c["mass"]))[:, :, None, None]
        D = D.transpose(0, 2, 1, 3).reshape(3 * nat, 3 * nat)
        w2, e = np.linalg.eigh((D + D.conj().T) / 2)
        return np.sign(w2) * np.sqrt(abs(w2)), e.reshape(nat, 3, -1)


def pam(w, e, tol):
    """PAM of every mode in units of hbar, shape (mode, 3)."""
    l = np.cross(e.conj(), e, axis=1).imag.sum(axis=0).T
    # inside a degenerate set the single-mode PAM depends on the arbitrary
    # choice of eigenvectors; the average over the set does not
    start = 0
    for s in range(1, len(w) + 1):
        if s == len(w) or w[s] - w[s - 1] > tol:
            l[start:s] = l[start:s].mean(axis=0)
            start = s
    return l


def check(h, d):
    fo, fq = (os.path.join(d, f) for f in ("BTE.omega", "BTE.qpoints"))
    if not (os.path.exists(fo) and os.path.exists(fq)):
        print("  no BTE.omega/BTE.qpoints: frequency check skipped")
        return
    ref = np.loadtxt(fo, ndmin=2)
    q = np.loadtxt(fq, ndmin=2)[:, -3:]
    mine = np.array([h.solve(h.c["rec"] @ x, average_images=False)[0]
                     for x in q])
    err = abs(mine - ref).max() / (2 * np.pi)
    print(f"  largest deviation from BTE.omega: {err:.2e} THz "
          f"({len(q)} q points)", "" if err < 0.05 else
          " <-- TOO LARGE: wrong run, or try the other --ewald setting")


def hex_grid(rec, n, zoom=1.0):
    """Triangular grid filling the hexagonal BZ, corners = K, n steps G->K."""
    b1, b2 = rec[:, 0], rec[:, 1]
    cosg = b1 @ b2 / np.linalg.norm(b1) / np.linalg.norm(b2)
    if abs(abs(cosg) - 0.5) > 1e-2 or max(abs(b1[2]), abs(b2[2])) > 1e-6:
        raise SystemExit("Expected a hexagonal cell with c along z.")
    if cosg < 0:
        b2 = b1 + b2
    k1, k2 = zoom * (b1 + b2) / 3, zoom * (2 * b2 - b1) / 3            # adjacent K corners
    pts = [(i * k1 + j * k2) / n for i in range(-n, n + 1)
           for j in range(-n, n + 1) if abs(i + j) <= n]
    return np.array(pts), k1


# ------------------------------------------------------------------- main ---
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("dirs", nargs="+", help="ShengBTE run directories")
    p.add_argument("--labels", nargs="+")
    p.add_argument("--branch", default="6",
                   help="1 = lowest, or 'all': one folder plots every branch,\n"
                        "two folders plot every branch's difference")
    p.add_argument("--n", type=int, default=6, help="steps from Gamma to K")
    p.add_argument("--zoom", type=float, default=1.0,
                   help="plot only the inner fraction of the zone, e.g. 0.1")
    p.add_argument("--ewald", choices=["file", "shengbte"], default="file",
                   help="Ewald parameter for espresso.ifc2: the one q2r.x used\n"
                        "(file) or ShengBTE's built-in value")
    p.add_argument("--kz", type=float, default=0.0, help="in units of c*")
    p.add_argument("--tol", type=float, default=1e-3,
                   help="degeneracy tolerance, THz")
    p.add_argument("--arrow", type=float, default=1.0, help="arrow length factor")
    p.add_argument("--color", default="mag", choices=["mag", "lx", "ly", "lz"],
                   help="quantity on the colour bar; mag = sqrt(lx^2+ly^2)")
    p.add_argument("--vmax", type=float,
                   help="top of the colour bar in hbar (default: data maximum)")
    p.add_argument("--diff", action="store_true",
                   help="two folders only: add a panel with second - first")
    p.add_argument("--flip", action="store_true",
                   help="plot the opposite c-axis polarity (inverted crystal,\n"
                        "which reverses every arrow)")
    g = p.add_argument_group("figure size (posters)")
    g.add_argument("--scale", type=float, default=1.0,
                   help="multiply the figure size, e.g. 3")
    g.add_argument("--font", type=float, default=1.0,
                   help="multiply all text sizes, e.g. 2")
    g.add_argument("--arrow-width", type=float, default=1.0,
                   help="multiply arrow thickness, e.g. 1.5")
    g.add_argument("--dpi", type=int, default=300,
                   help="pixels per inch for .png/.tif/.jpg (ignored by .pdf/.svg)")
    g.add_argument("--margin", type=float, default=0.02,
                   help="empty space around each hexagon, in units of |GK|\n"
                        "(default 0.02; 0 = touching the frame)")
    g.add_argument("--cols", type=int,
                   help="panels per row with --branch all (default 4)")
    p.add_argument("--out", default="pam_texture.png")
    a = p.parse_args()
    Harmonic.ewald = a.ewald
    if a.diff and len(a.dirs) != 2:
        raise SystemExit("--diff needs exactly two folders.")
    labels = a.labels or [os.path.basename(os.path.abspath(d)) for d in a.dirs]

    if a.branch == "all":
        return compare_all(a, labels)
    a.branch = int(a.branch)
    results = []
    for d, name in zip(a.dirs, labels):
        print(name)
        h = Harmonic(d)
        if not 1 <= a.branch <= 3 * h.c["nat"]:
            raise SystemExit(f"--branch must be 1 to {3 * h.c['nat']}")
        check(h, d)
        q, k1 = hex_grid(h.c["rec"], a.n, a.zoom)
        kz = a.kz * h.c["rec"][:, 2]
        L = np.empty((len(q), 3))
        freq = np.empty(len(q))
        for i, x in enumerate(q):
            w, e = h.solve(x + kz)
            L[i] = pam(w, e, a.tol * 2 * np.pi)[a.branch - 1]
            freq[i] = w[a.branch - 1] / (2 * np.pi)
        if a.flip:
            L = -L
        # turn the axes about z so that Gamma-K is horizontal, as in the paper
        t = np.arctan2(k1[1], k1[0])
        t -= np.round(t / (np.pi / 3)) * np.pi / 3
        R = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
        if abs(t) > 1e-6:
            print(f"  axes rotated by {np.degrees(t):.1f} deg to put G-K on kx")
        qp, Lp = q[:, :2] @ R.T, L[:, :2] @ R.T
        tang = (qp[:, 0] * Lp[:, 1] - qp[:, 1] * Lp[:, 0]).sum()
        print(f"  max |l_xy| = {np.linalg.norm(Lp, axis=1).max():.3f} hbar, "
              f"max |l_z| = {abs(L[:, 2]).max():.1e} hbar, net sense: "
              + ("counter-clockwise" if tang > 0 else "clockwise"))
        out = f"{os.path.splitext(a.out)[0]}_{name}.dat"
        np.savetxt(out, np.c_[qp, freq, Lp, L[:, 2]], fmt="%14.6e",
                   header="kx ky (rad/nm)  freq (THz)  lx ly lz (hbar)")
        results.append((name, qp / np.linalg.norm(k1),
                        np.c_[Lp, L[:, 2]], freq))

    panels = [(name, x, l, False) for name, x, l, _ in results]
    if a.diff:
        (n1, x1, l1, f1), (n2, x2, l2, f2) = results
        if abs(x1 - x2).max() > 1e-3:
            raise SystemExit("--diff: the two cells have different k grids.")
        dl = l2 - l1
        size = np.linalg.norm(dl, axis=1)
        m = size.argmax()
        print(f"{n2} - {n1}, branch {a.branch}")
        print(f"  max |dl| = {size[m]:.2e} hbar at k/|GK| = ({x1[m, 0] * a.zoom:.3f}, "
              f"{x1[m, 1] * a.zoom:.3f}), rms |dl| = {np.sqrt((size**2).mean()):.2e} hbar")
        print(f"  max |dfreq| = {abs(f2 - f1).max():.2e} THz")
        panels.append((f"{n2} \u2212 {n1}", x1, dl, True))
    draw(panels, a)


def texture_all(a, name):
    """PAM texture of every branch from one folder, one panel per branch."""
    print(name)
    h = Harmonic(a.dirs[0])
    check(h, a.dirs[0])
    q, k1 = hex_grid(h.c["rec"], a.n, a.zoom)
    kz = a.kz * h.c["rec"][:, 2]
    sol = [h.solve(x + kz) for x in q]
    W = np.array([w for w, _ in sol]) / (2 * np.pi)              # (k, branch)
    L = np.array([pam(w, e, a.tol * 2 * np.pi) for w, e in sol])  # (k, branch, 3)
    if a.flip:
        L = -L
    t = np.arctan2(k1[1], k1[0])
    t -= np.round(t / (np.pi / 3)) * np.pi / 3
    R = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    if abs(t) > 1e-6:
        print(f"  axes rotated by {np.degrees(t):.1f} deg to put G-K on kx")
    x = q[:, :2] @ R.T / np.linalg.norm(k1)
    L[:, :, :2] = L[:, :, :2] @ R.T
    nb = L.shape[1]
    print("branch   min freq   max freq    max|l_xy|   max|l_z|  (THz, hbar)")
    for s in range(nb):
        print(f"{s+1:6d}  {W[:, s].min():9.3f}  {W[:, s].max():9.3f}"
              f"  {np.linalg.norm(L[:, s, :2], axis=1).max():10.3e}"
              f"  {abs(L[:, s, 2]).max():10.2e}")
    if W.min() < -1e-3:
        print(f"  warning: imaginary frequencies down to {W.min():.3f} THz")
    stem = os.path.splitext(a.out)[0]
    np.savetxt(stem + "_all.dat", np.array(
        [[*(x[i] * a.zoom), s + 1, W[i, s], *L[i, s]]
         for s in range(nb) for i in range(len(x))]), fmt="%13.5e",
        header="kx ky (|GK|)  branch  freq (THz)  lx ly lz (hbar)")

    import matplotlib
    matplotlib.use("Agg")
    style(a)
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LinearSegmentedColormap as LSC
    comp = {"mag": None, "lx": 0, "ly": 1, "lz": 2}[a.color]
    val = (np.linalg.norm(L[:, :, :2], axis=2) if comp is None
           else L[:, :, comp])
    if comp is None:
        cmap = LSC.from_list("m", plt.cm.YlOrRd(np.linspace(0, 0.7, 256)))
    else:
        cmap = LSC.from_list("s", plt.cm.RdBu_r(np.linspace(0.18, 0.82, 256)))
    top = max(a.vmax or abs(val).max(), 1e-6)
    sym = {"mag": r"\sqrt{l_x^2+l_y^2}", "lx": "l_x", "ly": "l_y",
           "lz": "l_z"}[a.color]
    ang = np.radians(30 + 60 * np.arange(6))
    cell = np.c_[np.cos(ang), np.sin(ang)] / a.n / np.sqrt(3)
    cols = a.cols or 4
    nr = int(np.ceil(nb / cols))
    fig, axs = grid_figure(plt, nr, cols, a)
    for ax in axs.flat:
        ax.axis("off")
    for s, ax in zip(range(nb), axs.flat):
        pc = PolyCollection(x[:, None, :] + cell, array=val[:, s], cmap=cmap,
                            edgecolors="face", linewidths=0.3)
        pc.set_clim(0 if comp is None else -top, top)
        ax.add_collection(pc)
        lxy = L[:, s, :2]
        big = np.linalg.norm(lxy, axis=1).max()
        # arrows: per-panel scale unless --vmax fixes one for all panels
        sc = a.vmax if a.vmax else max(big, 1e-6)
        v = lxy / sc * a.arrow / a.n * 0.9
        ax.quiver(x[:, 0], x[:, 1], v[:, 0], v[:, 1], color="k", pivot="mid",
                  angles="xy", scale_units="xy", scale=1, width=0.006 * a.arrow_width,
                  headwidth=4, headlength=4.5, headaxislength=4, minlength=0.6)
        xl, yl = zone_box(a)
        ax.set(xlim=(-xl, xl), ylim=(-yl, yl), aspect="equal")
        #ax.set_title(f"branch {s + 1}   (longest arrow {big:.2f} $\\hbar$)"
        #             if not a.vmax else f"branch {s + 1}", fontsize=9 * a.font)
    cb = fig.colorbar(pc, ax=axs, shrink=0.6, aspect=30, pad=0.01)
    cb.set_label(f"${sym}$  ($\\hbar$)")
    zt = "" if a.zoom == 1 else f", inner {a.zoom:g} of zone"
    #fig.suptitle(f"{name}: PAM texture of every branch, "
     #            f"$k_z$ = {a.kz:g} c*{zt}")
    save(fig, a, stem + "_all.dat")


def compare_all(a, labels):
    """Change of l and of frequency for every branch between two folders."""
    if len(a.dirs) == 1:
        return texture_all(a, labels[0])
    if len(a.dirs) != 2:
        raise SystemExit("--branch all takes one folder (textures of every "
                         "branch) or two (their differences).")
    L, W = [], []
    for d, name in zip(a.dirs, labels):
        print(name)
        h = Harmonic(d)
        check(h, d)
        q, k1 = hex_grid(h.c["rec"], a.n, a.zoom)
        sol = [h.solve(x + a.kz * h.c["rec"][:, 2]) for x in q]
        W.append(np.array([w for w, _ in sol]) / (2 * np.pi))
        L.append(np.array([pam(w, e, a.tol * 2 * np.pi) for w, e in sol]))
    t = np.arctan2(k1[1], k1[0])
    t -= np.round(t / (np.pi / 3)) * np.pi / 3
    R = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    x = q[:, :2] @ R.T / np.linalg.norm(k1)
    dl, dw = (L[1] - L[0]) * (-1 if a.flip else 1), W[1] - W[0]
    dl[:, :, :2] = dl[:, :, :2] @ R.T
    size = np.linalg.norm(dl[:, :, :2], axis=2)
    print(f"\n{labels[1]} - {labels[0]}:  |dl_xy| in hbar, |dfreq| in THz")
    print("branch  median|dl|     rms|dl|     max|dl|   rms|dfreq|  max|dfreq|")
    for s in range(size.shape[1]):
        v = size[:, s]
        print(f"{s+1:6d}  {np.median(v):10.2e}  {np.sqrt((v**2).mean()):10.2e}"
              f"  {v.max():10.2e}  {np.sqrt((dw[:, s]**2).mean()):10.2e}"
              f"  {abs(dw[:, s]).max():10.2e}")
    for nm, g in (("1-3", slice(0, 3)), ("4-end", slice(3, None))):
        tot = np.linalg.norm(dl[:, g].sum(axis=1), axis=1)
        print(f"branches {nm:6s} rms per mode {np.sqrt((size[:, g]**2).mean()):.2e}"
              f",  rms of summed dl {np.sqrt((tot**2).mean()):.2e}")
    print(f"sum over all branches: max {abs(dl.sum(axis=1)).max():.1e} "
          "(must be 0)")
    where = "" if a.zoom == 1 else f"  (inner {a.zoom:g} of the zone)"
    stem = os.path.splitext(a.out)[0]
    np.savetxt(stem + "_all.dat", np.array(
        [[*(x[i] * a.zoom), s + 1, W[0][i, s], dw[i, s], *dl[i, s]]
         for s in range(size.shape[1]) for i in range(len(x))]), fmt="%13.5e",
        header="kx ky (|GK|)  branch  freq_1 (THz)  dfreq  dlx dly dlz (hbar)")

    import matplotlib
    matplotlib.use("Agg")
    style(a)
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    cmap = LinearSegmentedColormap.from_list(
        "m", plt.cm.YlOrRd(np.linspace(0, 0.8, 256)))
    ang = np.radians(30 + 60 * np.arange(6))
    cell = np.c_[np.cos(ang), np.sin(ang)] / a.n / np.sqrt(3)
    top = a.vmax or max(size.max(), 1e-6)
    norm = LogNorm(top * 1e-4, top)
    cols = a.cols or 4
    nr = int(np.ceil(size.shape[1] / cols))
    fig, axs = grid_figure(plt, nr, cols, a)
    for ax in axs.flat:
        ax.axis("off")
    for s, ax in zip(range(size.shape[1]), axs.flat):
        pc = PolyCollection(x[:, None, :] + cell, norm=norm, cmap=cmap,
                            array=np.maximum(size[:, s], top * 1e-4),
                            edgecolors="face", linewidths=0.3)
        ax.add_collection(pc)
        xl, yl = zone_box(a)
        ax.set(xlim=(-xl, xl), ylim=(-yl, yl), aspect="equal")
        ax.set_title(f"branch {s + 1}", fontsize=10 * a.font)
    cb = fig.colorbar(pc, ax=axs, shrink=0.6, aspect=30, pad=0.01,
                      extend="min")
    cb.set_label(r"$|\Delta\mathbf{l}_{xy}|$  ($\hbar$), log scale")
    fig.suptitle(f"{labels[1]} \u2212 {labels[0]}{where}")
    save(fig, a, stem + "_all.dat")


def zone_box(a):
    """Plot limits that just enclose the hexagonal zone (corners at x=+-1)."""
    xl = 1 + 0.5 / a.n + a.margin
    yl = np.sqrt(3) / 2 + 1 / (np.sqrt(3) * a.n) + a.margin
    return xl, yl


def grid_figure(plt, nr, cols, a, title_lines=1):
    """Figure whose panels are sized to the hexagon, with small gaps."""
    xl, yl = zone_box(a)
    w = 2.6 * a.scale                                   # panel width, inches
    title = 0.22 * a.font * title_lines                 # panel title, inches
    fig, axs = plt.subplots(nr, cols, squeeze=False, layout="constrained",
                            figsize=(w * cols + 0.9 * a.font,
                                     (w * yl / xl + title) * nr + 0.35 * a.font))
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.01,
                                hspace=0.01)
    return fig, axs


def save(fig, a, extra=None):
    """Write the figure; the format comes from the --out extension."""
    ext = os.path.splitext(a.out)[1].lower()
    if ext not in (".png", ".pdf", ".svg", ".eps", ".tif", ".tiff", ".jpg"):
        raise SystemExit(f"--out: unknown format '{ext}' (use .png .pdf .svg ...)")
    fig.savefig(a.out, dpi=a.dpi, bbox_inches="tight")
    w, h = fig.get_size_inches()
    size = f"{w:.1f} x {h:.1f} in"
    if ext in (".png", ".tif", ".tiff", ".jpg"):
        size += f", {int(w * a.dpi)} x {int(h * a.dpi)} pixels"
    print("wrote", a.out, f"({size})" + (f" and {extra}" if extra else ""))


def style(a):
    """Scale every font and line together for posters."""
    import matplotlib
    matplotlib.rcParams.update({"font.size": 10 * a.font,
                                "axes.linewidth": 0.8 * a.font,
                                "svg.fonttype": "none", "pdf.fonttype": 42})


def draw(panels, a):
    import matplotlib
    matplotlib.use("Agg")
    style(a)
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LinearSegmentedColormap as LSC

    def value(l):
        return np.linalg.norm(l[:, :2], axis=1) if a.color == "mag" \
            else l[:, ["lx", "ly", "lz"].index(a.color)]

    # colours stay light enough for black arrows
    if a.color == "mag":
        cmap = LSC.from_list("m", plt.cm.YlOrRd(np.linspace(0, 0.7, 256)))
    else:
        cmap = LSC.from_list("s", plt.cm.RdBu_r(np.linspace(0.18, 0.82, 256)))
    sym = {"mag": r"\sqrt{l_x^2+l_y^2}", "lx": "l_x", "ly": "l_y",
           "lz": "l_z"}[a.color]
    dsym = r"|\Delta\mathbf{l}_{xy}|" if a.color == "mag" else r"\Delta " + sym
    ang = np.radians(30 + 60 * np.arange(6))
    cell = np.c_[np.cos(ang), np.sin(ang)] / a.n / np.sqrt(3)

    fig, axs = plt.subplots(1, len(panels), squeeze=False,
                            figsize=(4.0 * len(panels) * a.scale,
                                     3.4 * a.scale), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.02)
    for ax, (name, x, l, isdiff) in zip(axs[0], panels):
        # ordinary panels share one colour scale and one arrow scale
        group = [p[2] for p in panels if p[3] == isdiff]
        top = max(abs(value(g)).max() for g in group)
        if a.vmax and not isdiff:
            top = a.vmax
        top = max(top, 1e-6)                # below this it is rounding noise
        arrow = max(np.linalg.norm(g[:, :2], axis=1).max() for g in group)
        if a.vmax and not isdiff and a.color == "mag":
            arrow = a.vmax
        over = abs(value(l)).max() > top * (1 + 1e-9)
        pc = PolyCollection(x[:, None, :] + cell, array=value(l), cmap=cmap,
                            edgecolors="face", linewidths=0.3)
        pc.set_clim(0 if a.color == "mag" else -top, top)
        ax.add_collection(pc)
        v = l[:, :2] / max(arrow, 1e-6) * a.arrow / a.n * 0.9
        ax.quiver(x[:, 0], x[:, 1], v[:, 0], v[:, 1], color="k", pivot="mid",
                  angles="xy", scale_units="xy", scale=1, width=0.007 * a.arrow_width,
                  headwidth=4, headlength=4.5, headaxislength=4, minlength=0.6)
        xl, yl = zone_box(a)
        ax.set(xlim=(-xl, xl), ylim=(-yl, yl), aspect="equal",
               xticks=[], yticks=[], title=name if a.zoom == 1 else
               f"{name} (inner {a.zoom:g} of zone)")
        ax.set_xlabel("$k_x$", fontsize=12 * a.font)
        ax.set_ylabel("$k_y$", fontsize=12 * a.font)
        cb = fig.colorbar(pc, ax=ax, shrink=0.85, pad=0.02, extend=(
            "neither" if not over else "max" if a.color == "mag" else "both"))
        cb.set_label(f"${dsym if isdiff else sym}$  ($\\hbar$)", fontsize=11 * a.font)
        cb.formatter.set_powerlimits((-2, 3))
    save(fig, a)


if __name__ == "__main__":
    main()
