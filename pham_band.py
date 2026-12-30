#!/usr/bin/env python

import os, sys, argparse

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.collections import LineCollection

from scipy.sparse import block_diag

mpl.rcParams['axes.unicode_minus'] = False

import os, yaml

try:
    from yaml import CLoader as Loader
except:
    from yaml import Loader

from time import time
from time import sleep
############################################################

def phonon_angular_momentum(freq, polar_vec, temp: float=300):
    '''
    Calculate the phonon angular momentum according to the following paper:
    
        "Angular momentum of phonons and the Einstein-de Haas effect",
        PRL, 112, 085503 (2014)

    '''
    # from ase.units import kB
    # from phonopy.units import THzToEv
    kB = 8.617330337217213e-05
    THzToEv = 0.00413566733
    #f=open("PAM.dat","w")
    # The Bose distribution, phonon energy given in THz
    if np.isclose(temp, 0.0):
        nbose = 0.5
    else:
        nbose = 0.5 + 1. / (np.exp(freq * THzToEv / (kB * temp)) - 1.0)
    ixyz  = [[1,2], [2, 0], [0, 1]]

    nqpts, nbnds, natoms, _ = polar_vec.shape
    #print("nqpts:" , nqpts)
    #print("polar_vector_shape=" ,polar_vec.shape)
    m = np.array([[0, -1j], [1j, 0]])
    M = block_diag([m for ii in range(natoms)])
    #print('M=',M )
    #print("being called?",M.shape)
    #nqpts, nbnds, natoms, _ = polar_vec.shape

    # phonon angular momentum in hbar
    J0 = np.zeros((3, nqpts, nbnds))
    for ii in range(3):
        #print('M=',ii, M)
        #e     = polar_vec[:,:,:,ixyz[ii]].reshape((-1, 2 * natoms))
        #J0[ii] = np.sum((e.conj() @ M) * e, axis=1).reshape((nqpts,  nbnds)).real

        e = polar_vec[...,ixyz[ii]]
        J0[ii] = 2.0 * np.sum(
            e[:,:,:,0].conj() * e[:,:,:,1],
            axis=2
        ).imag
    #f.write(str(J0[2,:,17]))
    return J0 #* nbose


def bose_diff(freq, T):
    fac_1 = -1.0 * np.exp((freq * THzToEv) / (kB * temp)) 
    fac_2 =  (freq * THzToEv) / (kB * temp) / h_bar # h_bar needs to defined. 
    fac_3 = (np.exp((freq * THzToEv) / (kB * temp)) - 1) ** 2
    return None
def write_data(p):
    
    ############################################################
    # the phonon band
    Bcell, D1, F1, Q1, B1, L1, E1 = read_phonons(p)

    assert E1, "PHONON EIGENVECTORs MUST NOT BE EMPTY!"
    E1 = np.asarray(E1)
    E1 = E1[...,0] + 1j*E1[...,1]
    nqpts, nbnds, natoms, _ = E1.shape

    Jxyz = phonon_angular_momentum(F1, E1, p.temperature)
    if p.avg_degenerate:
        Jxyz = average_degenerate(F1, Jxyz)
    fx=open("PAM_Jx.dat","w")
    fy=open("PAM_Jy.dat","w")
    fz=open("PAM_Jz.dat","w")
     
    Jx = Jxyz[0,:,:]
    Jy = Jxyz[1,:,:]
    Jz = Jxyz[2,:,:]

    #f.write(str(J0[2,:,17]))
    for n in range(nbnds):
        for q in range(nqpts):
            #print(f"{q:2.6f} {Jx[q,n]:10.2e} {Jy[q,n]:2.2f} {Jz[q,n]:2.2f}")
            fx.write(str(n)+' ' + str(q)+' '  + str(Jx[q,n])+'\n')
            fy.write(str(n)+' ' + str(q)+' '  + str(Jy[q,n])+'\n')
            fz.write(str(n)+' ' + str(q)+' '  + str(Jz[q,n])+'\n')
        #print("\n")    

    fx.close()
    fy.close()
    fz.close()
    return None

def temp_gradient(t_input):
    T = t_input + np.random.rand(2,2,2)*0.01  # tiny fluctuations
    dTdx, dTdy, dTdz = np.gradient(T, 0.1, 0.1, 0.1)
    #print(dTdx, dTdy, dTdz)
    #print("Calling gradient", dTdx, dTdy, dTdz)
    return None #np.array([dTdx, dTdy, dTdz])



def read_ph_yaml(filename):
    _, ext = os.path.splitext(filename)
    if ext == '.xz' or ext == '.lzma':
        try:
            import lzma
        except ImportError:
            raise("Reading a lzma compressed file is not supported "
                  "by this python version.")
        with lzma.open(filename) as f:
            data = yaml.load(f, Loader=Loader)
    elif ext == '.gz':
        import gzip
        with gzip.open(filename) as f:
            data = yaml.load(f, Loader=Loader)
    else:
        with open(filename, 'r') as f:
            data = yaml.load(f, Loader=Loader)

    freqs   = []
    dists   = []
    qpoints = []
    labels  = []
    eigvec  = []
    Acell   = np.array(data['lattice'])
    Bcell   = np.array(data['reciprocal_lattice'])

    for j, v in enumerate(data['phonon']):
        if 'label' in v:
            labels.append(v['label'])
        else:
            labels.append(None)
        freqs.append([f['frequency'] for f in v['band']])
        #print(" v['band'][0] ## DEBUG## ",  v['band'][0]," v['band'] ## DEBUG## ",  v['band'])
        #print("\n"*10)
        #sleep(10)
        gv=[]
        if 'group_velocity' in v['band'][0]:
            for f in v['band']:
                gv.append(np.array(f['group_velocity']))
            #print(gv)
        if 'eigenvector' in v['band'][0]:
            eigvec.append([np.array(f['eigenvector']) for f in v['band']])
            #print(eigvec)
        qpoints.append(v['q-position'])
        dists.append(v['distance'])

    if all(x is None for x in labels):
        if 'labels' in data:
            ss = np.array(data['labels'])
            labels = list(ss[0])
            for ii, f in enumerate(ss[:-1,1] == ss[1:,0]):
                if not f:
                    labels[-1] += r'|' + ss[ii+1, 0]
                labels.append(ss[ii+1, 1])
        else:
            labels = []

    return (Bcell,
            np.array(dists),
            np.array(freqs),
            np.array(qpoints),
            data['segment_nqpoint'],
            labels, eigvec)


############################################################
# QUANTUM ESPRESSO SUPPORT (q2r.x force constants, "flfrc")
#
# phonopy's band.yaml already holds frequencies and eigenvectors on a q-path.
# A q2r.x file only holds real-space force constants, so the dynamical matrix
# has to be built and diagonalised here. This follows PHonon/PH/matdyn.f90 and
# rigid.f90, including the long-range dipole-dipole term that q2r.x subtracts
# for polar materials.
############################################################

AMU_RY    = 1.66053906660e-27 / 9.1093837015e-31 / 2.0   # amu in Rydberg mass units
RY_TO_THZ = 3289.8419602508                              # Ry -> THz
BOHR      = 0.529177210903                               # Angstrom
E2        = 2.0                                          # e^2 in Rydberg units


def qe_lattice(ibrav, celldm):
    '''
    Lattice vectors (rows, in units of alat) for a QE ibrav; same as latgen.f90.
    '''
    _, b, c, d4, d5, d6 = celldm
    s2, s3 = np.sqrt(2.0), np.sqrt(3.0)

    if ibrav == 1:
        at = np.eye(3)
    elif ibrav == 2:
        at = 0.5 * np.array([[-1, 0, 1], [0, 1, 1], [-1, 1, 0]])
    elif ibrav == 3:
        at = 0.5 * np.array([[1, 1, 1], [-1, 1, 1], [-1, -1, 1]])
    elif ibrav == -3:
        at = 0.5 * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]])
    elif ibrav == 4:
        at = [[1, 0, 0], [-0.5, s3 / 2, 0], [0, 0, c]]
    elif ibrav in (5, -5):
        t1, t2 = np.sqrt(1 + 2 * d4), np.sqrt(1 - d4)
        if ibrav == 5:
            at = [[ t2 / s2, -t2 / s2 / s3, t1 / s3],
                  [       0,  s2 * t2 / s3, t1 / s3],
                  [-t2 / s2, -t2 / s2 / s3, t1 / s3]]
        else:
            u, v = (t1 - 2 * t2) / 3, (t1 + t2) / 3
            at = [[u, v, v], [v, u, v], [v, v, u]]
    elif ibrav == 6:
        at = np.diag([1, 1, c])
    elif ibrav == 7:
        at = 0.5 * np.array([[1, -1, c], [1, 1, c], [-1, -1, c]])
    elif ibrav == 8:
        at = np.diag([1, b, c])
    elif ibrav == 9:
        at = [[0.5, b / 2, 0], [-0.5, b / 2, 0], [0, 0, c]]
    elif ibrav == -9:
        at = [[0.5, -b / 2, 0], [0.5, b / 2, 0], [0, 0, c]]
    elif ibrav == 91:
        at = [[1, 0, 0], [0, b / 2, -c / 2], [0, b / 2, c / 2]]
    elif ibrav == 10:
        at = 0.5 * np.array([[1, 0, c], [1, b, 0], [0, b, c]])
    elif ibrav == 11:
        at = 0.5 * np.array([[1, b, c], [-1, b, c], [-1, -b, c]])
    elif ibrav == 12:
        at = [[1, 0, 0], [b * d4, b * np.sqrt(1 - d4**2), 0], [0, 0, c]]
    elif ibrav == -12:
        at = [[1, 0, 0], [0, b, 0], [c * d5, 0, c * np.sqrt(1 - d5**2)]]
    elif ibrav == 13:
        at = [[0.5, 0, -c / 2], [b * d4, b * np.sqrt(1 - d4**2), 0], [0.5, 0, c / 2]]
    elif ibrav == -13:
        at = [[0.5, b / 2, 0], [-0.5, b / 2, 0], [c * d5, 0, c * np.sqrt(1 - d5**2)]]
    elif ibrav == 14:
        sg = np.sqrt(1 - d6**2)
        t  = np.sqrt((1 + 2 * d4 * d5 * d6 - d4**2 - d5**2 - d6**2) / (1 - d6**2))
        at = [[1, 0, 0],
              [b * d6, b * sg, 0],
              [c * d5, c * (d4 - d5 * d6) / sg, c * t]]
    else:
        raise ValueError("Unknown ibrav = {}".format(ibrav))

    return np.array(at, dtype=float)


def is_qe_ifc(filename):
    '''
    True if the first line looks like a q2r.x file: ntyp nat ibrav celldm(1:6)
    '''
    if os.path.splitext(filename)[1] in ('.yaml', '.yml', '.xz', '.lzma', '.gz'):
        return False
    with open(filename, 'r', errors='replace') as f:
        line = f.readline()
    if line.lstrip().startswith('<?xml'):
        raise ValueError("This is an XML force-constant file. Rerun q2r.x with a "
                         "'flfrc' name (and fildyn) that does not end in .xml.")
    w = line.split()
    try:
        [int(x) for x in w[:3]], [float(x) for x in w[3:9]]
    except ValueError:
        return False
    return len(w) == 9


class QEForceConstants(object):
    '''
    Force constants written by q2r.x, and the phonons they give at any q-point.
    Internally everything is in the units of QE: Ry, bohr, alat, 2pi/alat.
    '''

    def __init__(self, filename, asr='crystal', loto_2d=False):
        self.loto_2d = loto_2d
        self._read(filename)
        self._apply_asr(asr)
        self._setup_short_range()
        if self.polar:
            self._setup_long_range()

    #----------------------------------------------------------
    def _read(self, filename):
        with open(filename, 'r') as f:
            w = f.readline().split()
            ntyp, nat, ibrav = [int(x) for x in w[:3]]
            celldm = [float(x) for x in w[3:9]]
            self.alat = celldm[0]
            if ibrav == 0:
                self.at = np.array([f.readline().split() for _ in range(3)], dtype=float)
            else:
                self.at = qe_lattice(ibrav, celldm)

            # The species name is quoted and may contain blanks, e.g.  1  'Ga '  63548.6
            self.species, mass = [], []
            for _ in range(ntyp):
                line = f.readline()
                self.species.append(line.split("'")[1].strip())
                mass.append(float(line.split("'")[2]))

            pos = [f.readline().split() for _ in range(nat)]
            self.ityp = np.array([int(x[1]) - 1 for x in pos])
            self.tau  = np.array([x[2:5] for x in pos], dtype=float)
            self.mass = np.array(mass)[self.ityp]        # already in Ry units

            # "T alpha" in recent versions of QE, only "T" (alpha = 1) in old ones
            w = f.readline().split()
            self.polar = 'T' in w[0].upper()
            self.alpha = float(w[1]) if len(w) > 1 else 1.0
            self.eps   = np.zeros((3, 3))
            self.zeu   = np.zeros((nat, 3, 3))           # zeu[atom, E-field, displacement]
            if self.polar:
                self.eps = np.array([f.readline().split() for _ in range(3)], dtype=float)
                for na in range(nat):
                    f.readline()
                    self.zeu[na] = np.array([f.readline().split() for _ in range(3)], dtype=float)

            self.nr = np.array(f.readline().split()[:3], dtype=int)
            n1, n2, n3 = self.nr
            nrr = n1 * n2 * n3

            # frc[m1,m2,m3,i,j,na,nb]; m1 is the fastest index in the file
            self.frc = np.zeros((n1, n2, n3, 3, 3, nat, nat))
            for _ in range(9 * nat * nat):
                head = f.readline().split()
                if len(head) != 4:
                    raise ValueError("Unexpected end or format of " + filename)
                i, j, na, nb = [int(x) - 1 for x in head]
                block = [f.readline().split()[3] for _ in range(nrr)]
                self.frc[:, :, :, i, j, na, nb] = np.array(
                    [x.replace('D', 'E') for x in block], dtype=float
                ).reshape((n1, n2, n3), order='F')

        self.nat   = nat
        self.bg    = np.linalg.inv(self.at).T            # rows, in 2pi/alat
        self.omega = abs(np.linalg.det(self.at)) * self.alat**3

    #----------------------------------------------------------
    def _apply_asr(self, asr):
        '''
        Acoustic sum rule, same definitions as in matdyn.x
        '''
        if asr == 'no':
            return

        self.zeu -= self.zeu.mean(axis=0)
        nat, nrr = self.nat, np.prod(self.nr)

        if asr == 'simple':
            s = self.frc.sum(axis=(0, 1, 2, 6))          # (3, 3, na)
            for na in range(nat):
                self.frc[0, 0, 0, :, :, na, na] -= s[:, :, na]
            return

        # 'crystal': the smallest change of the force constants that satisfies both
        #     sum_{R,nb} C(R; i na, j nb) = 0   and   C(R; i na, j nb) = C(-R; j nb, i na)
        neg  = [np.mod(-np.arange(n), n) for n in self.nr]
        symm = lambda c: 0.5 * (c + c[np.ix_(*neg)].transpose(0, 1, 2, 4, 3, 6, 5))
        self.frc = symm(self.frc)
        s = self.frc.sum(axis=(0, 1, 2, 6)).transpose(0, 2, 1)    # (i, na, j)

        # Correction = symm(L), with L(R; i na, j nb) = lam(i, na, j) independent of R, nb.
        # Its sum over (R, nb) is nrr/2 * [nat * lam(i,na,j) + sum_nb lam(j,nb,i)].
        t   = s.sum(axis=1) * 2.0 / nrr / nat            # = l(i,j) + l(j,i), l = sum_na lam
        lam = (2.0 / nrr * s - 0.5 * t.T[:, None, :]) / nat
        L = np.broadcast_to(lam.transpose(0, 2, 1)[None, None, None, :, :, :, None],
                            self.frc.shape)
        self.frc = self.frc - symm(L)

    #----------------------------------------------------------
    def _setup_short_range(self):
        '''
        Distribute the force constants over the Wigner-Seitz cell of the supercell.
        '''
        rng = np.arange(-2, 3)
        T   = np.array(np.meshgrid(rng, rng, rng, indexing='ij')).reshape(3, -1).T
        T   = T[np.any(T != 0, axis=1)]
        rws = (T * self.nr) @ self.at
        half = 0.5 * np.sum(rws**2, axis=1)

        N  = [np.arange(-2 * n, 2 * n + 1) for n in self.nr]
        n  = np.array(np.meshgrid(*N, indexing='ij')).reshape(3, -1).T
        R  = n @ self.at

        weight = np.zeros((len(n), self.nat, self.nat))
        for na in range(self.nat):
            for nb in range(self.nat):
                rrt = (R + self.tau[na] - self.tau[nb]) @ rws.T
                ck  = rrt - half
                tol = 1.0e-6 * np.abs(rrt)
                inside = np.all(ck <= tol, axis=1)
                ties   = np.sum(np.abs(ck) < tol, axis=1)
                weight[:, na, nb] = inside / (1.0 + ties)
        if not np.allclose(weight.sum(axis=0), np.prod(self.nr)):
            raise RuntimeError("Wigner-Seitz weights do not add up; check the lattice.")

        keep = np.any(weight > 0, axis=(1, 2))
        n, self.R = n[keep], R[keep]
        m = np.mod(n, self.nr)
        # (nR, 3, 3, nat, nat)
        self.frc_ws = self.frc[m[:, 0], m[:, 1], m[:, 2]] * weight[keep][:, None, None]

    #----------------------------------------------------------
    def _dipole(self, K):
        '''
        Sum over K = G+q of the dipole-dipole interaction, rgd_blk in rigid.f90
        '''
        gmax = 14.0
        if self.loto_2d:
            c     = 1.0 / self.bg[2, 2]                      # cell height, in alat
            reff  = (self.eps[:2, :2] - np.eye(2)) * 0.5 * 2 * np.pi * c
            geg   = np.sum(K**2, axis=1)
        else:
            geg   = np.einsum('gi,ij,gj->g', K, self.eps, K)
        ok = (geg > 0.0) & (geg / (4 * self.alpha) < gmax)
        K, geg = K[ok], geg[ok]

        if self.loto_2d:
            k2  = np.sum(K[:, :2]**2, axis=1)
            grg = np.einsum('gi,ij,gj->g', K[:, :2], reff, K[:, :2])
            grg = np.where(k2 > 1e-8, grg / np.where(k2 > 1e-8, k2, 1.0), 0.0)
            fac = E2 * 2 * np.pi / (self.omega * self.bg[2, 2] / self.alat) * (2 * np.pi / self.alat)
            f   = fac * np.exp(-geg / (4 * self.alpha)) / (np.sqrt(geg) * (1 + grg * np.sqrt(geg)))
        else:
            f   = E2 * 4 * np.pi / self.omega * np.exp(-geg / (4 * self.alpha)) / geg

        zk = np.einsum('gk,aki->gai', K, self.zeu) * np.exp(2j * np.pi * K @ self.tau.T)[:, :, None]
        return np.einsum('g,gai,gbj->ijab', f, zk, zk.conj(), optimize=True)

    def _setup_long_range(self):
        ecut = np.sqrt(14.0 * self.alpha * 4.0)
        # One more G than strictly needed: q may lie anywhere in the reciprocal cell.
        lam  = 1.0 if self.loto_2d else np.sqrt(max(1e-12, np.linalg.eigvalsh(
                                            0.5 * (self.eps + self.eps.T)).min()))
        mx = [0 if n == 1 else int(ecut / lam * np.linalg.norm(a)) + 2
              for n, a in zip(self.nr, self.at)]
        N  = [np.arange(-m, m + 1) for m in mx]
        self.G = np.array(np.meshgrid(*N, indexing='ij')).reshape(3, -1).T @ self.bg

        onsite = self._dipole(self.G).sum(axis=3).real       # (3, 3, na)
        self.onsite = 0.5 * (onsite + onsite.transpose(1, 0, 2))

    #----------------------------------------------------------
    def phonon(self, q_frac, direction=None):
        '''
        Frequencies (THz, imaginary ones as negative) and eigenvectors at one q-point.

        q_frac    : q in units of the reciprocal lattice vectors
        direction : direction of approach (same units), used for LO-TO at Gamma
        '''
        nat = self.nat
        q   = np.dot(q_frac, self.bg)
        # C(i,j,na,nb) exp(-i q.R), where R is the cell of atom na relative to atom nb
        D = np.tensordot(np.exp(-2j * np.pi * self.R @ q), self.frc_ws, axes=(0, 0))

        if self.polar:
            D = D + self._dipole(self.G + q)
            for na in range(nat):
                D[:, :, na, na] -= self.onsite[:, :, na]

            at_gamma = np.allclose(q_frac, np.round(q_frac), atol=1e-8)
            if at_gamma and direction is not None and not self.loto_2d:
                d   = np.dot(direction, self.bg)
                d   = d / np.linalg.norm(d)
                zd  = np.einsum('k,aki->ai', d, self.zeu)
                D  += E2 * 4 * np.pi / self.omega / (d @ self.eps @ d) * np.einsum('ai,bj->ijab', zd, zd)

        D = D.transpose(2, 0, 3, 1).reshape((3 * nat, 3 * nat))
        D = 0.5 * (D + D.conj().T)
        m = np.repeat(self.mass, 3)
        w2, e = np.linalg.eigh(D / np.sqrt(np.outer(m, m)))

        freq = np.sign(w2) * np.sqrt(np.abs(w2)) * RY_TO_THZ
        return freq, e.T.reshape((3 * nat, nat, 3))


############################################################
# q-path

def high_symmetry_points(at):
    '''
    Special points and default path for the lattices that can be recognised.
    '''
    a = np.linalg.norm(at, axis=1)
    cos = [at[1] @ at[2] / a[1] / a[2], at[0] @ at[2] / a[0] / a[2], at[0] @ at[1] / a[0] / a[1]]
    same = lambda x, y: np.allclose(x, y, atol=1e-3)

    if same(a[0] / a[1], 1.0) and same(cos[:2], 0) and same(abs(cos[2]), 0.5):
        k = [1/3, 1/3] if cos[2] < 0 else [2/3, 1/3]     # 120 or 60 degree setting
        return dict(G=[0, 0, 0], M=[.5, 0, 0], K=k + [0], A=[0, 0, .5],
                    L=[.5, 0, .5], H=k + [.5]), 'G M K G A L H A'
    if same(a / a[0], 1.0) and same(cos, 0):
        return dict(G=[0, 0, 0], X=[0, .5, 0], M=[.5, .5, 0], R=[.5, .5, .5]), 'G X M G R X'
    if same(a / a[0], 1.0) and same(cos, 0.5):
        return dict(G=[0, 0, 0], X=[.5, 0, .5], W=[.5, .25, .75], K=[.375, .375, .75],
                    U=[.625, .25, .625], L=[.5, .5, .5]), 'G X W K G L'
    return {}, None


def parse_path(path, fc):
    '''
    "G M K:1/3,1/3,0 G | A L"  ->  [[(label, q), ...], [...]]
    '''
    known, default = high_symmetry_points(fc.at)
    if path is None:
        if default is None:
            raise SystemExit("No default q-path for this lattice. Give one with coordinates, e.g.\n"
                             "  --path \"G:0,0,0 X:1/2,0,0 M:1/2,1/2,0 G\"")
        path = 'G M K G' if fc.nr[2] == 1 and 'H' in known else default
        print("q-path: " + path)

    def number(x):
        num, _, den = x.partition('/')
        return float(num) / float(den or 1)

    known = dict(known, G=[0, 0, 0])
    branches = []
    for part in path.split('|'):
        pts = []
        for word in part.split():
            name, _, xyz = word.partition(':')
            if xyz:
                known[name] = [number(x) for x in xyz.split(',')]
            elif name.startswith('-') and name not in known and name[1:] in known:
                known[name] = [-x for x in known[name[1:]]]      # -K is minus K
            if name not in known or len(known[name]) != 3:
                raise SystemExit("q-path: I need three coordinates for '{0}', "
                                 "e.g. {0}:1/2,0,0".format(name))
            pts.append((r'$\mathbf{\Gamma}$' if name in ('G', 'Gamma') else name,
                        np.array(known[name], dtype=float)))
        if len(pts) < 2:
            raise SystemExit("q-path: every part between '|' needs at least two points.")
        branches.append(pts)
    return branches


def read_qe_ifc(filename, path=None, npoints=101, asr='crystal', loto_2d=False):
    '''
    Same return values as read_ph_yaml, but starting from a q2r.x file.
    '''
    fc    = QEForceConstants(filename, asr=asr, loto_2d=loto_2d)
    Bcell = fc.bg / (fc.alat * BOHR)                     # 1/Angstrom, no 2pi, as in phonopy

    dists, freqs, qpoints, segments, labels, eigvec = [], [], [], [], [], []
    x0 = 0.0
    for pts in parse_path(path, fc):
        if labels:
            labels[-1] += '|' + pts[0][0]
        else:
            labels.append(pts[0][0])
        for (_, q0), (name, q1) in zip(pts[:-1], pts[1:]):
            length = np.linalg.norm((q1 - q0) @ Bcell)
            for t in np.linspace(0.0, 1.0, npoints):
                q = q0 + t * (q1 - q0)
                w, e = fc.phonon(q, direction=q1 - q0)
                freqs.append(w)
                eigvec.append(np.stack([e.real, e.imag], axis=-1))
                qpoints.append(q)
                dists.append(x0 + t * length)
            x0 += length
            segments.append(npoints)
            labels.append(name)

    return (Bcell, np.array(dists), np.array(freqs), np.array(qpoints),
            segments, labels, eigvec)


def average_degenerate(freq, J, tol=1.0e-3):
    '''
    Replace J by its mean within every group of degenerate modes (tol in THz).

    Eigenvectors of degenerate modes are only defined up to a rotation among
    themselves, so the individual J values are arbitrary. Their mean is not.
    '''
    J = J.copy()
    for iq in range(freq.shape[0]):
        order  = np.argsort(freq[iq])
        breaks = np.where(np.diff(freq[iq][order]) > tol)[0] + 1
        for group in np.split(order, breaks):
            J[:, iq, group] = J[:, iq, group].mean(axis=1, keepdims=True)
    return J


def read_phonons(p):
    '''
    Pick the reader from the content of the input file.
    '''
    if is_qe_ifc(p.yaml):
        if getattr(p, 'qe_data', None) is None:          # used twice: plot and data files
            p.qe_data = read_qe_ifc(p.yaml, p.path, p.npoints, p.asr, p.loto_2d)
        return p.qe_data
    return read_ph_yaml(p.yaml)


def pam_plot(p):
    '''
    '''
    ############################################################
    # the phonon band
    Bcell, D1, F1, Q1, B1, L1, E1 = read_phonons(p)

    assert E1, "PHONON EIGENVECTORs MUST NOT BE EMPTY!"
    E1 = np.asarray(E1)
    E1 = E1[...,0] + 1j*E1[...,1]
    nqpts, nbnds, natoms, _ = E1.shape

    Jxyz = phonon_angular_momentum(F1, E1, p.temperature)
    if p.avg_degenerate:
        Jxyz = average_degenerate(F1, Jxyz)

    

    ############################################################
    if p.direction == 'a':
        nsubs = 3
    else:
        nsubs = 1

    if p.figsize is None:
        if nsubs == 1:
            p.figsize = (6, 7)
        else:
            p.figsize = (6.4, 9.0) if p.layout == 'v' else (12.0, 4.8)
      
      
    ############################################################
    # PLOT FORMATTING PARAMETERS
    ############################################################

    # Font settings
    FONT_FAMILY = 'DejaVu Sans'
    FONT_SIZE = 16
    LABEL_SIZE = 18
    TICK_SIZE = 15
    COLORBAR_SIZE = 13

    # Font thickness
    FONT_WEIGHT = 'bold'       # 'normal' or 'bold'

    # Axis frame (spines)
    FRAME_WIDTH = 1.8

    # Tick settings
    TICK_WIDTH = 1.8
    TICK_LENGTH = 6
    MINOR_TICK_WIDTH = 1.2
    MINOR_TICK_LENGTH = 3

    # Phonon dispersion line
    PHONON_LINE_WIDTH = 1.0

    # PAM colormap line
    PAM_LINE_WIDTH = 2.5

    # Zero-frequency reference line
    ZERO_LINE_WIDTH = 1.0

    # High-symmetry vertical lines
    SYMMETRY_LINE_WIDTH = 0.8

    # Colorbar frame
    COLORBAR_FRAME_WIDTH = 1.5

    ############################################################

    mpl.rcParams.update({
        'font.family': FONT_FAMILY,
        'font.size': FONT_SIZE,
        'font.weight': FONT_WEIGHT,

        'axes.labelsize': LABEL_SIZE,
        'axes.labelweight': FONT_WEIGHT,

        'xtick.labelsize': TICK_SIZE,
        'ytick.labelsize': TICK_SIZE,

        'axes.linewidth': FRAME_WIDTH,

        'mathtext.fontset': 'stix',

        'figure.dpi': 200,
        'savefig.dpi': 600,
    })
      
      
      
      
      
    fig = plt.figure(
        figsize=p.figsize,
        dpi=200,
    )

    if p.layout == 'v':
        layout = np.arange(nsubs, dtype=int).reshape((-1, 1))
    else:
        layout = np.arange(nsubs, dtype=int).reshape((1, -1))

    axes   = fig.subplot_mosaic(
        layout,
        empty_sentinel=-1,
        gridspec_kw=dict(
            # height_ratios= [1.0],
            # width_ratios=[1, 1.0],
            # hspace=0.05,
            # wspace=0.06,
        )
    )
    axes = np.array([ax for ax in axes.values()])

    caxs = []
    for ii in range(nsubs):
        ax = axes[ii]
        for spine in ax.spines.values():
           spine.set_linewidth(FRAME_WIDTH)
           spine.set_color('black')
        divider = make_axes_locatable(ax)
        if p.layout == 'v':
            ax_cbar = divider.append_axes('right', size='2%', pad=0.04)
        else:
            ax_cbar = divider.append_axes('top', size='4%', pad=0.03)
        caxs.append(ax_cbar)

    pam_cmaps = [
        "PiYG", 'PuOr', "seismic"
    ]
    ############################################################
    for ii in range(nsubs):
        ax = axes[ii]
        for spine in ax.spines.values():
           spine.set_linewidth(FRAME_WIDTH)
           spine.set_color('black')
        if p.direction == 'a':
            which_j = ii
        else:
            which_j = 'xyz'.index(p.direction)

        ax.axhline(y=0, ls='-', lw=0.5, color='k', alpha=0.6)

        norm = mpl.colors.Normalize(vmin=Jxyz[which_j].min(), vmax=Jxyz[which_j].max())
        s_m = mpl.cm.ScalarMappable(cmap=pam_cmaps[which_j], norm=norm)
        s_m.set_array([Jxyz[which_j]])

        for jj in range(0, F1.shape[1]):
            ik = 0
            for nseg in B1:
                x = D1[ik:ik+nseg]
                y = F1[ik:ik+nseg, jj]
                z = Jxyz[which_j,ik:ik+nseg, jj]

        
                if p.plt_type == 'colormap':
                    ax.plot(
                        x, y,
                        lw=PHONON_LINE_WIDTH, color='black',
                    )

                    points = np.array([x, y]).T.reshape(-1, 1, 2)
                    segments = np.concatenate([points[:-1], points[1:]], axis=1)
                    lc = LineCollection(segments,
                                        colors=[s_m.to_rgba(ww)
                                                for ww in (z[1:] + z[:-1])/2.]
                                        )
                    lc.set_linewidth(2.0)
                    lc.set_alpha(0.8)
                    lc.set_linewidth(2.0)
                    ax.add_collection(lc)
                else:
                    ax.plot(
                        x, y,
                        lw=PHONON_LINE_WIDTH, color='black',
                    )

                ik += nseg

        if p.plt_type == 'scatter':
            sca = ax.scatter(
                np.tile(D1, (nbnds, 1)).T,
                F1,
                s=np.abs(np.abs(Jxyz[which_j])*20),
                c=Jxyz[which_j],
                cmap=pam_cmaps[which_j],
                vmin=Jxyz[which_j].min(),
                vmax=Jxyz[which_j].max(),
            )


        for jj in np.cumsum(B1)[:-1]:
            ax.axvline(
                x=D1[jj], ls='--',
                color='gray', alpha=0.8, lw=0.5
            )

        ax.grid('off', ls='', lw=0.5, color='gray', alpha=0.5)

        ax.set_xlim(D1.min(), D1.max())
        ax.set_xticks(D1[np.r_[[0], np.cumsum(B1)-1]])
        if L1:
            if L1:
               ax.set_xticklabels(
                         L1,
                         fontsize=LABEL_SIZE,
                         fontweight='bold')

        if p.layout == 'h' and ii <= 0:
            ax.set_ylabel(
                   'Frequency (THz)',
                   fontsize=LABEL_SIZE,
                   fontweight='bold',
                   labelpad=8)
        elif p.layout == 'v':
            ax.set_ylabel(
                   'Frequency (THz)',
                   fontsize=LABEL_SIZE,
                   fontweight='bold',
                   labelpad=8)
        else:
            pass

        cbar = plt.colorbar(
            s_m, cax=caxs[ii],
            extend='both', shrink=0.5,
            orientation='vertical' if p.layout == 'v' else 'horizontal',
        )
        cbar.ax.tick_params(which='both', labelsize='small')

        if p.layout == 'h':
            cbar.ax.xaxis.set_ticks_position('top') 
            cbar.ax.xaxis.set_label_position('top') 
            cbar.ax.set_xlabel(r'$J_{}\,/\,\hbar$'.format('xyz'[which_j]))
            

        if p.layout == 'v':
            cbar.ax.text(1.60, 1.02, r'$J_{}\,/\,\hbar$'.format('xyz'[which_j]),
                    ha="left",
                    va="bottom",
                    # fontsize='small',
                    # family='monospace',
                    fontweight='bold',
                    transform=cbar.ax.transAxes,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.5, lw=0.5)
            )


    plt.tight_layout(pad=1.0)
    plt.savefig(p.figname)
    #plt.show()

############################################################

def parse_cml_args(cml):
    '''
    CML parser.
    '''
    arg = argparse.ArgumentParser(add_help=True)

    arg.add_argument('-i', dest='yaml', action='store', type=str,
                     default='band.yaml',
                     help='phonopy band.yaml (with eigenvectors) or Quantum ESPRESSO q2r.x force constants.')

    arg.add_argument('--path', dest='path', action='store', type=str,
                     default=None,
                     help='QE only. q-path, e.g. "G M K G A | L M" or "G:0,0,0 X:1/2,0,0 G". '
                          'A minus sign gives the opposite point, e.g. "-K G K". '
                          'Coordinates are in units of the reciprocal lattice vectors.')

    arg.add_argument('--npoints', dest='npoints', action='store', type=int,
                     default=101,
                     help='QE only. Number of q-points per path segment.')

    arg.add_argument('--asr', dest='asr', action='store', type=str,
                     default='crystal', choices=['no', 'simple', 'crystal'],
                     help='QE only. Acoustic sum rule, as in matdyn.x.')

    arg.add_argument('--avg-degenerate', dest='avg_degenerate', action='store_true',
                     help='Average the PAM within degenerate modes, where the individual '
                          'values are arbitrary. Works for both input formats.')

    arg.add_argument('--loto-2d', dest='loto_2d', action='store_true',
                     help='QE only. Use if q2r.x was run with loto_2d=.true.')

    arg.add_argument('-t', dest='temperature', action='store', type=float,
                     default=0,
                     help='The temperature, default to 0K.')

    arg.add_argument('-d', dest='direction', action='store', type=str,
                     default='a', choices=['x', 'y', 'z', 'a'],
                     help='One or all the components of the PAM.')

    arg.add_argument('-s', '--figsize', dest='figsize', nargs = 2, action='store', type=float,
                     default=None,
                     help='Figure size of the output image.')

    arg.add_argument('-o', dest='figname', action='store', type=str,
                     default='pam.png',
                     help='Output figure name.')

    arg.add_argument('--plt-type', dest='plt_type', action='store', type=str,
                     default='scatter', choices=['scatter', 'colormap'],
                     help='How to render the plot.')

    arg.add_argument('--layout', dest='layout', action='store', type=str,
                     default='v', choices=['h', 'v'],
                     help='Layout of the subfigures.')

    return arg.parse_args(cml)

def main(cml):
    p = parse_cml_args(cml)

    pam_plot(p)
    write_data(p)

#def main2():
    #temp = temp_gradient(300)
    #print(temp)

if __name__ == "__main__":
    #main2()
    main(sys.argv[1:])
