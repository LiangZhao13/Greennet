"""
Classic Physical Baseline: Range-Independent Finite-Difference Normal-Mode (FD-NM)
Acoustic Waveguide Solver for the official SWellEx-96 environment.

Solves the depth-separated Sturm-Liouville eigenvalue problem:
    d/dz (1/rho(z) d psi/dz) + (k^2(z) - k_n^2) / rho(z) psi = 0
with pressure-release surface psi(0) = 0 and deep basement truncation,
plus first-order perturbation attenuation alpha_n from sediment/mudstone absorption.

Supports:
  - Vertical grid convergence testing (dz = 1.0, 0.5, 0.25 m)
  - Perturbed waveguide parameters (water_depth, dc_water, dc_sed)
  - 3D VLA tilt (tilt_x_deg, tilt_y_deg) producing azimuth-dependent apparent tilt along track
  - Tow-cable horizontal layback along ship heading
"""
import time
import numpy as np
from scipy.linalg import eigh_tridiagonal


class SwellEx96NormalModeSolver:
    """Finite-difference Sturm-Liouville normal-mode solver (FD-NM) for SWellEx-96."""

    def __init__(
        self,
        ssp_z: np.ndarray,
        ssp_c: np.ndarray,
        water_depth: float = 216.5,
        dz: float = 1.0,
        z_max: float = 420.0,
        dc_water: float = 0.0,
        dc_sed: float = 0.0,
    ):
        self.water_depth = float(water_depth)
        self.dz = float(dz)
        self.z_max = float(z_max)
        self.dc_water = float(dc_water)
        self.dc_sed = float(dc_sed)

        # Interior grid z = dz, 2*dz, ..., z_max - dz (z=0 has psi=0)
        self.z = np.arange(dz, z_max, dz, dtype=np.float64)
        self.nz = len(self.z)

        # Build official SWellEx-96 waveguide profiles (with optional calibration offsets)
        self.c = np.zeros_like(self.z)
        self.rho = np.zeros_like(self.z)
        self.alpha_db_kmhz = np.zeros_like(self.z)  # dB / (km * Hz)

        # Water column: 0 .. water_depth
        m_w = self.z <= self.water_depth
        self.c[m_w] = np.interp(self.z[m_w], ssp_z, ssp_c) + self.dc_water
        self.rho[m_w] = 1.0
        self.alpha_db_kmhz[m_w] = 0.0

        # Sediment: water_depth .. water_depth + 23.5 m
        z_sed_bot = self.water_depth + 23.5
        m_s = (self.z > self.water_depth) & (self.z <= z_sed_bot)
        frac_s = (self.z[m_s] - self.water_depth) / 23.5
        self.c[m_s] = 1572.368 + frac_s * (1593.016 - 1572.368) + self.dc_sed
        self.rho[m_s] = 1.76
        self.alpha_db_kmhz[m_s] = 0.2

        # Mudstone: z_sed_bot .. z_max (top 1881 m/s, linear gradient to 3245 m/s over 800 m)
        m_m = self.z > z_sed_bot
        frac_m = np.clip((self.z[m_m] - z_sed_bot) / 800.0, 0.0, 1.0)
        self.c[m_m] = 1881.0 + frac_m * (3245.0 - 1881.0) + self.dc_sed
        self.rho[m_m] = 2.06
        self.alpha_db_kmhz[m_m] = 0.06

        # Symmetric tridiagonal operator via flux-conservative harmonic-averaged 1/rho
        a = 1.0 / self.rho
        a_half = np.zeros(self.nz + 1, dtype=np.float64)
        a_half[0] = a[0]
        a_half[1:-1] = 2.0 * a[:-1] * a[1:] / (a[:-1] + a[1:])
        a_half[-1] = a[-1]

        self._a = a
        self._sqrt_a = np.sqrt(a)
        self._diag_lap = -(a_half[:-1] + a_half[1:]) / (dz * dz * a)
        self._off_lap = a_half[1:-1] / (dz * dz * np.sqrt(a[:-1] * a[1:]))
        self._mode_cache = {}

    def solve_modes(self, freq_hz: float):
        """Solve trapped normal modes for frequency freq_hz (Hz). Cached per frequency."""
        f_key = round(float(freq_hz), 3)
        if f_key in self._mode_cache:
            return self._mode_cache[f_key]

        omega = 2.0 * np.pi * freq_hz
        k_z = omega / self.c
        k2 = k_z ** 2
        diag = self._diag_lap + k2
        off = self._off_lap

        k2_min = (omega / 2100.0) ** 2
        k2_max = (omega / (self.c.min() - 5.0)) ** 2

        evals, evecs = eigh_tridiagonal(diag, off, select="v", select_range=(k2_min, k2_max))
        order = np.argsort(evals)[::-1]
        evals = evals[order]
        evecs = evecs[:, order]

        u_norm = evecs / np.sqrt(self.dz)
        psi = u_norm / self._sqrt_a[:, None]  # (nz, n_modes)

        kn_real = np.sqrt(np.maximum(evals, 1e-12))
        alpha_np_m = self.alpha_db_kmhz * (freq_hz / (1000.0 * 8.685889638))
        w_att = (k_z * alpha_np_m)[:, None] * (u_norm ** 2) * self.dz
        kn_imag = np.sum(w_att, axis=0) / kn_real
        kn = kn_real + 1j * kn_imag

        self._mode_cache[f_key] = (kn, psi)
        return kn, psi

    def _interp_psi(self, psi: np.ndarray, zq: np.ndarray) -> np.ndarray:
        z_grid = np.concatenate([[0.0], self.z])
        psi_grid = np.vstack([np.zeros((1, psi.shape[1])), psi])
        idx = np.clip(np.asarray(zq, dtype=np.float64) / self.dz, 0.0, len(z_grid) - 1.0001)
        i0 = np.floor(idx).astype(int)
        w = (idx - i0)[:, None]
        return (1.0 - w) * psi_grid[i0] + w * psi_grid[i0 + 1]

    def green_function(self, r_m: np.ndarray, z_s: np.ndarray, z_r: np.ndarray, freq_hz: float) -> np.ndarray:
        """Compute complex Green's function G(r, z_s, z_r; f) (e^{+i k_n r} convention)."""
        kn, psi = self.solve_modes(freq_hz)
        r_m = np.atleast_1d(np.asarray(r_m, dtype=np.float64))
        z_s = np.atleast_1d(np.asarray(z_s, dtype=np.float64))
        z_r = np.atleast_1d(np.asarray(z_r, dtype=np.float64))
        n_pts = max(len(r_m), len(z_s), len(z_r))
        if len(r_m) == 1:
            r_m = np.full(n_pts, r_m[0])
        if len(z_s) == 1:
            z_s = np.full(n_pts, z_s[0])
        if len(z_r) == 1:
            z_r = np.full(n_pts, z_r[0])

        psi_s = self._interp_psi(psi, z_s)
        psi_r = self._interp_psi(psi, z_r)
        r_safe = np.maximum(r_m, 1.0)[:, None]
        phase = np.exp(1j * (kn[None, :] * r_safe + np.pi / 4.0))
        amp = 1.0 / np.sqrt(8.0 * np.pi * kn[None, :] * r_safe)
        return np.sum(psi_s * psi_r * amp * phase, axis=1)

    def replica_grid(self, r_grid: np.ndarray, z_s_grid: np.ndarray, z_r_arr: np.ndarray, freq_hz: float) -> np.ndarray:
        """Compute vertical-VLA replica matrix of shape (len(r_grid), len(z_s_grid), len(z_r_arr))."""
        kn, psi = self.solve_modes(freq_hz)
        psi_s = self._interp_psi(psi, z_s_grid)  # (Nz, M)
        psi_r = self._interp_psi(psi, z_r_arr)   # (E, M)
        r_safe = np.maximum(np.asarray(r_grid, dtype=np.float64), 1.0)[:, None]
        prop = np.exp(1j * (kn[None, :] * r_safe + np.pi / 4.0)) / np.sqrt(8.0 * np.pi * kn[None, :] * r_safe)
        rep = np.einsum("rm,zm,em->rze", prop, psi_s, psi_r, optimize=True)
        return rep.astype(np.complex64)

    def replica_3d_vla(
        self,
        x_s: np.ndarray,
        y_s: np.ndarray,
        z_s_grid: np.ndarray,
        vla_depths: np.ndarray,
        freq_hz: float,
        tilt_x_deg: float = 0.0,
        tilt_y_deg: float = 0.0,
        z_anchor: float = 212.25,
        outgoing_rfft: bool = True,
    ) -> np.ndarray:
        """
        Compute 3D replica matrix accounting for fixed 3D VLA tilt (tilt_x_deg, tilt_y_deg),
        which naturally induces azimuth-dependent apparent tilt along the source track.
        Returns shape (Nt, Nz, E) complex64.
        """
        kn, psi = self.solve_modes(freq_hz)
        x_s = np.asarray(x_s, dtype=np.float64)
        y_s = np.asarray(y_s, dtype=np.float64)
        vla_depths = np.asarray(vla_depths, dtype=np.float64)

        h_el = z_anchor - vla_depths  # height above bottom anchor (E,)
        sx = np.sin(np.deg2rad(tilt_x_deg))
        sy = np.sin(np.deg2rad(tilt_y_deg))
        cz = np.sqrt(max(1.0 - sx * sx - sy * sy, 0.5))

        dx_el = h_el * sx
        dy_el = h_el * sy
        z_el_eff = z_anchor - h_el * cz

        psi_s = self._interp_psi(psi, z_s_grid)  # (Nz, M)
        psi_r = self._interp_psi(psi, z_el_eff)  # (E, M)

        # Exact horizontal range from each source position (Nt,) to each tilted element (E,)
        r_te = np.sqrt((x_s[:, None] - dx_el[None, :]) ** 2 + (y_s[:, None] - dy_el[None, :]) ** 2 + 1.0)  # (Nt, E)
        r_te = np.maximum(r_te, 1.0)

        # (Nt, E, M)
        kr = r_te[:, :, None] * kn[None, None, :]
        prop = np.exp(1j * (kr + np.pi / 4.0)) / np.sqrt(8.0 * np.pi * kr)
        # Contract over M: (Nt, E, M) x (Nz, M) x (E, M) -> (Nt, Nz, E)
        # Pre-multiply prop * psi_r[None, :, :] -> (Nt, E, M) then tensordot with psi_s (Nz, M)
        prop_r = prop * psi_r[None, :, :]
        rep = np.einsum("tem,zm->tze", prop_r, psi_s, optimize=True)
        if outgoing_rfft:
            rep = np.conj(rep)
        return rep.astype(np.complex64)


def apply_tow_layback(x_s: np.ndarray, y_s: np.ndarray, layback_m: float):
    """Shift GPS ship coordinates backward along instantaneous heading by layback_m."""
    if abs(layback_m) < 1e-6:
        return x_s.copy(), y_s.copy()
    dx = np.gradient(x_s)
    dy = np.gradient(y_s)
    norm = np.hypot(dx, dy) + 1e-8
    vx = dx / norm
    vy = dy / norm
    return x_s - layback_m * vx, y_s - layback_m * vy
