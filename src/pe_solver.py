"""
Independent Wide-Angle Split-Step Padé Parabolic Equation (PE) Reference Solver (2D & 3D).

Implements:
  1. WideAnglePE2D: Cylindrical Wide-Angle Split-Step Padé-(2,2) PE (Collins 1993) with:
       - Self-adjoint density-weighted vertical operator rho * d/dz((1/rho) d/dz)
       - Energy-conserving variable u = psi / sqrt(rho) across range-dependent bathymetry steps
       - Wide-angle Greene starter (accurate to ~45-55 deg, > 33.6 deg critical angle)
       - Smooth absorbing bottom sponge layer
  2. WideAnglePE3D: Cylindrical 3D Split-Step Padé + Periodic Crank-Nicolson Azimuthal Coupling PE
     capturing BOTH full vertical mode coupling AND 3D horizontal refraction / azimuthal diffraction
     via (1 / (2 k0 r^2)) d^2/dtheta^2.

Includes built-in verification:
  - Grid convergence check across (dr, dz) refinements
  - PE numerical reciprocity audit G_PE(s -> r) vs G_PE(r -> s) across flat, sloping, and seamount
  - Cross-check against FD-NM on the flat layered waveguide.
"""
import math
import time
import numpy as np
from scipy.linalg import solve_banded


def pade22_coeffs():
    """
    Exact 2-term Padé-(2,2) coefficients for sqrt(1 + X) - 1 ≈ sum_{j=1}^2 (a_j X) / (1 + b_j X)
    (Collins 1993, JASA 93(4), Eq. 6-7):
      a_j = (2 / (2n + 1)) * sin^2(j * pi / (2n + 1))
      b_j = cos^2(j * pi / (2n + 1)),  for n = 2, j = 1, 2.
    """
    n = 2
    denom = 2 * n + 1
    a = [2.0 / denom * math.sin(j * math.pi / denom) ** 2 for j in range(1, n + 1)]
    b = [math.cos(j * math.pi / denom) ** 2 for j in range(1, n + 1)]
    return a, b


def build_tridiag_X(z_grid, c_prof, rho_prof, alpha_db_wl, freq_hz, c0=1500.0):
    """
    Build tridiagonal vertical operator X = (1/k0^2) * [sqrt(rho) d/dz((1/rho) d/dz(sqrt(rho) u)) + k^2 - k0^2]
    in the energy-conserving symmetrized variable u = psi / sqrt(rho) (interior nodes z_1..z_{N-1},
    with Dirichlet BC u(0)=0 and u(z_max)=0).
    Returns (lower, diag, upper) of shape (Nz,) complex128, where X is strictly symmetric!
    """
    dz = float(z_grid[1] - z_grid[0])
    k0 = 2.0 * math.pi * freq_hz / c0
    # Complex wavenumber k(z) = (2*pi*f/c) * (1 + i * alpha / (40*pi*log10(e)))
    eta = alpha_db_wl / (40.0 * math.pi * math.log10(math.e))
    k_c = (2.0 * math.pi * freq_hz / c_prof) * (1.0 + 1j * eta)

    # Half-grid harmonic inverse density for symmetric discretization of d/dz((1/rho) d/dz)
    inv_rho_half = 2.0 / (rho_prof[:-1] + rho_prof[1:])  # length Nz-1
    # Pad boundaries for interior nodes 1..Nz-1 (we drop node 0 which is z=0 Dirichlet)
    # Interior indices i = 0..M-1 correspond to z_grid[1..Nz-1]
    z_int = z_grid[1:]
    M = len(z_int)
    rho_int = rho_prof[1:]
    sqrt_rho = np.sqrt(rho_int)
    k_int = k_c[1:]

    # Interface i-1/2 (between z_grid[i] and z_grid[i+1]) and i+1/2 (between z_grid[i+1] and z_grid[i+2])
    ir_minus = inv_rho_half[:M]            # len M (includes interface 0-1)
    ir_plus = np.empty(M, dtype=np.float64)
    ir_plus[:-1] = inv_rho_half[1:M]
    ir_plus[-1] = 1.0 / rho_prof[-1]

    inv_k0_dz2 = 1.0 / (k0 * k0 * dz * dz)
    # Symmetric operator in u = psi/sqrt(rho):
    # (X u)_i = (1/k0^2) * [ (1/dz^2) * (sqrt(rho_i) * ir_minus[i] * sqrt(rho_{i-1}) u_{i-1}
    #                                  - rho_i * (ir_minus[i] + ir_plus[i]) u_i
    #                                  + sqrt(rho_i) * ir_plus[i] * sqrt(rho_{i+1}) u_{i+1})
    #                        + (k_i^2 - k0^2) u_i ]
    diag = (-rho_int * (ir_minus + ir_plus)) * inv_k0_dz2 + (k_int * k_int - k0 * k0) / (k0 * k0)
    off = (sqrt_rho[:-1] * ir_plus[:-1] * sqrt_rho[1:]) * inv_k0_dz2
    return off, diag, off


class WideAnglePE2D:
    """
    2D Cylindrical Wide-Angle Split-Step Padé-(2,2) PE Solver.
    Supports arbitrary 1D range-dependent bathymetry H(r) and SWellEx-96 SSP.
    """

    def __init__(
        self,
        ssp_z: np.ndarray,
        ssp_c: np.ndarray,
        z_max: float = 420.0,
        dz: float = 1.0,
        dr: float = 5.0,
        c_bottom: float = 1800.0,
        rho_bottom: float = 1.8,
        alpha_bottom_db_wl: float = 0.2,
        c0: float = 1500.0,
    ):
        self.ssp_z = np.asarray(ssp_z, dtype=np.float64)
        self.ssp_c = np.asarray(ssp_c, dtype=np.float64)
        self.z_max = float(z_max)
        self.dz = float(dz)
        self.dr = float(dr)
        self.c_bottom = float(c_bottom)
        self.rho_bottom = float(rho_bottom)
        self.alpha_bottom_db_wl = float(alpha_bottom_db_wl)
        self.c0 = float(c0)
        self.z_grid = np.arange(0.0, self.z_max + 0.5 * self.dz, self.dz, dtype=np.float64)
        self.z_int = self.z_grid[1:]
        self.M = len(self.z_int)
        self.a_pade, self.b_pade = pade22_coeffs()

        # Precompute water SSP on z_grid and bottom sponge attenuation
        self.c_water_grid = np.interp(self.z_grid, self.ssp_z, self.ssp_c)
        sponge_start = self.z_max - 100.0
        self.sponge_alpha = np.where(
            self.z_grid > sponge_start,
            8.0 * ((self.z_grid - sponge_start) / 100.0) ** 2,
            0.0,
        )

    def _profile_at_depth(self, H: float):
        # Smooth 1-grid-cell transition at water-sediment interface for grid-convergent bathymetry
        w_bot = 0.5 * (1.0 + np.tanh((self.z_grid - H) / (0.6 * self.dz)))
        c_prof = (1.0 - w_bot) * self.c_water_grid + w_bot * self.c_bottom
        rho_prof = (1.0 - w_bot) * 1.0 + w_bot * self.rho_bottom
        alpha_prof = w_bot * self.alpha_bottom_db_wl + self.sponge_alpha
        return c_prof, rho_prof, alpha_prof

    def _greene_starter(self, zs: float, freq_hz: float, H0: float):
        """
        Greene wide-angle Gaussian starter with image source at -zs to satisfy u(0)=0
        and exact normalization matching cylindrical Green's function (1/sqrt(r)).
        """
        k0 = 2.0 * math.pi * freq_hz / self.c0
        z = self.z_int
        def g_src(dz_s):
            k2z2 = (k0 * dz_s) ** 2
            return np.sqrt(k0) * (1.4467 - 0.4201 * k2z2) * np.exp(-k2z2 / 3.0512)
        psi0 = (g_src(z - zs) - g_src(z + zs)).astype(np.complex128)
        _, rho0, _ = self._profile_at_depth(H0)
        u0 = psi0 / np.sqrt(rho0[1:])
        return u0

    def _pade_step_factors(self, H: float, freq_hz: float, dr: float):
        c_prof, rho_prof, alpha_prof = self._profile_at_depth(H)
        off, diag, _ = build_tridiag_X(self.z_grid, c_prof, rho_prof, alpha_prof, freq_hz, self.c0)
        k0 = 2.0 * math.pi * freq_hz / self.c0
        factors = []
        for aj, bj in zip(self.a_pade, self.b_pade):
            # Crank-Nicolson factorization of exp(i k0 dr * (a_j X)/(1 + b_j X)):
            # (1 + (b_j - 0.5*i*k0*dr*a_j) X) u^{n+1} = (1 + (b_j + 0.5*i*k0*dr*a_j) X) u^n
            c_lhs = bj - 0.5j * k0 * dr * aj
            c_rhs = bj + 0.5j * k0 * dr * aj
            ab = np.zeros((3, self.M), dtype=np.complex128)
            ab[0, 1:] = c_lhs * off
            ab[1, :] = 1.0 + c_lhs * diag
            ab[2, :-1] = c_lhs * off
            factors.append((ab, c_rhs, off, diag))
        return factors, np.sqrt(rho_prof[1:])

    @staticmethod
    def _apply_step(u, factors):
        for ab, c_rhs, off, diag in factors:
            rhs = (1.0 + c_rhs * diag) * u
            rhs[:-1] += (c_rhs * off) * u[1:]
            rhs[1:] += (c_rhs * off) * u[:-1]
            u = solve_banded((1, 1), ab, rhs, overwrite_ab=False, overwrite_b=True, check_finite=False)
        return u

    def march_2d(self, zs: float, freq_hz: float, r_max: float, H_fn, r_eval=None):
        """
        March 2D wide-angle PE from r=0 to r_max along bathymetry H_fn(r).
        Returns:
          r_grid: (Nr,) ranges (excluding r=0)
          p_field: (Nr, M) complex pressure G_PE(r, z_int) = (psi / sqrt(r)) * exp(i k0 r)
        """
        n_steps = int(math.ceil(r_max / self.dr))
        k0 = 2.0 * math.pi * freq_hz / self.c0
        H0 = float(H_fn(0.0))
        u = self._greene_starter(zs, freq_hz, H0)

        r_list = []
        p_list = []
        last_H = None
        last_factors = None
        last_sqrt_rho = None

        for step in range(1, n_steps + 1):
            r_mid = (step - 0.5) * self.dr
            r_cur = step * self.dr
            H_mid = float(H_fn(r_mid))
            # Cache factors when bathymetry is flat or changed by < 0.05 m
            if last_H is None or abs(H_mid - last_H) > 0.05:
                last_factors, last_sqrt_rho = self._pade_step_factors(H_mid, freq_hz, self.dr)
                last_H = H_mid
            u = self._apply_step(u, last_factors)
            if r_eval is None:
                psi = u * last_sqrt_rho
                p = (psi / math.sqrt(r_cur)) * np.exp(1j * k0 * r_cur)
                r_list.append(r_cur)
                p_list.append(p)
        return np.array(r_list, dtype=np.float64), np.array(p_list, dtype=np.complex128)

    def eval_green_pairs_from_source(self, xs, ys, zs, xr_arr, yr_arr, zr_arr, freq_hz, H_xy_fn):
        """
        March PE from a single 2D/3D source (xs, ys, zs) along each unique receiver azimuth or
        along the 1D x-axis (for 2D scenarios where H depends only on x).
        For 2D x-only scenarios, we march in +x and -x only TWICE per (xs, zs, f) and interpolate!
        """
        dx = xr_arr - xs
        r_arr = np.abs(dx)
        out = np.zeros(len(xr_arr), dtype=np.complex128)
        for sign in (+1.0, -1.0):
            mask = (dx >= 0) if sign > 0 else (dx < 0)
            if not np.any(mask):
                continue
            r_max = float(np.max(r_arr[mask])) + 2.0 * self.dr
            r_grid, p_field = self.march_2d(zs, freq_hz, r_max, lambda r, s=sign: H_xy_fn(xs + s * r))
            # Bilinear interpolation in (r, z)
            r_q = r_arr[mask]
            z_q = zr_arr[mask]
            ir = np.clip(np.searchsorted(r_grid, r_q) - 1, 0, len(r_grid) - 2)
            iz = np.clip(np.searchsorted(self.z_int, z_q) - 1, 0, self.M - 2)
            wr = (r_q - r_grid[ir]) / (r_grid[ir + 1] - r_grid[ir] + 1e-12)
            wz = (z_q - self.z_int[iz]) / (self.z_int[iz + 1] - self.z_int[iz] + 1e-12)
            val = (
                (1 - wr) * (1 - wz) * p_field[ir, iz]
                + wr * (1 - wz) * p_field[ir + 1, iz]
                + (1 - wr) * wz * p_field[ir, iz + 1]
                + wr * wz * p_field[ir + 1, iz + 1]
            )
            out[mask] = val
        return out


class WideAnglePE3D(WideAnglePE2D):
    """
    Independent 3D Cylindrical Wide-Angle Split-Step Padé + Azimuthal-Coupled PE Solver.
    Marches full 3D complex field U(theta, z) outward from a source (xs, ys, zs) on a polar grid
    (r, theta, z) with periodic Crank-Nicolson azimuthal diffraction operator:
      (I - i*dr/(4*k0*r^2) D_theta2) U^{n+1} = (I + i*dr/(4*k0*r^2) D_theta2) U^n
    capturing BOTH full vertical mode coupling AND 3D horizontal refraction around 3D terrain!
    """

    def __init__(self, ssp_z, ssp_c, n_theta: int = 72, z_max: float = 380.0, dz: float = 1.5, dr: float = 8.0, **kwargs):
        super().__init__(ssp_z, ssp_c, z_max=z_max, dz=dz, dr=dr, **kwargs)
        self.n_theta = int(n_theta)
        self.dtheta = 2.0 * math.pi / self.n_theta
        self.thetas = np.linspace(0.0, 2.0 * math.pi, self.n_theta, endpoint=False)
        self.cos_th = np.cos(self.thetas)
        self.sin_th = np.sin(self.thetas)
        # Eigenvalues of periodic 2nd-order finite-difference D_theta2 for exact FFT azimuthal Crank-Nicolson!
        m_idx = np.fft.fftfreq(self.n_theta, d=1.0 / self.n_theta)
        self.eig_dth2 = -4.0 * (np.sin(math.pi * m_idx / self.n_theta) ** 2) / (self.dtheta ** 2)

    def march_3d(self, xs: float, ys: float, zs: float, freq_hz: float, r_max: float, H_xy_fn):
        """
        March 3D PE from (xs, ys, zs) to r_max across all n_theta azimuths simultaneously.
        Uses exact FFT diagonalization of the periodic azimuthal Crank-Nicolson operator!
        Returns:
          r_grid: (Nr,)
          p_3d: (Nr, N_theta, M) complex64 (to keep memory compact)
        """
        n_steps = int(math.ceil(r_max / self.dr))
        k0 = 2.0 * math.pi * freq_hz / self.c0
        H0 = float(H_xy_fn(xs, ys))
        u0 = self._greene_starter(zs, freq_hz, H0)
        # U shape: (N_theta, M)
        U = np.broadcast_to(u0[None, :], (self.n_theta, self.M)).copy()

        r_grid = np.arange(1, n_steps + 1, dtype=np.float64) * self.dr
        p_3d = np.empty((n_steps, self.n_theta, self.M), dtype=np.complex64)

        # Quantize H to 0.5 m bins to reuse banded factorizations cleanly across azimuths
        factor_cache = {}
        for step in range(n_steps):
            r_mid = (step + 0.5) * self.dr
            r_cur = (step + 1) * self.dr
            x_ring = xs + r_mid * self.cos_th
            y_ring = ys + r_mid * self.sin_th
            H_ring = H_xy_fn(x_ring, y_ring)

            sqrt_rho_ring = np.empty((self.n_theta, self.M), dtype=np.float64)
            # 1. Vertical Padé-(2,2) step per azimuth (with H-bin cache)
            for ti in range(self.n_theta):
                h_key = round(float(H_ring[ti]) * 2.0) / 2.0
                if h_key not in factor_cache:
                    factor_cache[h_key] = self._pade_step_factors(h_key, freq_hz, self.dr)
                factors, srho = factor_cache[h_key]
                U[ti] = self._apply_step(U[ti], factors)
                sqrt_rho_ring[ti] = srho

            # 2. Exact periodic Crank-Nicolson azimuthal diffraction step in Fourier(theta) domain:
            #    U_hat *= (1 + i*alpha*eig) / (1 - i*alpha*eig), where alpha = dr / (4 * k0 * r_mid^2)
            #    (capped at r_min = 40 m near source to avoid singular 1/r^2 numerical stiffness)
            r_eff = max(r_mid, 40.0)
            alpha_az = self.dr / (4.0 * k0 * r_eff * r_eff)
            mult = (1.0 + 1j * alpha_az * self.eig_dth2) / (1.0 - 1j * alpha_az * self.eig_dth2)
            U = np.fft.ifft(np.fft.fft(U, axis=0) * mult[:, None], axis=0)

            psi = U * sqrt_rho_ring
            p_3d[step] = ((psi / math.sqrt(r_cur)) * np.exp(1j * k0 * r_cur)).astype(np.complex64)

        return r_grid, p_3d

    def sample_from_3d_field(self, xs, ys, r_grid, p_3d, xr_arr, yr_arr, zr_arr):
        """Trilinear interpolation of 3D polar PE field p_3d(Nr, N_theta, M) at arbitrary (xr, yr, zr)."""
        dx = xr_arr - xs
        dy = yr_arr - ys
        r_q = np.hypot(dx, dy)
        th_q = np.mod(np.arctan2(dy, dx), 2.0 * math.pi)
        z_q = zr_arr

        ir = np.clip(np.searchsorted(r_grid, r_q) - 1, 0, len(r_grid) - 2)
        wr = (r_q - r_grid[ir]) / (r_grid[ir + 1] - r_grid[ir] + 1e-12)

        th_pos = th_q / self.dtheta
        it0 = np.floor(th_pos).astype(int) % self.n_theta
        it1 = (it0 + 1) % self.n_theta
        wt = th_pos - np.floor(th_pos)

        iz = np.clip(np.searchsorted(self.z_int, z_q) - 1, 0, self.M - 2)
        wz = (z_q - self.z_int[iz]) / (self.z_int[iz + 1] - self.z_int[iz] + 1e-12)

        val = np.zeros(len(r_q), dtype=np.complex128)
        for dr_i, w_r in ((0, 1 - wr), (1, wr)):
            for dt_i, w_t in ((it0, 1 - wt), (it1, wt)):
                for dz_i, w_z in ((0, 1 - wz), (1, wz)):
                    val += (w_r * w_t * w_z) * p_3d[ir + dr_i, dt_i, iz + dz_i]
        return val


def run_pe_self_audit():
    """Verify PE grid convergence, PE numerical reciprocity, and Flat PE vs FD-NM cross-check."""
    from src.physics_normal_mode import SwellEx96NormalModeSolver
    data = np.load("data/swellex96/swellex96_s5_vla.npz")
    ssp_z, ssp_c = data["ssp_z"], data["ssp_c"]

    H_flat = lambda x: 216.5
    H_slope = lambda x: float(np.clip(216.5 - 24.0 * (x / 1800.0), 175.0, 230.0))
    H_seamount = lambda x: float(216.5 - 65.0 * math.exp(-((x - 900.0) ** 2) / (2.0 * 180.0 ** 2)))

    audit = {"grid_convergence": {}, "reciprocity": {}, "flat_vs_fdnm": {}}

    # 1. Grid convergence on Seamount (hardest 2D case) at 90 Hz
    print("=== 1. PE Grid Convergence (Steep Seamount, 90 Hz, r=400..1600m) ===", flush=True)
    ref_pe = WideAnglePE2D(ssp_z, ssp_c, dz=0.5, dr=2.5)
    r_ref, p_ref = ref_pe.march_2d(40.0, 90.0, 1600.0, H_seamount)
    z_eval = np.linspace(20.0, 140.0, 25)
    r_eval = np.linspace(400.0, 1600.0, 25)
    def interp_grid(pe, rg, pf):
        out = np.zeros((len(r_eval), len(z_eval)), dtype=np.complex128)
        for i, rv in enumerate(r_eval):
            ir = int(np.argmin(np.abs(rg - rv)))
            out[i] = np.interp(z_eval, pe.z_int, pf[ir].real) + 1j * np.interp(z_eval, pe.z_int, pf[ir].imag)
        return out
    g_ref = interp_grid(ref_pe, r_ref, p_ref)

    for label, dr, dz in [("coarse (dr=10m, dz=2.0m)", 10.0, 2.0), ("medium (dr=5m, dz=1.0m)", 5.0, 1.0)]:
        pe = WideAnglePE2D(ssp_z, ssp_c, dz=dz, dr=dr)
        rg, pf = pe.march_2d(40.0, 90.0, 1600.0, H_seamount)
        g = interp_grid(pe, rg, pf)
        rel_l2 = float(np.linalg.norm(g - g_ref) / (np.linalg.norm(g_ref) + 1e-12))
        coh = float(np.abs(np.vdot(g_ref, g)) / (np.linalg.norm(g_ref) * np.linalg.norm(g) + 1e-12))
        tl_mae = float(np.mean(np.abs(-20 * np.log10(np.abs(g) + 1e-12) - (-20 * np.log10(np.abs(g_ref) + 1e-12)))))
        audit["grid_convergence"][label] = {"rel_l2_vs_fine": rel_l2, "coh_vs_fine": coh, "tl_mae_db_vs_fine": tl_mae}
        print(f"  {label:28s} vs fine(2.5m,0.5m) | Rel-L2={rel_l2:.4f} | Coh={coh:.4f} | TL_MAE={tl_mae:.3f} dB", flush=True)

    # 2. PE Numerical Reciprocity across Flat, Gentle Slope, Steep Seamount at 90 Hz
    print("\n=== 2. PE Numerical Reciprocity Audit G_PE(s->r) vs G_PE(r->s) (90 Hz) ===", flush=True)
    pe_std = WideAnglePE2D(ssp_z, ssp_c, dz=1.0, dr=5.0)
    rng = np.random.default_rng(123)
    for name, Hfn in [("Flat", H_flat), ("Gentle-Slope", H_slope), ("Steep-Seamount", H_seamount)]:
        g_fwd, g_rev = [], []
        for _ in range(12):
            xs = float(rng.uniform(100.0, 500.0))
            xr = float(rng.uniform(1100.0, 1600.0))
            zs = float(rng.uniform(20.0, 80.0))
            zr = float(rng.uniform(80.0, 140.0))
            val_f = pe_std.eval_green_pairs_from_source(xs, 0.0, zs, np.array([xr]), np.array([0.0]), np.array([zr]), 90.0, Hfn)[0]
            val_r = pe_std.eval_green_pairs_from_source(xr, 0.0, zr, np.array([xs]), np.array([0.0]), np.array([zs]), 90.0, Hfn)[0]
            g_fwd.append(val_f)
            g_rev.append(val_r)
        gf, gr = np.array(g_fwd), np.array(g_rev)
        eps_rec = float(np.linalg.norm(gf - gr) / (np.linalg.norm(gf) + 1e-12))
        coh_rec = float(np.abs(np.vdot(gf, gr)) / (np.linalg.norm(gf) * np.linalg.norm(gr) + 1e-12))
        tl_rec = float(np.mean(np.abs(-20 * np.log10(np.abs(gf) + 1e-12) - (-20 * np.log10(np.abs(gr) + 1e-12)))))
        audit["reciprocity"][name] = {"eps_recip": eps_rec, "coh": coh_rec, "tl_mae_db": tl_rec}
        print(f"  {name:16s} | eps_recip={eps_rec:.4f} | Coh(fwd,rev)={coh_rec:.4f} | TL_diff={tl_rec:.3f} dB", flush=True)

    # 3. Flat Waveguide Cross-Check: PE vs FD-NM (complex coherence after global phase/scale match)
    print("\n=== 3. Flat Waveguide Cross-Check: PE vs FD-NM (90 Hz, r=400..1600m) ===", flush=True)
    rg, pf = pe_std.march_2d(40.0, 90.0, 1600.0, H_flat)
    g_pe = interp_grid(pe_std, rg, pf)
    nm = SwellEx96NormalModeSolver(ssp_z, ssp_c, water_depth=216.5, dz=0.5, z_max=420.0)
    k_m, phi_m = nm.solve_modes(90.0)
    g_nm = np.zeros_like(g_pe)
    phi_zs = np.array([np.interp(40.0, nm.z, phi_m[:, m]) for m in range(len(k_m))])
    phi_ze = np.array([[np.interp(zv, nm.z, phi_m[:, m]) for m in range(len(k_m))] for zv in z_eval])
    for i, rv in enumerate(r_eval):
        hank = np.exp(1j * (k_m * rv - math.pi / 4.0)) / np.sqrt(np.maximum(k_m * rv, 1e-6))
        g_nm[i] = phi_ze @ (phi_zs * hank)
    coh_nm = float(np.abs(np.vdot(g_nm, g_pe)) / (np.linalg.norm(g_nm) * np.linalg.norm(g_pe) + 1e-12))
    alpha_opt = np.vdot(g_nm, g_pe) / (np.vdot(g_nm, g_nm) + 1e-12)
    rel_l2_nm = float(np.linalg.norm(alpha_opt * g_nm - g_pe) / (np.linalg.norm(g_pe) + 1e-12))
    audit["flat_vs_fdnm"] = {"coh": coh_nm, "rel_l2_phase_aligned": rel_l2_nm}
    print(f"  PE vs FD-NM (Flat, 90Hz) | Coh={coh_nm:.4f} | Aligned Rel-L2={rel_l2_nm:.4f}", flush=True)

    # 4. 3D PE Timing & Sanity Check
    print("\n=== 4. 3D PE Azimuthal-Coupled Solver Sanity Check ===", flush=True)
    pe3d = WideAnglePE3D(ssp_z, ssp_c, n_theta=72, z_max=380.0, dz=1.5, dr=8.0)
    H_3d = lambda x, y: 216.5 - 50.0 * np.exp(-((x - 500.0) ** 2 + (y - 300.0) ** 2) / (2.0 * 280.0 ** 2)) + 15.0 * np.sin(2.0 * np.pi * x / 2400.0) * np.cos(2.0 * np.pi * y / 2400.0)
    t0 = time.perf_counter()
    rg3, pf3 = pe3d.march_3d(0.0, 0.0, 40.0, 90.0, 1400.0, H_3d)
    dt3 = time.perf_counter() - t0
    print(f"  3D PE march (Nr={len(rg3)}, Nth={pe3d.n_theta}, Nz={pe3d.M}) completed in {dt3:.2f} s | max|p|={np.max(np.abs(pf3)):.4f}", flush=True)
    return audit


if __name__ == "__main__":
    run_pe_self_audit()
