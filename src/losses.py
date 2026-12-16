"""
Fair, unified loss functions for 3D SWellEx-96 real sea-trial training & evaluation.

All neural models share the EXACT same data-fitting objective:
    L_data = w_env * L_env + w_tl * L_tl + w_bart * L_bart + w_sl * L_sidelobe
where L_sidelobe is an in-batch MFP Ambiguity-Surface Sidelobe-Suppression Contrastive Loss
that uses ONLY the current mini-batch (zero extra forward passes, zero test leakage) to suppress
distant (>250 m) false Bartlett peaks at the same frequency.

Physics-regularized baselines add their respective literature soft penalties:
  - SoftRecipNet / Soft-Modal : soft reciprocity (+ soft surface BC when no hard mask)
  - CondOceanPINN             : 3D Helmholtz PDE residual + soft surface BC penalty
"""
import math
import torch
import torch.nn.functional as F


def complex_bartlett_coherence(pred_ri: torch.Tensor, R_real: torch.Tensor, R_imag: torch.Tensor) -> torch.Tensor:
    pr = pred_ri[..., 0]
    pi = pred_ri[..., 1]
    norm2 = torch.sum(pr * pr + pi * pi, dim=-1).clamp(min=1e-12)
    rp_r = torch.bmm(R_real, pr.unsqueeze(-1)).squeeze(-1) - torch.bmm(R_imag, pi.unsqueeze(-1)).squeeze(-1)
    rp_i = torch.bmm(R_real, pi.unsqueeze(-1)).squeeze(-1) + torch.bmm(R_imag, pr.unsqueeze(-1)).squeeze(-1)
    quad = torch.sum(pr * rp_r + pi * rp_i, dim=-1)
    return (quad / norm2).clamp(0.0, 1.0)


def inbatch_sidelobe_suppression_loss(
    pred_ri: torch.Tensor,
    R_real: torch.Tensor,
    R_imag: torch.Tensor,
    x_s: torch.Tensor,
    y_s: torch.Tensor,
    f_hz: torch.Tensor,
    min_dist_m: float = 250.0,
    margin: float = 0.05,
    tau: float = 0.10,
) -> torch.Tensor:
    """
    In-batch MFP ambiguity-surface sidelobe suppression loss:
    For each sample i in the mini-batch, computes the Bartlett coherence A_{i,j} = p_j^H R_i p_j
    against all distant in-batch candidates j sharing the same frequency f_j == f_i and
    horizontal distance d_{i,j} > min_dist_m, then penalizes sidelobes via smooth InfoNCE/margin:
        L_sl = mean_i log(1 + sum_{j in Neg(i)} exp((A_{i,j} - A_{i,i} + margin) / tau))
    """
    # Normalize predicted replica vectors: (B, E)
    pr = pred_ri[..., 0]
    pi = pred_ri[..., 1]
    inv_n = torch.rsqrt(torch.sum(pr * pr + pi * pi, dim=-1, keepdim=True).clamp(min=1e-12))
    pr = pr * inv_n
    pi = pi * inv_n

    # Pairwise same-frequency & distant mask: (B, B)
    same_f = torch.abs(f_hz[:, None] - f_hz[None, :]) < 0.5
    dist2 = (x_s[:, None] - x_s[None, :]) ** 2 + (y_s[:, None] - y_s[None, :]) ** 2
    neg_mask = same_f & (dist2 > (min_dist_m * min_dist_m))
    has_neg = neg_mask.any(dim=-1)
    if not torch.any(has_neg):
        return pred_ri.sum() * 0.0

    # Compute A[i, j] = Re(p_j^H R_i p_j) for all (i, j) in batch:
    # First M_r[i, e, j] = sum_f (Rr[i,e,f] pr[j,f] - Ri[i,e,f] pi[j,f]) -> einsum("ief,jf->iej")
    mr = torch.einsum("ief,jf->iej", R_real, pr) - torch.einsum("ief,jf->iej", R_imag, pi)
    mi = torch.einsum("ief,jf->iej", R_real, pi) + torch.einsum("ief,jf->iej", R_imag, pr)
    A = torch.einsum("je,iej->ij", pr, mr) + torch.einsum("je,iej->ij", pi, mi)
    A = A.clamp(0.0, 1.0)

    diag = torch.diagonal(A)  # (B,)
    logits = (A - diag[:, None] + margin) / tau
    # Mask non-negatives to -inf so exp -> 0
    logits_masked = logits.masked_fill(~neg_mask, -1e4)
    # log(1 + sum_{j in neg} exp(logits)) = logsumexp([0, logits_neg])
    zeros = torch.zeros((A.shape[0], 1), device=A.device, dtype=A.dtype)
    lse = torch.logsumexp(torch.cat([zeros, logits_masked], dim=-1), dim=-1)
    return torch.mean(lse[has_neg])


def data_fit_loss(
    pred_ri: torch.Tensor,
    R_real: torch.Tensor,
    R_imag: torch.Tensor,
    p_obs_ri: torch.Tensor,
    w_env: float = 0.5,
    w_tl: float = 0.05,
    w_bart: float = 1.0,
    x_s: torch.Tensor = None,
    y_s: torch.Tensor = None,
    f_hz: torch.Tensor = None,
    w_sl: float = 0.0,
):
    coh = complex_bartlett_coherence(pred_ri, R_real, R_imag)
    loss_bart = torch.mean(1.0 - coh)

    pr, pi = pred_ri[..., 0], pred_ri[..., 1]
    tr, ti = p_obs_ri[..., 0], p_obs_ri[..., 1]
    in_r = torch.sum(pr * tr + pi * ti, dim=-1, keepdim=True)
    in_i = torch.sum(pr * ti - pi * tr, dim=-1, keepdim=True)
    in_abs = torch.sqrt(in_r * in_r + in_i * in_i + 1e-12)
    cos_p = in_r / in_abs
    sin_p = in_i / in_abs
    ar = pr * cos_p - pi * sin_p
    ai = pr * sin_p + pi * cos_p
    num = torch.sum((ar - tr) ** 2 + (ai - ti) ** 2, dim=-1)
    den = torch.sum(tr ** 2 + ti ** 2, dim=-1).clamp(min=1e-8)
    loss_env = torch.mean(num / den)

    pred_amp = torch.sqrt(pr * pr + pi * pi + 1e-12)
    obs_amp = torch.sqrt(tr * tr + ti * ti + 1e-12)
    tl_pred = (-20.0 * torch.log10(pred_amp.clamp(min=1e-5))).clamp(-40.0, 100.0)
    tl_obs = (-20.0 * torch.log10(obs_amp.clamp(min=1e-5))).clamp(-40.0, 100.0)
    loss_tl = F.huber_loss(tl_pred, tl_obs, delta=3.0)

    total = w_env * loss_env + w_tl * loss_tl + w_bart * loss_bart
    sl_val = 0.0
    if w_sl > 0.0 and x_s is not None and y_s is not None and f_hz is not None:
        loss_sl = inbatch_sidelobe_suppression_loss(pred_ri, R_real, R_imag, x_s, y_s, f_hz)
        total = total + w_sl * loss_sl
        sl_val = loss_sl.item()

    return total, {"bart": loss_bart.item(), "env": loss_env.item(), "tl": loss_tl.item(), "sl": sl_val, "coh": coh.mean().item()}


def soft_reciprocity_and_bc_loss(model, n_colloc: int = 128, device: str = "cpu", include_bc: bool = True):
    """Soft reciprocity (+ optional soft sea-surface BC) penalty."""
    xs = torch.rand(n_colloc, device=device) * 2600.0 - 1100.0
    ys = torch.rand(n_colloc, device=device) * 10700.0 - 8600.0
    zs = torch.rand(n_colloc, device=device) * 212.0 + 2.0
    xr = torch.rand(n_colloc, device=device) * 2600.0 - 1100.0
    yr = torch.rand(n_colloc, device=device) * 10700.0 - 8600.0
    zr = torch.rand(n_colloc, device=device) * 212.0 + 2.0
    f = torch.rand(n_colloc, device=device) * 340.0 + 49.0

    g_sr = model(xs, ys, zs, xr, yr, zr, f)
    g_rs = model(xr, yr, zr, xs, ys, zs, f)
    l_recip = torch.mean((g_sr - g_rs) ** 2) / (torch.mean(g_sr ** 2).detach().clamp(min=1e-4))

    if not include_bc:
        return l_recip, g_sr.sum() * 0.0

    z0 = torch.zeros_like(zs)
    g_s0 = model(xs, ys, z0, xr, yr, zr, f)
    g_r0 = model(xs, ys, zs, xr, yr, z0, f)
    l_bc = torch.mean(g_s0 ** 2) + torch.mean(g_r0 ** 2)
    return l_recip, l_bc


def helmholtz_pde_and_bc_loss(model, ssp_z_t: torch.Tensor, ssp_c_t: torch.Tensor, n_colloc: int = 32, device: str = "cpu"):
    """Conditional 3D Helmholtz PDE residual + soft surface BC for CondOceanPINN."""
    xs = torch.rand(n_colloc, device=device) * 2600.0 - 1100.0
    ys = torch.rand(n_colloc, device=device) * 10700.0 - 8600.0
    zs = torch.rand(n_colloc, device=device) * 200.0 + 5.0
    xr = (torch.rand(n_colloc, device=device) * 100.0 - 50.0).requires_grad_(True)
    yr = (torch.rand(n_colloc, device=device) * 100.0 - 50.0).requires_grad_(True)
    zr = (torch.rand(n_colloc, device=device) * 200.0 + 5.0).requires_grad_(True)
    f = torch.rand(n_colloc, device=device) * 340.0 + 49.0

    idx = torch.clamp((zr.detach() - ssp_z_t[0]) / (ssp_z_t[1] - ssp_z_t[0]), 0.0, len(ssp_z_t) - 1.001)
    i0 = idx.long()
    w = idx - i0.float()
    c_zr = (1.0 - w) * ssp_c_t[i0] + w * ssp_c_t[i0 + 1]
    k2 = (2.0 * math.pi * f / c_zr) ** 2

    g = model(xs, ys, zs, xr, yr, zr, f)
    res_total = 0.0
    for comp in range(2):
        gc = g[:, comp]
        gx = torch.autograd.grad(gc.sum(), xr, create_graph=True)[0]
        gxx = torch.autograd.grad(gx.sum(), xr, create_graph=True)[0]
        gy = torch.autograd.grad(gc.sum(), yr, create_graph=True)[0]
        gyy = torch.autograd.grad(gy.sum(), yr, create_graph=True)[0]
        gz = torch.autograd.grad(gc.sum(), zr, create_graph=True)[0]
        gzz = torch.autograd.grad(gz.sum(), zr, create_graph=True)[0]
        pde = gxx + gyy + gzz + k2 * gc
        res_total = res_total + torch.mean((pde / k2) ** 2)

    z0 = torch.zeros_like(zs)
    g_s0 = model(xs, ys, z0, xr.detach(), yr.detach(), zr.detach(), f)
    g_r0 = model(xs, ys, zs, xr.detach(), yr.detach(), z0, f)
    l_bc = torch.mean(g_s0 ** 2) + torch.mean(g_r0 ** 2)
    return res_total, l_bc
