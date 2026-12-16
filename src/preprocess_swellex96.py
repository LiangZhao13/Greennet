"""
Preprocess real SWellEx-96 Event S5 21-element VLA recording (J1312315.vla.21els.sio.gz).
Extracts narrowband CSDMs, principal eigenvectors, amplitudes, and SNR for:
  - Deep source (J-15, z_s = 54 m): 13 high-level tonals [49..388] Hz
  - Shallow source (J-13, z_s = 9 m): 9 tonals [109..385] Hz
Aligns each snapshot window with GPS range from SproulToVLA.S5.txt,
VLA depths (reversed channel order per official UCSD documentation),
and CTD sound speed profile (i9605.prn).
"""
import gzip
import os
import struct
import numpy as np

FS = 1500.0
DEEP_FREQS = np.array([49, 64, 79, 94, 112, 130, 148, 166, 201, 235, 283, 338, 388], dtype=np.float64)
SHALLOW_FREQS = np.array([109, 127, 145, 163, 198, 232, 280, 335, 385], dtype=np.float64)
ALL_FREQS = np.concatenate([DEEP_FREQS, SHALLOW_FREQS])
SOURCE_DEPTHS = np.concatenate([np.full(len(DEEP_FREQS), 54.0), np.full(len(SHALLOW_FREQS), 9.0)])


def load_vla_depths(pos_path: str) -> np.ndarray:
    """Load VLA depths and reverse order to match S5 .sio channel mapping (Ch 1 = 94.125 m, Ch 21 = 212.25 m)."""
    depths = []
    with open(pos_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                depths.append(float(parts[1]))
    depths = np.array(depths, dtype=np.float64)
    # Official UCSD note: channels are reversed in S5/S59 data files
    return depths[::-1].copy()


def load_range_track(range_path: str):
    """Load SproulToVLA.S5.txt -> (duration_min, range_m)."""
    mins, rngs = [], []
    with open(range_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 4 and parts[0].isdigit():
                mins.append(float(parts[2]))
                rngs.append(float(parts[3]) * 1000.0)
    return np.array(mins, dtype=np.float64), np.array(rngs, dtype=np.float64)


def load_ssp(ctd_path: str):
    """Load CTD cast i9605.prn -> (z_m, c_mps)."""
    z_list, c_list = [], []
    with open(ctd_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 4:
                try:
                    z_list.append(float(parts[0]))
                    c_list.append(float(parts[3]))
                except ValueError:
                    continue
    return np.array(z_list, dtype=np.float64), np.array(c_list, dtype=np.float64)


def read_sio_gz(sio_gz_path: str) -> np.ndarray:
    """
    Read full SWellEx-96 21-element VLA .sio.gz file into float32 array of shape (nc, np_ch).
    21 * 6,750,000 * 4 bytes = 567 MB, easily fits in 7.8 GB RAM.
    """
    with gzip.open(sio_gz_path, "rb") as f:
        hdr = f.read(128)
        endian = ">"
        vals = struct.unpack(endian + "8i", hdr[:32])
        if vals[7] != 32677:
            endian = "<"
            vals = struct.unpack(endian + "8i", hdr[:32])
            assert vals[7] == 32677, f"Invalid byte swap constant: {vals[7]}"
        id_, nr, rl, nc, sl, f0, np_ch, bs = vals
        ptrec = rl // sl
        rechan = (nr + nc - 1) // nc
        # Skip remainder of record 0 (header record is rl bytes)
        f.read(rl - 128)
        dtype = np.dtype(endian + ("f4" if sl == 4 else "i2"))
        # Read remaining records: shape (rechan, nc, ptrec)
        raw = f.read(rechan * nc * rl)
        arr = np.frombuffer(raw, dtype=dtype).reshape(rechan, nc, ptrec)
        # Transpose to (nc, rechan * ptrec) and trim to np_ch
        data = np.transpose(arr, (1, 0, 2)).reshape(nc, -1)[:, :np_ch].astype(np.float32, copy=True)
    return data


def extract_csd_windows(data: np.ndarray, win_sec: float = 30.0, step_sec: float = 20.0, nfft: int = 4096):
    """
    Extract narrowband CSDMs, principal eigenvectors, amplitudes, and SNR
    for all 22 tonals across the 75-min track.
    """
    nc, n_total = data.shape
    win_samp = int(round(win_sec * FS))
    step_samp = int(round(step_sec * FS))
    hop = nfft // 2
    hann = np.hanning(nfft).astype(np.float32)
    hann_norm = np.sqrt(np.sum(hann ** 2))
    freqs_fft = np.fft.rfftfreq(nfft, d=1.0 / FS)
    df = FS / nfft  # 0.3662 Hz

    starts = np.arange(0, n_total - win_samp + 1, step_samp)
    n_win = len(starts)
    n_f = len(ALL_FREQS)

    t_min = (starts + win_samp / 2.0) / FS / 60.0
    csd = np.zeros((n_win, n_f, nc, nc), dtype=np.complex64)
    u1 = np.zeros((n_win, n_f, nc), dtype=np.complex64)
    lam1 = np.zeros((n_win, n_f), dtype=np.float32)
    snr_db = np.zeros((n_win, n_f), dtype=np.float32)
    peak_freq = np.zeros((n_win, n_f), dtype=np.float32)

    # Precompute bin search ranges (+/- 1.2 Hz for Doppler; noise bins +/- 2.5..5.0 Hz)
    sig_bins = []
    noise_bins = []
    for f0 in ALL_FREQS:
        sb = np.where(np.abs(freqs_fft - f0) <= 1.2)[0]
        nb = np.where((np.abs(freqs_fft - f0) >= 2.2) & (np.abs(freqs_fft - f0) <= 4.5))[0]
        sig_bins.append(sb)
        noise_bins.append(nb)

    for w_idx, s0 in enumerate(starts):
        seg = data[:, s0:s0 + win_samp]  # (nc, win_samp)
        # Build framed snapshots: (n_snap, nc, nfft)
        n_snap = (win_samp - nfft) // hop + 1
        # Vectorized strided FFT per snapshot
        frames = np.lib.stride_tricks.sliding_window_view(seg, nfft, axis=1)[:, ::hop, :]  # (nc, n_snap, nfft)
        spec = np.fft.rfft(frames * hann[None, None, :], axis=-1) / hann_norm  # (nc, n_snap, nfft//2+1)
        psd_avg = np.mean(np.abs(spec) ** 2, axis=(0, 1))  # (nfft//2+1,)

        for f_idx in range(n_f):
            sb = sig_bins[f_idx]
            nb = noise_bins[f_idx]
            best_b = sb[int(np.argmax(psd_avg[sb]))]
            peak_freq[w_idx, f_idx] = freqs_fft[best_b]
            sig_pow = float(psd_avg[best_b])
            noise_pow = float(np.median(psd_avg[nb])) + 1e-12
            snr_db[w_idx, f_idx] = 10.0 * np.log10(max(sig_pow / noise_pow, 1e-6))

            X = spec[:, :, best_b]  # (nc, n_snap)
            R = (X @ X.conj().T) / n_snap  # (nc, nc)
            csd[w_idx, f_idx] = R.astype(np.complex64)
            # Dominant eigenvector (Hermitian eigendecomposition)
            evals, evecs = np.linalg.eigh(R)
            lam1[w_idx, f_idx] = float(max(evals[-1], 0.0))
            v = evecs[:, -1]
            # Fix arbitrary global phase: make element 0 real & positive (only for storage; losses are phase-invariant)
            if np.abs(v[0]) > 1e-12:
                v = v * np.exp(-1j * np.angle(v[0]))
            u1[w_idx, f_idx] = v.astype(np.complex64)

    return t_min, csd, u1, lam1, snr_db, peak_freq


def main():
    base = "data/swellex96"
    vla_depths = load_vla_depths(os.path.join(base, "positions_vla.txt"))
    t_gps, r_gps = load_range_track(os.path.join(base, "RangeEventS5/SproulToVLA.S5.txt"))
    ssp_z, ssp_c = load_ssp(os.path.join(base, "ctds/i9605.prn"))

    print("Reading J1312315.vla.21els.sio.gz ...")
    data = read_sio_gz(os.path.join(base, "J1312315.vla.21els.sio.gz"))
    print(f"Loaded VLA waveform: shape={data.shape}, dtype={data.dtype}")

    print("Extracting narrowband CSDMs & eigenvectors ...")
    t_min, csd, u1, lam1, snr_db, peak_freq = extract_csd_windows(data, win_sec=30.0, step_sec=20.0, nfft=4096)
    ranges_m = np.interp(t_min, t_gps, r_gps)

    # Summary stats
    deep_snr = snr_db[:, :len(DEEP_FREQS)]
    shallow_snr = snr_db[:, len(DEEP_FREQS):]
    print(f"Extracted {len(t_min)} windows, t in [{t_min[0]:.2f}, {t_min[-1]:.2f}] min, "
          f"range in [{ranges_m.min():.0f}, {ranges_m.max():.0f}] m (CPA at t={t_min[np.argmin(ranges_m)]:.1f} min)")
    print(f"Deep source (54m) median SNR across all windows/freqs: {np.median(deep_snr):.1f} dB "
          f"(pct > 6 dB: {100*np.mean(deep_snr > 6):.1f}%)")
    print(f"Shallow source (9m) median SNR across all windows/freqs: {np.median(shallow_snr):.1f} dB "
          f"(pct > 6 dB: {100*np.mean(shallow_snr > 6):.1f}%)")

    out_path = os.path.join(base, "swellex96_s5_vla.npz")
    np.savez_compressed(
        out_path,
        t_min=t_min,
        ranges_m=ranges_m,
        vla_depths=vla_depths,
        ssp_z=ssp_z,
        ssp_c=ssp_c,
        deep_freqs=DEEP_FREQS,
        shallow_freqs=SHALLOW_FREQS,
        all_freqs=ALL_FREQS,
        source_depths=SOURCE_DEPTHS,
        csd=csd,
        u1=u1,
        lam1=lam1,
        snr_db=snr_db,
        peak_freq=peak_freq,
    )
    print(f"Saved preprocessed dataset to {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
