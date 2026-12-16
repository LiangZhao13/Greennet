"""
Preprocess real SWellEx-96 Event S59 21-element VLA recording (J1341145.vla.21els.sio.gz).
65 min duration (J134 11:45 - 12:50 GMT), loud surface ship interferer + turning loop in last 25 min.
Uses exact 3D ENU GPS track from EventS59.txt (verified against SproulToVLA.S59.txt)
and closest CTD cast #20 (ctds/i9620.prn).
"""
import os
import numpy as np

from src.preprocess_swellex96 import (
    DEEP_FREQS,
    SHALLOW_FREQS,
    ALL_FREQS,
    SOURCE_DEPTHS,
    load_vla_depths,
    load_range_track,
    load_ssp,
    read_sio_gz,
    extract_csd_windows,
)

VLA_LAT = 32.0 + 40.254 / 60.0
VLA_LON = -(117.0 + 21.620 / 60.0)


def load_event_s59_enu(event_txt_path: str):
    """
    Parse EventS59.txt (Jday HH MM lat_deg lat_min lon_deg lon_min) -> (t_min_since_1145, x_east_m, y_north_m).
    Note: Recording J1341145 starts at Jday 134, 11:45 GMT (while SproulToVLA.S59.txt Duration=0 is 11:46).
    """
    ts, xs, ys = [], [], []
    m_per_deg_lat = 111132.92 - 559.82 * np.cos(2 * np.deg2rad(VLA_LAT))
    m_per_deg_lon = 111412.84 * np.cos(np.deg2rad(VLA_LAT))
    t0_min = 11 * 60.0 + 45.0
    with open(event_txt_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 7:
                continue
            try:
                jday = int(parts[0])
                hh = int(parts[1])
                mm = int(parts[2])
                lat = float(parts[3]) + float(parts[4]) / 60.0
                lon = -(float(parts[5]) + float(parts[6]) / 60.0)
            except ValueError:
                continue
            t_cur = hh * 60.0 + mm - t0_min
            x_e = (lon - VLA_LON) * m_per_deg_lon
            y_n = (lat - VLA_LAT) * m_per_deg_lat
            ts.append(t_cur)
            xs.append(x_e)
            ys.append(y_n)
    return np.array(ts, dtype=np.float64), np.array(xs, dtype=np.float64), np.array(ys, dtype=np.float64)


def main():
    base = "data/swellex96"
    vla_depths = load_vla_depths(os.path.join(base, "positions_vla.txt"))
    ssp_z, ssp_c = load_ssp(os.path.join(base, "ctds/i9620.prn"))
    t_enu, x_enu, y_enu = load_event_s59_enu(os.path.join(base, "RangeEventS59/EventS59.txt"))
    t_dur, r_official = load_range_track(os.path.join(base, "RangeEventS59/SproulToVLA.S59.txt"))
    # SproulToVLA.S59.txt starts at 11:46 (Duration=0 -> t_min=1.0 since 11:45)
    t_off = t_dur + 1.0
    r_from_enu = np.hypot(np.interp(t_off, t_enu, x_enu), np.interp(t_off, t_enu, y_enu))
    diff_m = np.abs(r_from_enu - r_official)
    print(f"Event S59 ENU vs SproulToVLA.S59.txt range check: mean_diff={diff_m.mean():.1f} m, max_diff={diff_m.max():.1f} m")

    print("Reading J1341145.vla.21els.sio.gz ...")
    data = read_sio_gz(os.path.join(base, "J1341145.vla.21els.sio.gz"))
    print(f"Loaded S59 VLA waveform: shape={data.shape}, dtype={data.dtype}, duration={data.shape[1]/1500.0/60.0:.2f} min")

    print("Extracting narrowband CSDMs & eigenvectors ...")
    t_min, csd, u1, lam1, snr_db, peak_freq = extract_csd_windows(data, win_sec=30.0, step_sec=20.0, nfft=4096)
    x_s_m = np.interp(t_min, t_enu, x_enu)
    y_s_m = np.interp(t_min, t_enu, y_enu)
    ranges_m = np.hypot(x_s_m, y_s_m)

    deep_snr = snr_db[:, :len(DEEP_FREQS)]
    shallow_snr = snr_db[:, len(DEEP_FREQS):]
    print(f"Extracted {len(t_min)} windows, t in [{t_min[0]:.2f}, {t_min[-1]:.2f}] min, "
          f"range in [{ranges_m.min():.0f}, {ranges_m.max():.0f}] m, "
          f"x in [{x_s_m.min():.0f}, {x_s_m.max():.0f}] m, y in [{y_s_m.min():.0f}, {y_s_m.max():.0f}] m")
    print(f"Deep source (54m) median SNR: {np.median(deep_snr):.1f} dB (pct > 6 dB: {100*np.mean(deep_snr > 6):.1f}%)")
    print(f"Shallow source (9m) median SNR: {np.median(shallow_snr):.1f} dB (pct > 6 dB: {100*np.mean(shallow_snr > 6):.1f}%)")

    out_path = os.path.join(base, "swellex96_s59_vla.npz")
    np.savez_compressed(
        out_path,
        t_min=t_min,
        ranges_m=ranges_m,
        x_s_m=x_s_m,
        y_s_m=y_s_m,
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
    print(f"Saved S59 preprocessed dataset to {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
