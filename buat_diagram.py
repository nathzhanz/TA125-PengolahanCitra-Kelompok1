"""
buat_diagram.py - Diagram alir (flowchart) laporan: alur penelitian, prapemrosesan,
pembangkitan noise + filtering, evaluasi, dan panduan keputusan pemilihan filter.
Dirancang pada lebar ~6,5 inci agar teks tetap terbaca saat dimuat pada halaman A4.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(ROOT, "figures")
RES = os.path.join(ROOT, "results")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.dpi": 220, "savefig.bbox": "tight"})

KIND = {  # warna isi, warna garis
    "input": ("#E9EEF2", "#44505C"),
    "proses": ("#D8ECF3", "#1F6C86"),
    "putusan": ("#FBE8C8", "#B9731C"),
    "keluaran": ("#D9EFE0", "#2E7D4F"),
    "analisis": ("#EBDDF3", "#6D4A8A"),
}
INK = "#1D2A33"


def n(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def box(ax, cx, cy, w, h, text, kind="proses", fs=8.6, bold_first=False, num=None):
    fc, ec = KIND[kind]
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec, lw=1.3, zorder=2))
    if bold_first and "\n" in text:
        first, rest = text.split("\n", 1)
        ax.text(cx, cy + h * 0.17, first, ha="center", va="center", fontsize=fs + 0.6, fontweight="bold",
                color=INK, zorder=3)
        ax.text(cx, cy - h * 0.14, rest, ha="center", va="center", fontsize=fs, color=INK, zorder=3,
                linespacing=1.25)
    else:
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color=INK, zorder=3, linespacing=1.25)
    if num is not None:
        ax.add_patch(plt.Circle((cx - w / 2 + 0.02, cy + h / 2 - 0.02), 0.115, fc=ec, ec="white", lw=1.2, zorder=4))
        ax.text(cx - w / 2 + 0.02, cy + h / 2 - 0.02, str(num), ha="center", va="center", fontsize=8,
                color="white", fontweight="bold", zorder=5)


def diamond(ax, cx, cy, w, h, text, fs=8.4):
    fc, ec = KIND["putusan"]
    ax.add_patch(Polygon([(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)],
                         closed=True, fc=fc, ec=ec, lw=1.3, zorder=2))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color=INK, zorder=3, linespacing=1.2)


def arrow(ax, p1, p2, label=None, lx=0, ly=0, color="#44505C", style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=11, color=color, lw=1.4, zorder=1,
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text((p1[0] + p2[0]) / 2 + lx, (p1[1] + p2[1]) / 2 + ly, label, fontsize=8, color=color,
                fontweight="bold", ha="center", va="center", zorder=5,
                bbox=dict(fc="white", ec="none", pad=0.8))


def legend(ax, y, items):
    x = 0.15
    for kind, lab in items:
        fc, ec = KIND[kind]
        ax.add_patch(FancyBboxPatch((x, y - 0.09), 0.26, 0.18, boxstyle="round,pad=0.01,rounding_size=0.03",
                                    fc=fc, ec=ec, lw=1.1))
        ax.text(x + 0.33, y, lab, fontsize=7.6, va="center", color=INK)
        x += 0.33 + 0.075 * len(lab) + 0.25


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h + 0.35))
    ax.set_xlim(0, w); ax.set_ylim(0, h + 0.35); ax.axis("off")
    return fig, ax


# ================================================================== D1 alur penelitian
def d1():
    fig, ax = canvas(6.8, 4.6)
    W, H = 1.8, 1.25
    xs = [1.15, 3.4, 5.65]; yt, yb = 3.35, 1.45
    spec = [
        (xs[0], yt, "Data\n104 citra publik\nBSD68 · Set12 · Kodak24", "input"),
        (xs[1], yt, "Prapemrosesan\nRGB→grayscale\nnormalisasi [0,1]", "proses"),
        (xs[2], yt, "Injeksi noise\n6 kondisi (Gaussian,\nsalt-and-pepper)", "proses"),
        (xs[2], yb, "Filtering\nMean · Gaussian · Median\nk = 3, 5, 7, 9", "proses"),
        (xs[1], yb, "Evaluasi\nPSNR · SSIM · MAE\nF1 tepi · waktu", "analisis"),
        (xs[0], yb, "Analisis\nWilcoxon · kegagalan\nefek detail citra", "keluaran"),
    ]
    for i, (x, y, t, k) in enumerate(spec, 1):
        box(ax, x, y, W, H, t, k, fs=8.0, bold_first=True, num=i)
    for a, b in [(0, 1), (1, 2)]:
        arrow(ax, (spec[a][0] + W / 2, yt), (spec[b][0] - W / 2, yt))
    arrow(ax, (xs[2], yt - H / 2), (xs[2], yb + H / 2))
    arrow(ax, (xs[2] - W / 2, yb), (xs[1] + W / 2, yb))
    arrow(ax, (xs[1] - W / 2, yb), (xs[0] + W / 2, yb))
    ax.text(3.4, 0.28, "Citra bersih (grayscale) menjadi acuan untuk seluruh metrik.\nSeed acak tetap (2026) → hasil dapat direproduksi.",
            ha="center", va="center", fontsize=8, style="italic", color="#44505C")
    ax.text(3.4, 4.35, "Alur penelitian secara keseluruhan (baca dari kiri atas, searah panah)", ha="center",
            fontsize=9, fontweight="bold", color=INK)
    fig.savefig(os.path.join(FIG, "dg1_alur_penelitian.png")); plt.close(fig); print("  -> dg1")


# ================================================================== D2 prapemrosesan
def d2():
    fig, ax = canvas(6.4, 8.6)
    cx = 3.2
    box(ax, cx, 8.05, 3.9, 0.7, "Mulai\nBaca berkas PNG apa adanya (cv2.imread)", "input", bold_first=True, num=1)
    box(ax, cx, 7.0, 4.3, 0.75, "Catat metadata\ntinggi, lebar, jumlah kanal, tipe data, ukuran berkas", "proses", bold_first=True, num=2)
    arrow(ax, (cx, 7.7), (cx, 7.38))
    diamond(ax, cx, 5.85, 3.0, 1.2, "Jumlah kanal = 3\n(citra RGB)?")
    arrow(ax, (cx, 6.62), (cx, 6.45))
    box(ax, 5.0, 4.55, 2.5, 0.95, "Konversi ke grayscale\nbobot BT.601\nPers. (3.1)", "proses", bold_first=True, num=3)
    box(ax, 1.4, 4.55, 2.4, 0.95, "Sudah grayscale\nsalin tanpa\nperubahan", "proses", bold_first=True)
    arrow(ax, (cx + 1.5, 5.85), (5.0, 5.03), "Ya", lx=0.1, ly=0.12)
    arrow(ax, (cx - 1.5, 5.85), (1.4, 5.03), "Tidak", lx=-0.15, ly=0.12)
    box(ax, cx, 3.2, 4.4, 0.85, "Simpan citra bersih (uint8, 0–255)\nsebagai ACUAN evaluasi (ground truth)", "keluaran", bold_first=False, num=4)
    arrow(ax, (5.0, 4.07), (cx + 0.6, 3.63)); arrow(ax, (1.4, 4.07), (cx - 0.6, 3.63))
    box(ax, cx, 2.0, 4.4, 0.85, "Normalisasi ke [0,1] (float32)  Pers. (3.2)\nhanya dipakai saat membangkitkan noise", "proses", num=5)
    arrow(ax, (cx, 2.78), (cx, 2.43))
    diamond(ax, 1.55, 0.7, 2.6, 1.05, "Uji skala\nwaktu proses?", fs=8)
    box(ax, 4.85, 0.7, 2.6, 0.85, "Resize ke sisi×sisi\nINTER_AREA / LINEAR", "proses", bold_first=True, num=6)
    arrow(ax, (cx - 0.8, 1.57), (1.9, 1.18)); arrow(ax, (2.85, 0.7), (3.55, 0.7), "Ya", ly=0.15)
    ax.text(0.05, 0.05, "Tidak → langsung ke pembangkitan noise.", fontsize=7.8, style="italic", color="#44505C")
    legend(ax, 8.8, [("input", "masukan"), ("proses", "proses"), ("putusan", "keputusan"), ("keluaran", "keluaran")])
    fig.savefig(os.path.join(FIG, "dg2_alur_prapemrosesan.png")); plt.close(fig); print("  -> dg2")


# ================================================================== D3 noise + filtering
def d3():
    fig, ax = canvas(6.6, 9.4)
    cx = 3.3
    box(ax, cx, 8.9, 3.8, 0.7, "Citra bersih\n(acuan, 104 citra)", "input", bold_first=True, num=1)
    box(ax, cx, 7.85, 5.0, 0.85, "Untuk setiap kondisi noise  (×6)\nG10 · G25 · G50 · SP05 · SP15 · SP30", "putusan", bold_first=True, num=2)
    arrow(ax, (cx, 8.55), (cx, 8.28))
    diamond(ax, cx, 6.6, 3.0, 1.15, "Jenis noise?")
    arrow(ax, (cx, 7.42), (cx, 7.18))
    box(ax, 1.5, 5.2, 2.7, 1.2, "Gaussian aditif\ntambah N(0, σ²)\nclip lalu bulatkan\nPers. (2.1)", "proses", bold_first=True, num=3)
    box(ax, 5.1, 5.2, 2.7, 1.2, "Salt-and-pepper\ndensitas p: ½p → 0,\n½p → 255, sisanya tetap\nPers. (2.2)", "proses", bold_first=True, num=3)
    arrow(ax, (cx - 1.5, 6.6), (1.5, 5.8), "Gaussian", lx=-0.25, ly=0.15)
    arrow(ax, (cx + 1.5, 6.6), (5.1, 5.8), "Impuls", lx=0.25, ly=0.15)
    box(ax, cx, 3.85, 4.6, 0.8, "Citra ber-noise\nseed tetap = SEED×1000 + id citra×10 + kondisi", "keluaran", bold_first=True, num=4)
    arrow(ax, (1.5, 4.6), (cx - 0.9, 4.25)); arrow(ax, (5.1, 4.6), (cx + 0.9, 4.25))
    box(ax, cx, 2.75, 5.0, 0.85, "Untuk setiap metode (×3) dan kernel (×4)\nMean · Gaussian · Median ; k = 3, 5, 7, 9", "putusan", bold_first=True, num=5)
    arrow(ax, (cx, 3.45), (cx, 3.18))
    box(ax, cx, 1.55, 5.0, 0.95, "Filtering (OpenCV)\ncv2.blur · cv2.GaussianBlur(σ=0) · cv2.medianBlur", "proses", bold_first=True, num=6)
    arrow(ax, (cx, 2.32), (cx, 2.03))
    box(ax, cx, 0.4, 4.0, 0.62, "Hasil filter → dikirim ke tahap evaluasi", "analisis", num=7)
    arrow(ax, (cx, 1.07), (cx, 0.72))
    ax.text(6.55, 0.4, "12 konfigurasi × 6 kondisi\n× 104 citra = 7.488 hasil", fontsize=7.6, ha="right",
            va="center", color="#44505C", style="italic")
    legend(ax, 9.6, [("input", "masukan"), ("proses", "proses"), ("putusan", "pengulangan/keputusan"), ("keluaran", "keluaran")])
    fig.savefig(os.path.join(FIG, "dg3_alur_noise_filtering.png")); plt.close(fig); print("  -> dg3")


# ================================================================== D4 evaluasi
def d4():
    fig, ax = canvas(6.6, 8.9)
    cx = 3.3
    box(ax, cx, 8.35, 5.6, 0.75, "Masukan: sepasang citra\ncitra bersih (acuan)  vs  hasil filter / citra ber-noise", "input", bold_first=True, num=1)
    ws = 1.5
    names = [("PSNR\nPers. (2.9)", 0.95), ("SSIM\nPers. (2.10)", 2.55), ("MAE\nPers. (2.11)", 4.15), ("F1 tepi\nCanny\nPers. (2.14)", 5.75)]
    for t, x in names:
        box(ax, x, 6.85, ws, 1.0, t, "proses", fs=8.2, bold_first=True, num=2 if x < 1 else None)
        arrow(ax, (cx + (x - cx) * 0.5, 7.97), (x, 7.35))
    box(ax, cx, 5.45, 5.0, 0.8, "Simpan hasil_utama.csv\n(8.112 baris: citra × noise × metode × kernel)", "keluaran", bold_first=True, num=3)
    for _, x in names:
        arrow(ax, (x, 6.33), (cx + (x - cx) * 0.4, 5.86))
    box(ax, cx, 4.2, 5.0, 0.85, "Rata-rata atas 104 citra\nper (kondisi noise, metode, k)", "proses", bold_first=True, num=4)
    arrow(ax, (cx, 5.05), (cx, 4.63))
    box(ax, cx, 3.05, 5.0, 0.85, "Pilih k terbaik\nPers. (3.8): k* = argmax PSNR rerata", "putusan", bold_first=True, num=5)
    arrow(ax, (cx, 3.78), (cx, 3.48))
    ys = 1.75
    box(ax, 1.15, ys, 1.95, 1.2, "Uji Wilcoxon\nberpasangan\n(antarmetode)", "analisis", fs=8, bold_first=True, num=6)
    box(ax, 3.3, ys, 1.95, 1.2, "Analisis\nkegagalan\nΔPSNR < 0", "analisis", fs=8, bold_first=True, num=6)
    box(ax, 5.45, ys, 1.95, 1.2, "Pengaruh detail\ntertil Sobel +\nSpearman ρ", "analisis", fs=8, bold_first=True, num=6)
    for x in (1.15, 3.3, 5.45):
        arrow(ax, (cx + (x - cx) * 0.5, 2.62), (x, 2.35))
    box(ax, cx, 0.35, 5.0, 0.6, "Kesimpulan dan rekomendasi pemilihan filter", "keluaran", bold_first=False, num=7)
    for x in (1.15, 3.3, 5.45):
        arrow(ax, (x, 1.15), (cx + (x - cx) * 0.5, 0.65))
    legend(ax, 9.12, [("input", "masukan"), ("proses", "metrik"), ("putusan", "pilihan"), ("analisis", "analisis"), ("keluaran", "keluaran")])
    fig.savefig(os.path.join(FIG, "dg4_alur_evaluasi.png")); plt.close(fig); print("  -> dg4")


# ================================================================== D5 keputusan filter
def d5():
    b = pd.read_csv(os.path.join(RES, "ringkasan_terbaik.csv"))
    g = lambda c, m: b[(b.noise == c) & (b.metode == m)].iloc[0]
    fig, ax = canvas(7.0, 8.2)
    cx = 3.5
    box(ax, cx, 7.7, 4.2, 0.7, "Mulai: kenali jenis noise\n(lihat histogram galat / tampilan citra)", "input", bold_first=True)
    diamond(ax, cx, 6.55, 3.0, 1.1, "Noise dominan?")
    arrow(ax, (cx, 7.35), (cx, 7.1))
    box(ax, 2.0, 5.2, 2.8, 0.8, "Gaussian\n(menyebar halus)", "proses", bold_first=True)
    box(ax, 5.575, 5.2, 2.8, 0.8, "Salt-and-pepper\n(titik ekstrem)", "proses", bold_first=True)
    arrow(ax, (cx - 1.5, 6.55), (2.0, 5.6), "Gaussian", lx=-0.45, ly=0.1)
    arrow(ax, (cx + 1.5, 6.55), (5.575, 5.6), "Impuls", lx=0.45, ly=0.1)
    diamond(ax, 2.0, 3.95, 2.8, 1.0, "Tingkat σ?", fs=8.4)
    diamond(ax, 5.575, 3.95, 2.8, 1.0, "Densitas p?", fs=8.4)
    arrow(ax, (2.0, 4.8), (2.0, 4.45)); arrow(ax, (5.575, 4.8), (5.575, 4.45))
    yo, wo, ho = 2.15, 1.2, 1.55
    outs = [
        (0.72, "σ ≈ 10", f"Periksa dulu:\nmanfaat kecil\n(+{n(g('G10','Gaussian').gain_psnr)} dB).\nJika perlu:\nGaussian k=3", "putusan"),
        (2.0, "σ ≈ 25", f"Gaussian\nk=3\n≈ {n(g('G25','Gaussian').psnr)} dB", "keluaran"),
        (3.28, "σ ≈ 50", f"Gaussian\nk=7\n≈ {n(g('G50','Gaussian').psnr)} dB", "keluaran"),
        (4.9, "p ≤ 15%", f"Median 3×3\n≈ {n(g('SP15','Median').psnr)}–{n(g('SP05','Median').psnr)} dB", "keluaran"),
        (6.25, "p ≈ 30%", f"Median 5×5\n≈ {n(g('SP30','Median').psnr)} dB", "keluaran"),
    ]
    for x, head, body, kind in outs:
        wb = 1.25 if x > 4 else wo
        box(ax, x, yo, wb, ho, head + "\n" + body, kind, fs=7.3, bold_first=True)
    for x, lab in [(0.72, "ringan"), (2.0, "sedang"), (3.28, "berat")]:
        arrow(ax, (2.0 + (x - 2.0) * 0.45, 3.45), (x, yo + ho / 2), lab, lx=(x - 2.0) * 0.0, ly=0.0)
    for x, lab in [(4.9, "rendah–sedang"), (6.25, "tinggi")]:
        arrow(ax, (5.575 + (x - 5.575) * 0.45, 3.45), (x, yo + ho / 2), lab, lx=(x - 5.575) * 0.55, ly=0.1)
    box(ax, cx, 0.65, 6.5, 0.85, "Catatan: pada citra detail tinggi pakai kernel yang lebih kecil.\nSelalu cek hasil secara visual dan dengan PSNR/SSIM; angka dB adalah rerata 104 citra.", "input", fs=7.6)
    legend(ax, 8.15 + 0.17, [("input", "awal/catatan"), ("proses", "identifikasi"), ("putusan", "perlu pemeriksaan"), ("keluaran", "rekomendasi")])
    fig.savefig(os.path.join(FIG, "dg5_keputusan_filter.png")); plt.close(fig); print("  -> dg5")


if __name__ == "__main__":
    d1(); d2(); d3(); d4(); d5()
