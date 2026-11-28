"""Frensiz ve tum surec boyunca flapli yer kosusuna sahip ucak adaylari icin Gudmundsson Bolum 16/23 ve IMechE 2027 inis modulu.

Fiziksel Senaryo:
- Havada yaklasma, teker koyma ve tum yer kosusu boyunca FLAPLAR ACIKTIR (llt_flapli_coklu_re.csv
  ve openvsp_llt_flapli_aday_ozet.csv kullanilir).
- Plain flap (duz flap) acilmasindan kaynaklanan basinc/akis ayrilmasi ek parazit suruklemesi (Delta_CD0_flap)
  Gudmundsson / McCormick / Roskam duz flap formuluyle (b_flap = 1.0 m, cf/c = 0.30, delta_f = 30 deg)
  hesaplanarak toplam suruklemeye eklenir:
    * gudmundsson_sin2 (Varsayilan):
      Delta_CD0_flap = 0.90 * (cf / c)^1.38 * (S_flap / S_w) * sin^2(delta_f)
    * gudmundsson_lineer (Gudmundsson Denklem 16-59):
      Delta_CD0_flap = 0.0016 * (cf / c) * (S_flap / S_w) * max(0, delta_f_deg - 10)
- Susuz kutlede V_S0, V_REF = 1.3 * V_S0, V_TD = 1.1 * V_S0 ve V_eff = V_TD / sqrt(2) hesaplanir.
- Tekerlek freni ve ters flap yoktur; ucak flapli kanat aerodinamigi ve frensiz yuvarlanma
  surtunmesiyle (mu_pist = 0.08, Gudmundsson Tablo 23-3 Wet grass brakes off) yavaslayip durur.
- Kismi flapli kanatta kesit tanimli LLT'den gelen CDi_inv(Re, alpha) verisi varsa
  yer etkisi ve govde/viskoz duzeltmesiyle dogrudan kullanilir; eski CSV'lerde
  sabit Oswald faktoruyle geriye uyumlu fallback uygulanir.
- Puanlama (IMechE 2027): M1 (M3.2.3: 60p) + M2 (M3.3.5: 60p) + M3 (M3.4.4: 20p) = Toplam 140 puan.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJE_KLASORU = ROOT.parent if ROOT.name.lower() == "scripts" else ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(PROJE_KLASORU) not in sys.path:
    sys.path.insert(0, str(PROJE_KLASORU))

from aday_pervane import csv_yaz, kimlik_alanlari, performans_adaylarini_hazirla
from llt_csv_okuyucu import LLTError, LLTTable
from tirmanis_hesabi import ModelError as TirmanisModelError
from tirmanis_hesabi import calc_cd0, find_drag, wing_key

MAX_AIRSPEED_40KTS_MS = 40.0 * 0.514444  # Kural T2.6.1: 40 kts = 20.5778 m/s
LLT_K_FUS = 0.995
LLT_K_VISC = 0.007


class ModelError(ValueError):
    def __init__(self, status: str, detail: str):
        super().__init__(detail)
        self.status = status


def aday_degeri_al(row: dict, *keys: str, varsayilan: float | None = None) -> float:
    for key in keys:
        if row.get(key) not in (None, ""):
            return number(row, key)
    if varsayilan is not None:
        return float(varsayilan)
    raise ModelError("veri_hatasi", f"Eksik alan: {keys}")


def number(row: dict, key: str, positive: bool = False) -> float:
    try:
        val = float(row[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ModelError("veri_hatasi", f"Eksik/gecersiz sayi: {key}") from exc
    if not math.isfinite(val) or (positive and val <= 0):
        raise ModelError("veri_hatasi", f"Gecersiz {key}: {val}")
    return val


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        sample = stream.read(4096)
        stream.seek(0)
        delimiter = ";" if sample.splitlines()[0].count(";") > sample.splitlines()[0].count(",") else ","
        rows = list(csv.DictReader(stream, delimiter=delimiter))
    if not rows:
        raise ValueError(f"Bos CSV: {path}")
    return rows


def bracket(values, target: float, label: str) -> tuple[float, float, float]:
    xs = sorted(set(values))
    if not xs or target < xs[0] - 1e-8 or target > xs[-1] + 1e-8:
        raise ModelError("veri_araligi_disinda", f"{label}: hedef={target:g}, mevcut=[{xs[0]:g}..{xs[-1]:g}]")
    target = min(max(target, xs[0]), xs[-1])
    i = bisect.bisect_left(xs, target)
    if i < len(xs) and abs(xs[i] - target) < 1e-8:
        return xs[i], xs[i], 0.0
    lo, hi = xs[i - 1], xs[i]
    return lo, hi, (target - lo) / (hi - lo)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def interp_curve(curve: dict[float, float], alpha: float) -> float:
    lo, hi, t = bracket(curve, alpha, "Hucum acisi")
    return lerp(curve[lo], curve[hi], t)


def _cdi_anahtari(row: dict, varsayilan_b_flap: float = 1.0) -> tuple[str, str, float, float]:
    kanat = Path(str(row.get("kanat_airfoil") or row.get("profil") or "")).stem.strip().lower()
    flap = Path(str(row.get("flap_airfoil") or (f"{kanat}_flap" if kanat else ""))).stem.strip().lower()
    ar_w = round(float(row["AR_w"]), 4)
    if row.get("flap_aciklik_orani") not in (None, ""):
        oran = float(row["flap_aciklik_orani"])
    else:
        bw = float(row["b_w_m"])
        b_flap = float(row["b_flap_m"]) if row.get("b_flap_m") not in (None, "") else min(varsayilan_b_flap, bw)
        oran = b_flap / bw
    return (kanat, flap, ar_w, round(oran, 4))


def cdi_inv_tablosu_oku(path: Path) -> dict[tuple[str, str, float, float], dict[float, dict[float, float]]]:
    """llt_flapli_coklu_re.csv icindeki opsiyonel CDi_inv sutununu indeksler (llt_csv_okuyucu ile geriye uyumlu)."""
    indeks: dict[tuple[str, str, float, float], dict[float, dict[float, float]]] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        sample = stream.read(4096)
        stream.seek(0)
        delimiter = ";" if sample.splitlines()[0].count(";") > sample.splitlines()[0].count(",") else ","
        reader = csv.DictReader(stream, delimiter=delimiter)
        if not reader.fieldnames or "CDi_inv" not in reader.fieldnames:
            return indeks
        for row in reader:
            if row.get("CDi_inv") in (None, ""):
                continue
            try:
                key = _cdi_anahtari(row)
                re_val = float(row.get("Re_aday") or row.get("Re_flapsiz"))
                alpha_val = float(row["alpha_deg"])
                cdi_inv = float(row["CDi_inv"])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(cdi_inv):
                indeks.setdefault(key, {}).setdefault(re_val, {})[alpha_val] = cdi_inv
    return indeks


def cdi_inv_interpole_et(
    cdi_index: dict,
    aday: dict,
    re_hedef: float,
    alpha_deg: float,
    varsayilan_b_flap: float = 1.0,
) -> float | None:
    if not cdi_index:
        return None
    try:
        key = _cdi_anahtari(aday, varsayilan_b_flap=varsayilan_b_flap)
    except (KeyError, TypeError, ValueError):
        return None
    re_map = cdi_index.get(key)
    if not re_map:
        return None
    re_list = sorted(re_map.keys())
    re_clamped = min(max(float(re_hedef), re_list[0]), re_list[-1])
    lo, hi, t = bracket(re_list, re_clamped, "CDi_inv Re")
    c_lo = interp_curve(re_map[lo], alpha_deg)
    c_hi = interp_curve(re_map[hi], alpha_deg)
    return lerp(c_lo, c_hi, t)


def kanat_cdi_hesapla(
    wing_eff: dict,
    cl_w: float,
    alpha_deg: float,
    arw: float,
    phi_d: float,
    cdi_index: dict | None = None,
    aday: dict | None = None,
    re_hedef: float | None = None,
    varsayilan_b_flap: float = 1.0,
) -> tuple[float, str]:
    """Kesit tanimli LLT CDi_inv(alpha) varsa onu kullanir; yoksa sabit Oswald fallback'ine doner."""
    cdi_inv = None
    if wing_eff.get("cdi_inv_curve"):
        cdi_inv = interp_curve(wing_eff["cdi_inv_curve"], alpha_deg)
    elif cdi_index and aday is not None and re_hedef is not None:
        cdi_inv = cdi_inv_interpole_et(cdi_index, aday, re_hedef, alpha_deg, varsayilan_b_flap=varsayilan_b_flap)

    if cdi_inv is not None and math.isfinite(cdi_inv):
        return phi_d * (cdi_inv / LLT_K_FUS) + LLT_K_VISC * (cl_w ** 2), "kesit_tanimli_llt"

    return phi_d * (cl_w ** 2) / (math.pi * arw * wing_eff["e"]), "oswald_fallback"


def validate_geometry_consistency(aday: dict) -> None:
    for span_key, area_key, ar_key in (
        ("b_w_m", "S_w_m2", "AR_w"),
        ("b_HT_m", "S_HT_m2", "AR_HT"),
        ("h_VT_m", "S_VT_m2", "AR_VT"),
    ):
        b = number(aday, span_key, True)
        s = number(aday, area_key, True)
        ar = number(aday, ar_key, True)
        if not math.isclose(b * b / s, ar, rel_tol=1e-4, abs_tol=6e-6):
            raise ModelError("geometri_hatasi", f"{ar_key} boyutlarla uyusmuyor: {b}^2/{s} != {ar}")


def hesapla_plain_flap_ek_cd0(
    b_w_m: float,
    b_flap_m: float = 1.0,
    cf_c: float = 0.30,
    delta_f_deg: float = 30.0,
    model: str = "gudmundsson_sin2",
    manuel_ek: float = 0.0,
) -> float:
    """Plain flap (duz flap) acilmasindan kaynaklanan ek parazit surukleme katsayisini (Delta_CD0_flap) hesaplar.

    Parametreler:
      - b_w_m: Kanat acikligi [m]
      - b_flap_m: Toplam flap acikligi [m] (varsayilan: 1.0 m -> S_flap / S_w = b_flap / b_w)
      - cf_c: Flap veterinin kanat veterine orani (cf / c, varsayilan: 0.30 yani %30)
      - delta_f_deg: Flap sapma acisi [deg] (varsayilan: 30.0 derece)
      - model:
          * 'gudmundsson_sin2': Delta_CD0_flap = 0.90 * (cf/c)^1.38 * (S_flap/S_w) * sin^2(delta_f)
          * 'gudmundsson_lineer': Delta_CD0_flap = 0.0016 * (cf/c) * (S_flap/S_w) * max(0, delta_f - 10)
          * 'kapali': 0.0 (yalniz manuel_ek kullanilir)
    """
    s_flap_orani = min(max(b_flap_m / b_w_m, 0.0), 1.0)
    delta_rad = math.radians(max(delta_f_deg, 0.0))
    if model == "gudmundsson_sin2":
        cd0_flap = 0.90 * (cf_c ** 1.38) * s_flap_orani * (math.sin(delta_rad) ** 2)
    elif model == "gudmundsson_lineer":
        cd0_flap = 0.0016 * cf_c * s_flap_orani * max(0.0, delta_f_deg - 10.0)
    else:
        cd0_flap = 0.0
    return cd0_flap + manuel_ek


def solve_landing_for_mass(
    mass_kg: float,
    aday: dict,
    args,
    llt_cache: dict,
) -> dict:
    weight_n = mass_kg * args.g
    sw = aday_degeri_al(aday, "S_w_m2")
    sh = aday_degeri_al(aday, "S_HT_m2", "S_h_m2")
    bw = aday_degeri_al(aday, "b_w_m")
    cw = aday_degeri_al(aday, "c_root_w_m", "c_w_m")
    arw = aday_degeri_al(aday, "AR_w")
    arh = aday_degeri_al(aday, "AR_HT", "AR_h", varsayilan=4.0)
    b_flap = aday_degeri_al(aday, "b_flap_m", varsayilan=min(args.b_flap_m, bw))

    flap_table = llt_cache["_csv_flap"]
    flap_local_cache: dict = {}

    def state_at_re(re_val: float):
        if re_val not in flap_local_cache:
            velocity = re_val * args.mu / (args.rho * cw)
            flap_local_cache[re_val] = flap_table.values_for(aday, velocity, args.rho, args.mu, args.llt_re_kontrol)
        return flap_local_cache[re_val]

    # 1) Havada Yaklasma ve Teker Koyma: Flapli Inis Stall Hizi (V_S0)
    v_s0 = 10.0
    wing_stall = None
    for _ in range(80):
        re_stall = (args.rho * max(v_s0, 1.0) * cw) / args.mu
        wing_stall = state_at_re(re_stall)[0]
        v_new = math.sqrt((2.0 * weight_n) / (args.rho * sw * wing_stall["cl_max"]))
        if abs(v_new - v_s0) < 1e-4:
            v_s0 = v_new
            break
        v_s0 = v_new
    else:
        raise ModelError("stall_yakinsamadi", "Reynolds/stall hizi iterasyonu yakinsamadi.")

    stall_meta = state_at_re(args.rho * v_s0 * cw / args.mu)[2]

    # Gudmundsson Tablo 23-4 (GA / Kucuk Ucak Hizlari)
    v_ref = 1.3 * v_s0
    v_td = args.v_td_katsayi * v_s0  # Varsayilan 1.1 * V_S0
    v_eff = v_td / math.sqrt(2.0)    # Gudmundsson Denklem (23-16) etkin ortalama hiz

    # 2) Yer Kosusu Aerodinamigi: Tum Surec Boyunca Flaplar Acik (llt_flapli_coklu_re.csv + openvsp_llt_flapli)
    drag_row = find_drag(aday, llt_cache["_drag_flap"].get(wing_key(aday), []))
    cd0_info = calc_cd0(aday, drag_row, v_eff, args.rho, args.mu)
    wing_eff, tail_eff, llt_meta, _ = state_at_re(cd0_info["Re_w"])
    llt_meta = dict(llt_meta)
    llt_meta.update(
        llt_Re_w_stall=stall_meta["llt_Re_w_ucus"],
        llt_stall_alt_sinir_varsayimi=stall_meta["llt_kanat_alt_sinir_varsayimi"],
    )

    cl_w_ldg = interp_curve(wing_eff["curve"], args.alpha_ldg)
    cl_ht_ldg = tail_eff["slope"] * (args.alpha_ldg + args.kuyruk_oturma)
    cl_ldg = cl_w_ldg + (sh / sw) * cl_ht_ldg

    if args.h_kanat > 0:
        phi_d = ((16.0 * args.h_kanat / bw) ** 2) / (1.0 + (16.0 * args.h_kanat / bw) ** 2)
    else:
        phi_d = 1.0

    cdi_w, cdi_kaynagi = kanat_cdi_hesapla(
        wing_eff=wing_eff,
        cl_w=cl_w_ldg,
        alpha_deg=args.alpha_ldg,
        arw=arw,
        phi_d=phi_d,
        cdi_index=llt_cache.get("_cdi_inv_flap"),
        aday=aday,
        re_hedef=cd0_info["Re_w"],
        varsayilan_b_flap=args.b_flap_m,
    )
    llt_meta["cdi_kanat_modeli"] = cdi_kaynagi
    cdi_ht = phi_d * (sh / sw) * (cl_ht_ldg ** 2) / (math.pi * arh * tail_eff["e"])
    cdi_ldg = cdi_w + cdi_ht

    # Plain flap ek parazit suruklemesi (1 m aciklik, %30 veter, 30 derece sapma)
    cd0_flap_ek = hesapla_plain_flap_ek_cd0(
        b_w_m=bw,
        b_flap_m=b_flap,
        cf_c=args.flap_veter_orani,
        delta_f_deg=args.flap_acisi_deg,
        model=args.flap_drag_modeli,
        manuel_ek=args.cd_flap_ek,
    )
    cd_ldg = cd0_info["CD0_toplam"] + cd0_flap_ek + args.cd_ldg + cdi_ldg

    # 3) Referans Yaklasma ve Flare (Denklem 23-9..23-13, SI birimlerinde)
    gamma_app_rad = math.radians(args.gamma_app_deg)
    n_flare = 1.296
    r_flare = ((1.2 * v_s0) ** 2) / (args.g * (n_flare - 1.0))
    h_flare = r_flare * (1.0 - math.cos(gamma_app_rad))
    s_flare = r_flare * math.sin(gamma_app_rad)
    s_approach = max(0.0, (args.h_engel_m - h_flare) / math.tan(gamma_app_rad)) if args.h_engel_m > 0 else 0.0

    # 4) Serbest Yuvarlanma (Flaplar hep acik oldugu icin kapatma gecikmesi yoktur; varsayilan t_tepki = 0.0 s)
    t_fr = args.t_tepki
    s_fr = t_fr * v_td

    # 5) Yontem 1: Gudmundsson Ortalama Ivme ile Flapli/Frensiz Yavaslama (Denklem 23-16)
    q_eff = 0.5 * args.rho * (v_eff ** 2)
    lift_eff = q_eff * sw * cl_ldg
    drag_eff = q_eff * sw * cd_ldg
    slope_rad = math.radians(args.pist_egim_deg)
    thrust_idle = args.itki_rolanti_n

    # Fren olmadan, flaplar acikken: T_idle - D_ldg - mu_pist * (W - L) + W * sin(gamma)
    net_decel_force_eff = thrust_idle - drag_eff - args.mu_pist * max(0.0, weight_n - lift_eff) + weight_n * math.sin(slope_rad)
    if net_decel_force_eff >= -1e-4:
        raise ModelError(
            "yavaslama_yetersiz_duramaz",
            f"V_eff={v_eff:.2f} m/s hizinda net yavaslama kuvveti >= 0 ({net_decel_force_eff:.3f} N)",
        )

    a_decel_avg = (args.g / weight_n) * net_decel_force_eff
    s_br_avg = -(v_td ** 2) / (2.0 * a_decel_avg)
    t_br_avg = -v_td / a_decel_avg

    # 6) Yontem 2: Zaman Adimli Sayisal Integrasyon (Denklem 23-1 / 23-2, dt = 0.01 s)
    dt = 0.01
    v, s_br_num, t_br_num = v_td, 0.0, 0.0
    durabildi_num = False
    for _ in range(int(120.0 / dt)):
        q = 0.5 * args.rho * v * v
        l_n = q * sw * cl_ldg
        d_n = q * sw * cd_ldg
        f_net = thrust_idle - d_n - args.mu_pist * max(0.0, weight_n - l_n) + weight_n * math.sin(slope_rad)
        if f_net >= -1e-4:
            break
        accel = (args.g / weight_n) * f_net
        v_next = v + accel * dt
        if v_next <= 0.0:
            dt_frac = -v / accel
            s_br_num += v * dt_frac + 0.5 * accel * (dt_frac ** 2)
            t_br_num += dt_frac
            durabildi_num = True
            break
        s_br_num += v * dt + 0.5 * accel * (dt ** 2)
        t_br_num += dt
        v = v_next

    if not durabildi_num:
        raise ModelError("yavaslama_yetersiz_duramaz", "Zaman adimli integrasyonda ucak duramadi.")

    s_g_avg = s_fr + s_br_avg
    s_g_num = s_fr + s_br_num
    t_g_avg = t_fr + t_br_avg
    t_g_num = t_fr + t_br_num

    s_g_kriter = s_g_num if args.yontem == "sayisal" else s_g_avg
    t_g_kriter = t_g_num if args.yontem == "sayisal" else t_g_avg

    tam_kutu_icinde = s_g_kriter <= args.hedef_mesafe
    teker_kutu_icinde = s_fr <= args.hedef_mesafe
    if tam_kutu_icinde:
        kural_puani_60 = 60.0
    elif teker_kutu_icinde:
        kural_puani_60 = 40.0
    else:
        kural_puani_60 = 20.0
    kural_puani_m3_20 = 20.0

    return {
        "llt_meta": llt_meta,
        "CL_max_flapli": wing_stall["cl_max"],
        "alpha_stall_flapli_deg": wing_stall["stall"],
        "V_S0_m_s": v_s0,
        "V_REF_m_s": v_ref,
        "V_TD_m_s": v_td,
        "V_eff_m_s": v_eff,
        "Re_w_eff": cd0_info["Re_w"],
        "CL_w_LDG": cl_w_ldg,
        "CL_HT_LDG": cl_ht_ldg,
        "CL_LDG": cl_ldg,
        "CD0_toplam": cd0_info["CD0_toplam"],
        "CD0_flap_ek": cd0_flap_ek,
        "CDi_LDG": cdi_ldg,
        "CD_LDG": cd_ldg,
        "L_eff_N": lift_eff,
        "D_eff_N": drag_eff,
        "a_decel_avg_m_s2": a_decel_avg,
        "S_A_yaklasma_m": s_approach,
        "h_F_flare_m": h_flare,
        "S_F_flare_m": s_flare,
        "S_FR_tepki_m": s_fr,
        "S_BR_ort_ivme_m": s_br_avg,
        "S_BR_sayisal_m": s_br_num,
        "S_G_inis_ort_ivme_m": s_g_avg,
        "sure_inis_ort_ivme_s": t_g_avg,
        "S_G_inis_sayisal_m": s_g_num,
        "sure_inis_sayisal_s": t_g_num,
        "S_G_inis_kriter_m": s_g_kriter,
        "sure_inis_kriter_s": t_g_kriter,
        "S_LDG_toplam_m": s_approach + s_flare + s_g_kriter,
        "tam_kutu_icinde": tam_kutu_icinde,
        "kural_puani_60": kural_puani_60,
        "kural_puani_m3_20": kural_puani_m3_20,
    }


def calculate(mass_rows: list[dict], args) -> list[dict]:
    mass_rows = performans_adaylarini_hazirla(mass_rows, args.pervane)
    llt_flap_path = resolve_input(args.llt_flap, ["llt_flapli_coklu_re.csv"])
    flap_table = LLTTable.read(llt_flap_path, flapped=True)
    cdi_inv_flap_index = cdi_inv_tablosu_oku(llt_flap_path)
    drag_flap = read_csv(
        resolve_input(
            args.drag_flap,
            ["openvsp_llt_flapli_aday_ozet.csv", "openvsp_llt_flapli_polar_detay.csv"],
        )
    )

    drag_flap_idx: dict = {}
    for row in drag_flap:
        drag_flap_idx.setdefault(wing_key(row), []).append(row)

    llt_cache = {
        "_csv_flap": flap_table,
        "_drag_flap": drag_flap_idx,
        "_cdi_inv_flap": cdi_inv_flap_index,
    }
    base_landing_cache: dict[str, dict | Exception] = {}

    output = []
    for index, mass in enumerate(mass_rows, 1):
        kanat_profil = Path(str(mass.get("kanat_airfoil") or mass.get("profil") or "")).stem.strip()
        flap_profil = f"{kanat_profil}_flap" if kanat_profil else ""
        out = {
            **kimlik_alanlari(mass),
            "aday_no": index,
            "kanat_airfoil": kanat_profil,
            "flap_airfoil": flap_profil,
            "durum": "",
            "aciklama": "",
            "inis_20m_basarili": False,
            "S_G_inis_kriter_m": "",
            "S_G_inis_ort_ivme_m": "",
            "S_G_inis_sayisal_m": "",
            "puan_M1_inis_60": 0.0,
            "puan_M2_inis_60": 0.0,
            "puan_M3_manuel_inis_20": 0.0,
            "resmi_inis_puani_140": 0.0,
            "yontem": args.yontem,
            "flap_drag_modeli": args.flap_drag_modeli,
            "rho_kg_m3": args.rho,
            "mu_pist_frensiz": args.mu_pist,
            "alpha_LDG_deg": args.alpha_ldg,
            "hedef_mesafe_m": args.hedef_mesafe,
        }
        try:
            if not flap_profil:
                raise ModelError("flap_bulunamadi", "Adayda kanat_airfoil bos.")

            validate_geometry_consistency(mass)
            m_yuklu = number(mass, "total_kutle_kg", True) + args.ek_cihaz_kutlesi_kg
            m_susuz_raw = (
                number(mass, "total_susuz_kutle_kg", True)
                if mass.get("total_susuz_kutle_kg") not in (None, "")
                else number(mass, "total_kutle_kg", True)
            )
            m_susuz = m_susuz_raw + args.ek_cihaz_kutlesi_kg
            if m_susuz > m_yuklu + 1e-8:
                raise ModelError("kutle_hatasi", f"Susuz kutle ({m_susuz:.3f} kg) dolu kutleden ({m_yuklu:.3f} kg) buyuk.")

            sw = aday_degeri_al(mass, "S_w_m2")
            bw = aday_degeri_al(mass, "b_w_m")
            l_govde = aday_degeri_al(mass, "govde_uzunlugu_m", varsayilan=1.2)
            b_flap = aday_degeri_al(mass, "b_flap_m", varsayilan=min(args.b_flap_m, bw))

            out.update(
                kutle_inis_susuz_kg=m_susuz,
                S_w_m2=sw,
                b_w_m=bw,
                b_flap_m=b_flap,
                flap_aciklik_orani=b_flap / bw,
                flap_veter_orani=args.flap_veter_orani,
                flap_acisi_deg=args.flap_acisi_deg,
                AR_w=aday_degeri_al(mass, "AR_w"),
                L_govde_m=l_govde,
                govde_aday_no=mass.get("govde_aday_no", ""),
            )

            if m_yuklu > 10.0:
                raise ModelError("mtom_10kg_asimi", f"Kural T2.2.1 ihlali: MTOM={m_yuklu:.3f} kg > 10.0 kg")
            if max(bw, l_govde) > 4.0:
                raise ModelError("boyut_4m_asimi", f"Kural T2.3.1 ihlali: Maks boyut={max(bw, l_govde):.3f} m > 4.0 m")

            base_id = out["temel_aday_id"]
            if base_id not in base_landing_cache:
                try:
                    base_landing_cache[base_id] = solve_landing_for_mass(m_susuz, mass, args, llt_cache)
                except (ModelError, TirmanisModelError, LLTError, KeyError, FileNotFoundError) as exc:
                    base_landing_cache[base_id] = exc
            cached = base_landing_cache[base_id]
            if isinstance(cached, Exception):
                raise cached
            res = cached

            if res["V_REF_m_s"] > MAX_AIRSPEED_40KTS_MS:
                raise ModelError(
                    "hiz_40kts_asimi",
                    f'Kural T2.6.1 ihlali: V_REF={res["V_REF_m_s"]:.2f} m/s > 40 kts ({MAX_AIRSPEED_40KTS_MS:.2f} m/s)',
                )

            puan_60 = res["kural_puani_60"]
            puan_m3_20 = res["kural_puani_m3_20"]
            basarili_20m = res["tam_kutu_icinde"]
            out.update(
                CL_max_flapli=res["CL_max_flapli"],
                alpha_stall_flapli_deg=res["alpha_stall_flapli_deg"],
                V_S0_m_s=res["V_S0_m_s"],
                V_REF_m_s=res["V_REF_m_s"],
                V_TD_m_s=res["V_TD_m_s"],
                V_eff_m_s=res["V_eff_m_s"],
                Re_w_eff=res["Re_w_eff"],
                CL_LDG=res["CL_LDG"],
                CD0_toplam=res["CD0_toplam"],
                CD0_flap_ek=res["CD0_flap_ek"],
                CDi_LDG=res["CDi_LDG"],
                CD_LDG=res["CD_LDG"],
                L_eff_N=res["L_eff_N"],
                D_eff_N=res["D_eff_N"],
                a_decel_avg_m_s2=res["a_decel_avg_m_s2"],
                S_A_yaklasma_m=res["S_A_yaklasma_m"],
                h_F_flare_m=res["h_F_flare_m"],
                S_F_flare_m=res["S_F_flare_m"],
                S_FR_tepki_m=res["S_FR_tepki_m"],
                S_BR_ort_ivme_m=res["S_BR_ort_ivme_m"],
                S_BR_sayisal_m=res["S_BR_sayisal_m"],
                S_G_inis_ort_ivme_m=res["S_G_inis_ort_ivme_m"],
                sure_inis_ort_ivme_s=res["sure_inis_ort_ivme_s"],
                S_G_inis_sayisal_m=res["S_G_inis_sayisal_m"],
                sure_inis_sayisal_s=res["sure_inis_sayisal_s"],
                S_G_inis_kriter_m=res["S_G_inis_kriter_m"],
                sure_inis_kriter_s=res["sure_inis_kriter_s"],
                S_LDG_toplam_m=res["S_LDG_toplam_m"],
                inis_20m_basarili=basarili_20m,
                puan_M1_inis_60=puan_60,
                puan_M2_inis_60=puan_60,
                puan_M3_manuel_inis_20=puan_m3_20,
                resmi_inis_puani_140=2.0 * puan_60 + puan_m3_20,
                durum="uygun" if basarili_20m else "mesafe_asimi_20m",
                aciklama=(
                    "" if basarili_20m
                    else f'Flapli/frensiz S_G_inis={res["S_G_inis_kriter_m"]:.2f} m > 20 m (M1/M2: {puan_60:.0f}/60, M3: {puan_m3_20:.0f}/20)'
                ),
            )
            out.update(res["llt_meta"])
        except (ModelError, TirmanisModelError, LLTError, KeyError, FileNotFoundError) as exc:
            status = getattr(exc, "status", "veri_hatasi")
            out["durum"], out["aciklama"] = status, str(exc)
        output.append(out)

    return output


def resolve_input(explicit, names):
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise ValueError(f"Girdi bulunamadi: {path}")
        return path
    directories = [ROOT / "veriler", ROOT, ROOT.parent, ROOT / "Scripts", ROOT.parent / "Scripts"]
    for directory in directories:
        for name in names:
            path = directory / name
            if path.exists():
                return path
    raise ValueError(f"Girdi bulunamadi: {names}. Dosya yolunu komut satirinda belirtin.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag in ("kutle", "llt-flap", "drag-flap", "llt-flapsiz", "drag-flapsiz"):
        parser.add_argument("--" + flag, type=Path)
    parser.add_argument("--cikti", type=Path, default=ROOT / "inis_sonuclari.csv")
    for flag, default in [
        ("hedef-mesafe", 20.0),
        ("v-td-katsayi", 1.1),
        ("t-tepki", 0.0),
        ("rho", 1.175),
        ("mu", 1.789e-5),
        ("g", 9.80665),
        ("mu-pist", 0.08),
        ("alpha-ldg", 0.0),
        ("kuyruk-oturma", 0.0),
        ("h-kanat", 0.0),
        ("b-flap-m", 1.0),          # 1.0 metre toplam plain flap acikligi
        ("flap-veter-orani", 0.30), # %30 veter (cf / c = 0.30)
        ("flap-acisi-deg", 30.0),   # 30 derece plain flap sapma acisi
        ("cd-ldg", 0.0),
        ("cd-flap-ek", 0.0),        # Model uzerine eklenecek manuel ekstra terim
        ("itki-rolanti-n", 0.0),
        ("gamma-app-deg", 3.0),
        ("h-engel-m", 0.0),
        ("pist-egim-deg", 0.0),
        ("ek-cihaz-kutlesi-kg", 0.0),
    ]:
        parser.add_argument("--" + flag, type=float, default=default)
    parser.add_argument(
        "--flap-drag-modeli",
        choices=["gudmundsson_sin2", "gudmundsson_lineer", "kapali"],
        default="gudmundsson_sin2",
        help="Plain flap ek parazit surukleme formulu (varsayilan: gudmundsson_sin2).",
    )
    parser.add_argument("--pervane", help="Yalniz pervane alani bos eski adaylar icin acik varsayilan.")
    parser.add_argument("--yontem", choices=["ort_ivme", "sayisal"], default="ort_ivme",
                        help="20m baraji ve puanlama icin baz alinacak yontem (her iki yontem de CSVye yazilir).")
    parser.add_argument("--llt-re-kontrol", action="store_true", help="Alt sinir katsayisi kabullerini reddet.")
    args = parser.parse_args(argv)

    try:
        masses = read_csv(resolve_input(args.kutle, ["kanat_kuyruk_govde_kutleli.csv"]))
        output = calculate(masses, args)
        csv_yaz(output, args.cikti)

        counts: dict[str, int] = {}
        for row in output:
            counts[row["durum"]] = counts.get(row["durum"], 0) + 1
        print(f"{len(output)} flapli/frensiz yer kosulu inis adayi yazildi: {args.cikti.resolve()}")
        print("Durumlar: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
        return 0
    except (OSError, ValueError, KeyError) as exc:
        print(f"HATA: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())