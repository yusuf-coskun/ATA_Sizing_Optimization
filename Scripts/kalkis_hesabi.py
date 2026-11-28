"""Flaplı uçak adayları için Gudmundsson Bölüm 18 ve IMechE UAS Challenge 2027 Kuralları bazlı kalkış kodu.

Yeni '<kanat_airfoil>_flap' adlandırma standardına göre güncellenmiştir:
- Her adayın 'kanat_airfoil' adına (ör. 'clarkysm-il') doğrudan '_flap' eklenerek
  'clarkysm-il_flap' profili ve poları çağrılır.
- Pervaneler ana.py tarafından adaylara atanır; burada yeniden caprazlanmaz.
- Pist sürtünme katsayısı mu = 0.03.
- Plain flap (duz flap) acilmasindan kaynaklanan basinc/akis ayrilmasi ek parazit suruklemesi (Delta_CD0_flap)
  Gudmundsson / McCormick / Roskam duz flap formuluyle (b_flap = 1.0 m, cf/c = 0.30, delta_f = 30 deg)
  hesaplanarak toplam suruklemeye eklenir:
  * gudmundsson_sin2 (Varsayilan):
    Delta_CD0_flap = 0.90 * (cf / c)^1.38 * (S_flap / S_w) * sin^2(delta_f)
  * gudmundsson_lineer (Gudmundsson Denklem 16-59):
    Delta_CD0_flap = 0.0016 * (cf / c) * (S_flap / S_w) * max(0, delta_f_deg - 10)
- UAS Challenge 2027 Kuralları (M3.2.1, M3.3.1, M3.3.6, T2.8.1) puanlaması uygulanır.
- Kısmi flaplı kanatta kesit tanımlı LLT'den gelen CDi_inv(Re, alpha) verisi varsa
  yer etkisi ve gövde/viskoz düzeltmesiyle doğrudan kullanılır; eski CSV'lerde
  sabit Oswald faktörüyle geriye uyumlu fallback uygulanır.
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

from llt_csv_okuyucu import LLTTable, LLTError
from tirmanis_hesabi import ModelError, find_drag, calc_cd0, wing_key
from aday_pervane import (GERILIM_V, elektrik_gucu, kimlik_alanlari,
                            performans_adaylarini_hazirla)

MAX_AIRSPEED_40KTS_MS = 40.0 * 0.514444  # Kural T2.6.1: 40 kts = 20.5778 m/s
LLT_K_FUS = 0.995
LLT_K_VISC = 0.007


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
      * 'gudmundsson_lineer': Delta_CD0_flap = 0.0016 * (cf/c) * (S_flap/S_w) * max(0, delta_f_deg - 10)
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


def aday_degeri_al(row, *keys, varsayilan=None):
    for key in keys:
        if row.get(key) not in (None,''): return number(row,key)
    if varsayilan is not None: return float(varsayilan)
    raise ModelError('veri_hatasi',f'Eksik alan: {keys}')


def number(row: dict, key: str, positive: bool = False) -> float:
    try:
        val = float(row[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ModelError('veri_hatasi', f'Eksik/gecersiz sayi: {key}') from exc
    if not math.isfinite(val) or (positive and val <= 0):
        raise ModelError('veri_hatasi', f'Gecersiz {key}: {val}')
    return val


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as stream:
        sample = stream.read(4096)
        stream.seek(0)
        delimiter = ';' if sample.splitlines()[0].count(';') > sample.splitlines()[0].count(',') else ','
        rows = list(csv.DictReader(stream, delimiter=delimiter))
    if not rows:
        raise ValueError(f'Bos CSV: {path}')
    return rows


def bracket(values, target: float, label: str) -> tuple[float, float, float]:
    xs = sorted(set(values))
    if not xs or target < xs[0] - 1e-8 or target > xs[-1] + 1e-8:
        raise ModelError('veri_araligi_disinda', f'{label}: hedef={target:g}, mevcut=[{xs[0]:g}..{xs[-1]:g}]')
    target = min(max(target, xs[0]), xs[-1])
    i = bisect.bisect_left(xs, target)
    if i < len(xs) and abs(xs[i] - target) < 1e-8:
        return xs[i], xs[i], 0.0
    lo, hi = xs[i - 1], xs[i]
    return lo, hi, (target - lo) / (hi - lo)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def interp_curve(curve: dict[float, float], alpha: float) -> float:
    lo, hi, t = bracket(curve, alpha, 'Hucum acisi')
    return lerp(curve[lo], curve[hi], t)


def _cdi_anahtari(row: dict) -> tuple[str, str, float, float]:
    kanat = Path(str(row.get('kanat_airfoil') or row.get('profil') or '')).stem.strip().lower()
    flap = Path(str(row.get('flap_airfoil') or (f'{kanat}_flap' if kanat else ''))).stem.strip().lower()
    ar_w = round(float(row['AR_w']), 4)
    if row.get('flap_aciklik_orani') not in (None, ''):
        oran = float(row['flap_aciklik_orani'])
    else:
        bw = float(row['b_w_m'])
        b_flap = float(row['b_flap_m']) if row.get('b_flap_m') not in (None, '') else min(1.0, bw)
        oran = b_flap / bw
    return (kanat, flap, ar_w, round(oran, 4))


def cdi_inv_tablosu_oku(path: Path) -> dict[tuple[str, str, float, float], dict[float, dict[float, float]]]:
    """llt_flapli_coklu_re.csv icindeki opsiyonel CDi_inv sutununu indeksler (llt_csv_okuyucu ile geriye uyumlu)."""
    indeks: dict[tuple[str, str, float, float], dict[float, dict[float, float]]] = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        sample = stream.read(4096)
        stream.seek(0)
        delimiter = ';' if sample.splitlines()[0].count(';') > sample.splitlines()[0].count(',') else ','
        reader = csv.DictReader(stream, delimiter=delimiter)
        if not reader.fieldnames or 'CDi_inv' not in reader.fieldnames:
            return indeks
        for row in reader:
            if row.get('CDi_inv') in (None, ''):
                continue
            try:
                key = _cdi_anahtari(row)
                re_val = float(row.get('Re_aday') or row.get('Re_flapsiz'))
                alpha_val = float(row['alpha_deg'])
                cdi_inv = float(row['CDi_inv'])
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
) -> float | None:
    if not cdi_index:
        return None
    try:
        key = _cdi_anahtari(aday)
    except (KeyError, TypeError, ValueError):
        return None
    re_map = cdi_index.get(key)
    if not re_map:
        return None
    re_list = sorted(re_map.keys())
    re_clamped = min(max(float(re_hedef), re_list[0]), re_list[-1])
    lo, hi, t = bracket(re_list, re_clamped, 'CDi_inv Re')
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
) -> tuple[float, str]:
    """Kesit tanimli LLT CDi_inv(alpha) varsa onu kullanir; yoksa sabit Oswald fallback'ine doner."""
    cdi_inv = None
    if wing_eff.get('cdi_inv_curve'):
        cdi_inv = interp_curve(wing_eff['cdi_inv_curve'], alpha_deg)
    elif cdi_index and aday is not None and re_hedef is not None:
        cdi_inv = cdi_inv_interpole_et(cdi_index, aday, re_hedef, alpha_deg)

    if cdi_inv is not None and math.isfinite(cdi_inv):
        return phi_d * (cdi_inv / LLT_K_FUS) + LLT_K_VISC * (cl_w ** 2), 'kesit_tanimli_llt'

    return phi_d * (cl_w ** 2) / (math.pi * arw * wing_eff['e']), 'oswald_fallback'


def index_propellers(prop_rows: list[dict], throttle: float, voltage: float, mode: str) -> dict[str, dict[float, dict]]:
    prop_map: dict[str, dict[float, dict]] = {}
    for row in prop_rows:
        prop = row['pervane'].strip()
        gaz = number(row, 'gaz_yuzde')
        if not math.isclose(gaz, throttle, abs_tol=1e-4):
            continue
        v = number(row, 'hiz_m_s')
        itki = number(row, 'itki_n')
        guc, kaynak = elektrik_gucu(row, voltage, mode)
        point = {'itki_N': itki, 'guc_W': guc, 'kaynak': kaynak}
        curve = prop_map.setdefault(prop, {})
        if v in curve and curve[v] != point:
            raise ValueError(f'Celisen pervane/gaz/hiz verisi: {prop}, {gaz}, {v}')
        curve[v] = point
    return prop_map


def thrust_at_speed(speed_map: dict[float, dict], speed: float) -> tuple[float, float, str]:
    lo, hi, f = bracket(speed_map, speed, 'Pervane hizi')
    a, b = speed_map[lo], speed_map[hi]
    return (
        lerp(a['itki_N'], b['itki_N'], f),
        lerp(a['guc_W'], b['guc_W'], f),
        a['kaynak'],
    )


def solve_takeoff_for_mass(
    mass_kg: float,
    aday: dict,
    kanat_profil: str,
    flap_profil: str,
    kuyruk_profil: str,
    oran_flap: float,
    speed_map: dict[float, dict],
    flapsiz_indeks: dict,
    flapli_indeks: dict,
    args,
    llt_cache: dict,
) -> dict:
    weight_n = mass_kg * args.g
    sw = aday_degeri_al(aday, 'S_w_m2')
    sh = aday_degeri_al(aday, 'S_HT_m2', 'S_h_m2')
    bw = aday_degeri_al(aday, 'b_w_m')
    cw = aday_degeri_al(aday, 'c_root_w_m', 'c_w_m')
    arw = aday_degeri_al(aday, 'AR_w')
    arh = aday_degeri_al(aday, 'AR_HT', 'AR_h', varsayilan=4.0)
    b_flap = aday_degeri_al(aday, 'b_flap_m', varsayilan=min(getattr(args, 'b_flap_m', 1.0), bw))

    table = llt_cache['_csv']
    local_cache = {}
    def state_at_re(re_val):
        if re_val not in local_cache:
            velocity = re_val*args.mu/(args.rho*cw)
            local_cache[re_val] = table.values_for(aday,velocity,args.rho,args.mu,args.llt_re_kontrol)
        return local_cache[re_val]
    def get_flapped_wing(re_val):
        return state_at_re(re_val)[0]

    # 1) Stall Hızı (V_S1) ve Re_stall Sabit Nokta İterasyonu
    v_stall = 10.0
    wing_stall = None
    for _ in range(80):
        re_stall = args.rho * max(v_stall, 1.0) * cw / args.mu
        wing_stall = get_flapped_wing(re_stall)
        v_new = math.sqrt((2.0 * weight_n) / (args.rho * sw * wing_stall['cl_max']))
        if abs(v_new - v_stall) < 1e-4:
            v_stall = v_new
            break
        v_stall = v_new

    else:
        raise ModelError("stall_yakinsamadi", "Reynolds/stall hizi iterasyonu yakinsamadi.")
    wing_stall = get_flapped_wing(args.rho*v_stall*cw/args.mu)
    v_lof = args.v_lof_katsayi * v_stall
    v_eff = v_lof / math.sqrt(2.0)  # Gudmundsson Denklem (18-22) etkin ortalama hız

    # 2) Etkin Hızda (V_eff) Gerçek Reynolds ile OpenVSP CD0 ve Flaplı LLT
    drag_row = find_drag(aday,llt_cache['_drag'].get(wing_key(aday),[]))
    cd0_info = calc_cd0(aday,drag_row,v_eff,args.rho,args.mu)
    wing_eff,tail_eff,llt_meta,_ = state_at_re(cd0_info['Re_w'])
    stall_meta=state_at_re(args.rho*v_stall*cw/args.mu)[2]
    llt_meta = dict(llt_meta)
    llt_meta.update(llt_Re_w_stall=stall_meta['llt_Re_w_ucus'],
                    llt_stall_alt_sinir_varsayimi=stall_meta['llt_kanat_alt_sinir_varsayimi'])

    cl_w_to = interp_curve(wing_eff['curve'], args.alpha_to)
    cl_ht_to = tail_eff['slope'] * (args.alpha_to + args.kuyruk_oturma)
    cl_to = cl_w_to + (sh / sw) * cl_ht_to

    if args.h_kanat > 0:
        phi_d = ((16.0 * args.h_kanat / bw) ** 2) / (1.0 + (16.0 * args.h_kanat / bw) ** 2)
    else:
        phi_d = 1.0

    cdi_w, cdi_kaynagi = kanat_cdi_hesapla(
        wing_eff=wing_eff,
        cl_w=cl_w_to,
        alpha_deg=args.alpha_to,
        arw=arw,
        phi_d=phi_d,
        cdi_index=llt_cache.get('_cdi_inv'),
        aday=aday,
        re_hedef=cd0_info['Re_w'],
    )
    llt_meta['cdi_kanat_modeli'] = cdi_kaynagi
    cdi_ht = phi_d * (sh / sw) * (cl_ht_to ** 2) / (math.pi * arh * tail_eff['e'])
    cdi_to = cdi_w + cdi_ht
    # Plain flap ek parazit suruklemesi (1 m aciklik, %30 veter, 30 derece sapma)
    cd0_flap_ek = hesapla_plain_flap_ek_cd0(
        b_w_m=bw,
        b_flap_m=b_flap,
        cf_c=getattr(args, 'flap_veter_orani', 0.30),
        delta_f_deg=getattr(args, 'flap_acisi_deg', 30.0),
        model=getattr(args, 'flap_drag_modeli', 'gudmundsson_sin2'),
        manuel_ek=args.cd_flap_ek,
    )
    cd_to = cd0_info['CD0_toplam'] + cd0_flap_ek + args.cd_ldg + cdi_to

    # 3) Yöntem 1: Gudmundsson Ortalama İvme Yöntemi (Denklem 18-22)
    q_eff = 0.5 * args.rho * (v_eff ** 2)
    lift_eff = q_eff * sw * cl_to
    drag_eff = q_eff * sw * cd_to
    thrust_eff, power_eff, guc_kaynagi = thrust_at_speed(speed_map, v_eff)
    thrust_statik, _, _ = thrust_at_speed(speed_map, 0.0)

    net_force_eff = thrust_eff - drag_eff - args.mu_pist * max(0.0, weight_n - lift_eff)
    if net_force_eff <= 1e-4:
        raise ModelError(
            'itki_yetersiz_kalkamaz',
            f'V_eff={v_eff:.2f} m/s hizinda net kuvvet <= 0 ({net_force_eff:.3f} N)',
        )

    a_avg = (args.g / weight_n) * net_force_eff
    s_g_avg = (v_lof ** 2) / (2.0 * a_avg)
    t_to_avg = v_lof / a_avg
    wh_to_avg = power_eff * t_to_avg / 3600.0
    mah_to_avg = 1000.0 * wh_to_avg / args.gerilim

    # 4) Yöntem 2: Gudmundsson Zaman Adımlı Sayısal İntegrasyon (Denklem 18-12..17)
    dt = 0.01
    v, s_num, t_num, energy_j = 0.0, 0.0, 0.0, 0.0
    kalkabildi_num = False
    for _ in range(int(60.0 / dt)):
        t_n, p_w, _ = thrust_at_speed(speed_map, v)
        q = 0.5 * args.rho * v * v
        l_n = q * sw * cl_to
        d_n = q * sw * cd_to
        f_net = t_n - d_n - args.mu_pist * max(0.0, weight_n - l_n)
        if f_net <= 1e-4:
            break
        accel = (args.g / weight_n) * f_net
        v_next = v + accel * dt
        if v_next >= v_lof:
            dt_frac = (v_lof - v) / accel
            s_num += v * dt_frac + 0.5 * accel * (dt_frac ** 2)
            t_num += dt_frac
            energy_j += p_w * dt_frac
            kalkabildi_num = True
            break
        s_num += v * dt + 0.5 * accel * (dt ** 2)
        t_num += dt
        energy_j += p_w * dt
        v = v_next

    if not kalkabildi_num:
        raise ModelError('itki_yetersiz_kalkamaz', 'Zaman adimli integrasyonda V_LOF hizina ulasilamadi.')

    wh_to_num = energy_j / 3600.0
    mah_to_num = 1000.0 * wh_to_num / args.gerilim

    s_kriter = s_num if args.yontem == 'sayisal' else s_g_avg
    wh_kriter = wh_to_num if args.yontem == 'sayisal' else wh_to_avg
    mah_kriter = mah_to_num if args.yontem == 'sayisal' else mah_to_avg

    kutu_icinde = s_kriter <= args.hedef_mesafe
    kural_puani_20 = 20.0 if kutu_icinde else 5.0

    return {
        'llt_meta': llt_meta,
        'CL_max_flapli': wing_stall['cl_max'],
        'alpha_stall_deg': wing_stall['stall'],
        'V_stall_m_s': v_stall,
        'V_LOF_m_s': v_lof,
        'V_eff_m_s': v_eff,
        'Re_w_eff': cd0_info['Re_w'],
        'CL_w_TO': cl_w_to,
        'CL_HT_TO': cl_ht_to,
        'CL_TO': cl_to,
        'CD0_toplam': cd0_info['CD0_toplam'],
        'CD0_flap_ek': cd0_flap_ek,
        'CDi_TO': cdi_to,
        'CD_TO': cd_to,
        'T_statik_N': thrust_statik,
        'T_W_statik': thrust_statik / weight_n,
        'L_eff_N': lift_eff,
        'D_eff_N': drag_eff,
        'T_eff_N': thrust_eff,
        'a_avg_m_s2': a_avg,
        'S_G_ort_ivme_m': s_g_avg,
        'sure_ort_ivme_s': t_to_avg,
        'tuketim_ort_ivme_mAh': mah_to_avg,
        'enerji_ort_ivme_Wh': wh_to_avg,
        'S_G_sayisal_m': s_num,
        'sure_sayisal_s': t_num,
        'tuketim_sayisal_mAh': mah_to_num,
        'enerji_sayisal_Wh': wh_to_num,
        'S_ROT_1s_m': v_lof * 1.0,
        'S_G_kriter_m': s_kriter,
        'sure_kriter_s': t_num if args.yontem == 'sayisal' else t_to_avg,
        'tuketim_kriter_mAh': mah_kriter,
        'enerji_kriter_Wh': wh_kriter,
        'guc_kaynagi': guc_kaynagi,
        'kutu_20m_icinde': kutu_icinde,
        'kural_puani_20': kural_puani_20,
    }


def calculate(mass_rows: list[dict], prop_map: dict[str, dict[float, dict]], args) -> list[dict]:
    mass_rows = performans_adaylarini_hazirla(mass_rows, args.pervane)
    flapsiz_indeks = flapli_indeks = None
    llt_path = resolve_input(args.llt,['llt_flapli_coklu_re.csv'])
    table = LLTTable.read(llt_path,flapped=True)
    cdi_inv_index = cdi_inv_tablosu_oku(llt_path)
    drags=read_csv(resolve_input(args.drag,
    ['openvsp_llt_flapli_aday_ozet.csv','openvsp_llt_flapli_polar_detay.csv']))
    drag_index={}
    for row in drags: drag_index.setdefault(wing_key(row),[]).append(row)
    llt_cache={'_csv':table,'_drag':drag_index,'_cdi_inv':cdi_inv_index}
    
    output = []
    aday_sayaci = 0

    for mass in mass_rows:
        kanat_profil = Path(str(mass.get('kanat_airfoil') or mass.get('profil') or '')).stem.strip()
        kuyruk_profil = Path(str(mass.get('kuyruk_airfoil') or mass.get('ht_airfoil') or 'naca0010')).stem.strip()
        flap_profil = f"{kanat_profil}_flap" if kanat_profil else ""

        prop_list = [mass['pervane']]

        for prop in prop_list:
            aday_sayaci += 1
            out = {
                **kimlik_alanlari(mass),
                'aday_no': aday_sayaci,
                'kanat_airfoil': kanat_profil,
                'flap_airfoil': flap_profil,
                'pervane': prop,
                'durum': '',
                'aciklama': '',
                'kalkis_20m_basarili': False,
                'puan_M1_bos_kalkis_20': 0.0,
                'puan_M2_yuklu_kalkis_20': 0.0,
                'puan_M3_manuel_kalkis_20': 0.0,
                'resmi_kalkis_puani_60': 0.0,
                'tasarim_kalkis_puani_100': 0.0,
                'yontem': args.yontem,
                'flap_drag_modeli': getattr(args, 'flap_drag_modeli', 'gudmundsson_sin2'),
                'gaz_yuzde': args.gaz_yuzde,
                'gerilim_V': args.gerilim,
                'rho_kg_m3': args.rho,
                'mu_pist': args.mu_pist,
                'alpha_TO_deg': args.alpha_to,
                'hedef_mesafe_m': args.hedef_mesafe,
            }
            try:
                if not flap_profil:
                    raise ModelError('flap_bulunamadi', 'Adayda kanat_airfoil bos.')
                if prop not in prop_map:
                    raise ModelError('pervane_bulunamadi', f'{prop} @ %{args.gaz_yuzde:g} gaz verisi yok.')

                m_yuklu = number(mass, 'total_kutle_kg', True) + args.ek_cihaz_kutlesi_kg
                m_susuz = float(mass.get('total_susuz_kutle_kg') or m_yuklu) + args.ek_cihaz_kutlesi_kg
                m_su_kg = max(0.0, m_yuklu - m_susuz)

                sw = aday_degeri_al(mass, 'S_w_m2')
                sh = aday_degeri_al(mass, 'S_HT_m2', 'S_h_m2')
                bw = aday_degeri_al(mass, 'b_w_m')
                arw = aday_degeri_al(mass, 'AR_w')
                arh = aday_degeri_al(mass, 'AR_HT', 'AR_h', varsayilan=4.0)
                l_govde = aday_degeri_al(mass, 'govde_uzunlugu_m', varsayilan=1.2)
                b_flap = aday_degeri_al(mass, 'b_flap_m', varsayilan=min(getattr(args, 'b_flap_m', 1.0), bw))
                oran_flap = b_flap / bw

                out.update(
                    kutle_M2_yuklu_kg=m_yuklu,
                    kutle_M1_susuz_kg=m_susuz,
                    su_payload_kg=m_su_kg,
                    payload_kutle_orani=m_su_kg / m_yuklu if m_yuklu > 0 else 0.0,
                    S_w_m2=sw,
                    S_HT_m2=sh,
                    b_w_m=bw,
                    b_flap_m=b_flap,
                    flap_aciklik_orani=oran_flap,
                    flap_veter_orani=getattr(args, 'flap_veter_orani', 0.30),
                    flap_acisi_deg=getattr(args, 'flap_acisi_deg', 30.0),
                    AR_w=arw,
                    AR_HT=arh,
                    L_govde_m=l_govde,
                    govde_aday_no=mass.get('govde_aday_no', ''),
                )

                if m_yuklu > 10.0:
                    raise ModelError('mtom_10kg_asimi', f'Kural T2.2.1 ihlali: MTOM={m_yuklu:.3f} kg > 10.0 kg')
                if max(bw, l_govde) > 4.0:
                    raise ModelError('boyut_4m_asimi', f'Kural T2.3.1 ihlali: Maks boyut={max(bw, l_govde):.3f} m > 4.0 m')

                # Mission 2 (Su Yüklü)
                m2 = solve_takeoff_for_mass(
                    m_yuklu, mass, kanat_profil, flap_profil, kuyruk_profil,
                    oran_flap, prop_map[prop], flapsiz_indeks, flapli_indeks, args, llt_cache,
                )

                # M1 verisi eksikse M2 fiziksel sonucu korunur, tam gorev puani verilmez.
                m1_error = None
                try:
                    m1 = solve_takeoff_for_mass(
                        m_susuz, mass, kanat_profil, flap_profil, kuyruk_profil,
                        oran_flap, prop_map[prop], flapsiz_indeks, flapli_indeks, args, llt_cache,
                    )
                except (ModelError, LLTError) as exc:
                    m1_error = str(exc)
                    m1 = {key:None for key in m2}
                    m1['llt_meta'] = {}
                out.update(m2['llt_meta'])
                out.update({k+'_M1':v for k,v in m1['llt_meta'].items()})
                out.update(M1_durum='hesaplanamadi' if m1_error else 'hesaplandi',
                           M1_aciklama=m1_error or '', M2_durum='uygun' if m2['kutu_20m_icinde'] else 'mesafe_asimi_20m',
                           tum_kalkis_gorevleri_hesaplandi=m1_error is None)

                if m2['V_LOF_m_s'] > MAX_AIRSPEED_40KTS_MS:
                    raise ModelError(
                        'hiz_40kts_asimi',
                        f'Kural T2.6.1 ihlali: V_LOF={m2["V_LOF_m_s"]:.2f} m/s > 40 kts ({MAX_AIRSPEED_40KTS_MS:.2f} m/s)',
                    )

                puan_m1 = m1['kural_puani_20']
                puan_m2 = m2['kural_puani_20']
                puan_m3 = m1['kural_puani_20']
                resmi_toplam_60 = None if m1_error else puan_m1 + puan_m2 + puan_m3
                basarili_20m = m2['kutu_20m_icinde']

                out.update(
                    CL_max_flapli=m2['CL_max_flapli'],
                    alpha_stall_flapli_deg=m2['alpha_stall_deg'],
                    V_stall_M2_m_s=m2['V_stall_m_s'],
                    V_LOF_M2_m_s=m2['V_LOF_m_s'],
                    V_eff_M2_m_s=m2['V_eff_m_s'],
                    Re_w_M2_eff=m2['Re_w_eff'],
                    CL_TO=m2['CL_TO'],
                    CD0_toplam=m2['CD0_toplam'],
                    CD0_flap_ek=m2['CD0_flap_ek'],
                    CDi_TO=m2['CDi_TO'],
                    CD_TO=m2['CD_TO'],
                    T_statik_N=m2['T_statik_N'],
                    T_W_M2_statik=m2['T_W_M2_statik'],
                    L_eff_M2_N=m2['L_eff_N'],
                    D_eff_M2_N=m2['D_eff_N'],
                    T_eff_M2_N=m2['T_eff_N'],
                    a_avg_M2_m_s2=m2['a_avg_m_s2'],
                    S_G_M2_ort_ivme_m=m2['S_G_ort_ivme_m'],
                    sure_M2_ort_ivme_s=m2['sure_ort_ivme_s'],
                    tuketim_M2_ort_ivme_mAh=m2['tuketim_ort_ivme_mAh'],
                    enerji_M2_ort_ivme_Wh=m2['enerji_ort_ivme_Wh'],
                    S_G_M2_sayisal_m=m2['S_G_sayisal_m'],
                    sure_M2_sayisal_s=m2['sure_sayisal_s'],
                    tuketim_M2_sayisal_mAh=m2['tuketim_sayisal_mAh'],
                    enerji_M2_sayisal_Wh=m2['enerji_sayisal_Wh'],
                    S_ROT_M2_1s_m=m2['S_ROT_1s_m'],
                    S_G_M2_kriter_m=m2['S_G_kriter_m'],
                    sure_M2_kriter_s=m2['sure_kriter_s'],
                    tuketim_M2_kriter_mAh=m2['tuketim_kriter_mAh'],
                    enerji_M2_kriter_Wh=m2['enerji_kriter_Wh'],
                    V_stall_M1_bos_m_s=m1['V_stall_m_s'],
                    V_LOF_M1_bos_m_s=m1['V_LOF_m_s'],
                    S_G_M1_bos_ort_ivme_m=m1['S_G_ort_ivme_m'],
                    S_G_M1_bos_sayisal_m=m1['S_G_sayisal_m'],
                    S_G_M1_bos_kriter_m=m1['S_G_kriter_m'],
                    tuketim_M1_bos_mAh=m1['tuketim_kriter_mAh'],
                    enerji_M1_bos_Wh=m1['enerji_kriter_Wh'],
                    kalkis_20m_basarili=basarili_20m,
                    puan_M1_bos_kalkis_20=puan_m1,
                    puan_M2_yuklu_kalkis_20=puan_m2,
                    puan_M3_manuel_kalkis_20=puan_m3,
                    resmi_kalkis_puani_60=resmi_toplam_60,
                    durum='kismi_sonuc_M1_hesaplanamadi' if m1_error else ('uygun' if basarili_20m else 'mesafe_asimi_20m'),
                    aciklama=(
                        ('M1: '+m1_error) if m1_error else '' if basarili_20m
                        else f'M2 Yuklu S_G={m2["S_G_kriter_m"]:.2f} m > 20 m (Kural M3.3.1: 20 yerine 5 puan)'
                    ),
                )
            except (ModelError, LLTError, KeyError, FileNotFoundError) as exc:
                status = getattr(exc, 'status', 'veri_hatasi')
                out['durum'], out['aciklama'] = status, str(exc)
            output.append(out)

    uygunlar = [r for r in output if r.get('kalkis_20m_basarili')]
    if uygunlar:
        eff_list = [
            (r['su_payload_kg'] / r['enerji_M2_ort_ivme_Wh']) if r['enerji_M2_ort_ivme_Wh'] > 0 else 0.0
            for r in uygunlar
        ]
        max_eff = max(eff_list) or 1.0
        max_v_stall = max(r['V_stall_M2_m_s'] for r in uygunlar) or 1.0

        for r in uygunlar:
            s_skor = (args.hedef_mesafe - r['S_G_M2_kriter_m']) / args.hedef_mesafe
            aday_eff = (r['su_payload_kg'] / r['enerji_M2_ort_ivme_Wh']) if r['enerji_M2_ort_ivme_Wh'] > 0 else 0.0
            e_skor = aday_eff / max_eff
            v_skor = 1.0 - (r['V_stall_M2_m_s'] / max_v_stall)
            r['tasarim_kalkis_puani_100'] = round(100.0 * (0.50 * s_skor + 0.35 * e_skor + 0.15 * v_skor), 4)

    for r in output:
        if not r.get('kalkis_20m_basarili') and (r.get('resmi_kalkis_puani_60') or 0.0) > 0:
            r['tasarim_kalkis_puani_100'] = round(
                25.0 * (r['resmi_kalkis_puani_60'] / 60.0) * (args.hedef_mesafe / max(r.get('S_G_M2_kriter_m', 40.0), args.hedef_mesafe)),
                4,
            )

    return output


def resolve_input(explicit, names):
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise ValueError(f'Girdi bulunamadi: {path}')
        return path
    directories = [ROOT / 'veriler', ROOT, ROOT.parent, ROOT / 'Scripts', ROOT.parent / 'Scripts']
    for directory in directories:
        for name in names:
            path = directory / name
            if path.exists():
                return path
    raise ValueError(f'Girdi bulunamadi: {names}. Dosya yolunu komut satirinda belirtin.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag in ('kutle', 'itki', 'llt', 'drag'):
        parser.add_argument('--' + flag, type=Path)
    parser.add_argument('--cikti', type=Path, default=ROOT / 'kalkis_sonuclari.csv')
    for flag, default in [
        ('hedef-mesafe', 20.0),
        ('v-lof-katsayi', 1.1),
        ('gaz-yuzde', 100.0),
        ('gerilim', GERILIM_V),
        ('rho', 1.175),
        ('mu', 1.789e-5),
        ('g', 9.80665),
        ('mu-pist', 0.03),
        ('alpha-to', 8.0),
        ('kuyruk-oturma', -2.0),
        ('h-kanat', 0.0),
        ('b-flap-m', 1.0),
        ('flap-veter-orani', 0.30),
        ('flap-acisi-deg', 30.0),
        ('cd-ldg', 0.0),
        ('cd-flap-ek', 0.0),
        ('ek-cihaz-kutlesi-kg', 0.0),
    ]:
        parser.add_argument('--' + flag, type=float, default=default)
    parser.add_argument(
        '--flap-drag-modeli',
        choices=['gudmundsson_sin2', 'gudmundsson_lineer', 'kapali'],
        default='gudmundsson_sin2',
        help='Plain flap ek parazit surukleme formulu (varsayilan: gudmundsson_sin2).',
    )
    parser.add_argument('--pervane', help='Yalniz pervane alani bos eski adaylar icin acik varsayilan.')
    parser.add_argument('--tek-pervane', action='store_true',
        help='Geriye uyumluluk: artik her zaman aday satirindaki pervane kullanilir.')
    parser.add_argument('--yontem', choices=['ort_ivme', 'sayisal'], default='ort_ivme',
        help='20m baraji ve puanlama icin baz alinacak yontem (her iki yontem de CSVye yazilir).')
    parser.add_argument('--tablo-degeri', choices=['auto', 'akim_a', 'guc_w'], default='auto',
        help='auto: guc_w/power_w varsa W, yoksa akim_a * gerilim.')
    parser.add_argument('--llt-re-kontrol', action='store_true', help='Alt sinir katsayisi kabullerini reddet.')
    args = parser.parse_args(argv)

    try:
        masses = read_csv(resolve_input(args.kutle, ['kanat_kuyruk_govde_kutleli.csv']))
        props = read_csv(resolve_input(args.itki, ['itki_tablosu.csv']))
        prop_map = index_propellers(props, args.gaz_yuzde, args.gerilim, args.tablo_degeri)

        output = calculate(masses, prop_map, args)
        fields = list(dict.fromkeys(key for row in output for key in row))
        args.cikti.parent.mkdir(parents=True, exist_ok=True)
        with args.cikti.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(output)

        counts = {}
        for row in output:
            counts[row['durum']] = counts.get(row['durum'], 0) + 1
        print(f'{len(output)} flapli kalkis kombinasyonu (ucak x pervane) yazildi: {args.cikti.resolve()}')
        print('Durumlar: ' + ', '.join(f'{k}={v}' for k, v in counts.items()))
        return 0
    except (OSError, ValueError, KeyError) as exc:
        print(f'HATA: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())