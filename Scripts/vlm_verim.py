"""VLM çözücülerinin inviskid açıklık verimini ortak CD modeline çevirir."""

from __future__ import annotations

import math


VISCOUS_DRAG_FACTOR = 0.007
TOPLAM_CD_MODELI = "CD0 + CDi_inviscid/k + 0.007*CL^2"


def verim_katsayilari(e_span_ham: float, ar: float, k: float = 0.995) -> dict:
    """Ham inviskid e'yi, tek viskoz düzeltmeli etkin e'ye dönüştürür.

    ``e_span_ham`` çözücünün CL²/(π AR CDi) veya eşdeğer iz sonucudur.
    ``e_oswald`` eski CSV tüketicileri için ``e_effective`` ile aynıdır.
    """
    e_span_ham, ar, k = float(e_span_ham), float(ar), float(k)
    if not all(math.isfinite(x) for x in (e_span_ham, ar, k)) or e_span_ham <= 0 or ar <= 0 or not 0 < k <= 1:
        raise ValueError("VLM verim dönüşümü için sonlu ve pozitif e_span/AR, 0 < k <= 1 gerekli.")
    e_span = min(1.0, max(0.30, e_span_ham))
    e_effective = 1.0 / (1.0 / (k * e_span) + VISCOUS_DRAG_FACTOR * math.pi * ar)
    return {
        "e_span_ham": e_span_ham,
        "e_span": e_span,
        "e_effective": e_effective,
        "e_oswald": e_effective,
        "govde_verim_carpani": k,
        "viscous_drag_factor": VISCOUS_DRAG_FACTOR,
        "toplam_cd_modeli": TOPLAM_CD_MODELI,
        "e_kirpildi": e_span != e_span_ham,
    }


def cdi_duzeltilmis(cdi_inviscid: float, cl: float, k: float) -> float:
    """Birleşik VSPAERO CDi'sine aynı dönüşümü yalnız bir kez uygular."""
    cdi_inviscid, cl, k = float(cdi_inviscid), float(cl), float(k)
    if not all(math.isfinite(x) for x in (cdi_inviscid, cl, k)) or not 0 < k <= 1:
        raise ValueError("VLM CDi dönüşümü için sonlu CDi ve 0 < k <= 1 gerekli.")
    return cdi_inviscid / k + VISCOUS_DRAG_FACTOR * cl * cl


def verim_aci_noktalari(noktalar, ar: float, k: float = 0.995) -> dict:
    """(α, CL, CDi_inviscid) noktalarının ham ve etkin e(α) eğrilerini yazar."""
    ham, etkin = [], []
    for alpha, cl, cdi in noktalar:
        alpha, cl, cdi = float(alpha), float(cl), float(cdi)
        if not all(math.isfinite(x) for x in (alpha, cl, cdi)) or abs(cl) <= 0.05 or cdi <= 1e-9:
            continue
        e = cl * cl / (math.pi * ar * cdi)
        value = verim_katsayilari(e, ar, k)
        ham.append(f"{alpha:g}:{e:.8g}")
        etkin.append(f"{alpha:g}:{value['e_effective']:.8g}")
    return {"e_span_alpha_noktalari": ";".join(ham),
            "e_effective_alpha_noktalari": ";".join(etkin)}
