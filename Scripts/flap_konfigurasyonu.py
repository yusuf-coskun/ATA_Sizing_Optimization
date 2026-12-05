"""Kalkış ve inişin doğrulanmış flap polarını seçmesi için ortak geometri."""

import hashlib
import math
from pathlib import Path

FLAP_SAPMA_DEG = 30.0
FLAP_MENTESE_X_C = 0.70
FLAP_VETER_ORANI = 0.30

# Kullanıcının doğruladığı paketlenmiş tablolar (LLT, drag özet, drag detay).
_ESKI_POLAR_OZETLERI = {
    False: {
        "ca4ff50d97ff7c616047b572ad1683036f25e61ead8d9c42f00a164b2fd2bdb2",
        "18e0c1c24200beaed7c56f9443cc9bd36f1cd46b79f806d8b08a625f35a55cd1",
        "3463adecc52400ecf9dcc12e0fe6dcce2f17d0d7bf17d811dcf3e688f9a9072e",
    },
    True: {
        "2b03e9537552019ad35b98bec414eba1422058729f928fa31cfbef4d6868664b",
        "607fbe2f1a7bbb57be94cd4cb739bf2af64b3c208e336594ec70f9972f5acb52",
        "f8456268973977b7fb166360d880be9a31ad955936e0ac1d21e0a2b10890895b",
    },
}


def flapli_konfigurasyon_mu(aci_deg, veter_orani, manuel_cd0=0.0) -> bool:
    """Sadece temiz ve doğrulanmış 30° plain flap konfigürasyonları mevcut."""
    if not math.isclose(veter_orani, FLAP_VETER_ORANI, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError(
            f"Flap veter oranı {veter_orani:g} desteklenmiyor. "
            f"Doğrulanmış geometri c_f/c={FLAP_VETER_ORANI:g} (menteşe x/c={FLAP_MENTESE_X_C:g})."
        )
    if math.isclose(aci_deg, FLAP_SAPMA_DEG, rel_tol=0.0, abs_tol=1e-8):
        return True
    if math.isclose(aci_deg, 0.0, rel_tol=0.0, abs_tol=1e-8):
        if manuel_cd0 != 0.0:
            raise ValueError("0° temiz konfigürasyonda --cd-flap-ek sıfır olmalı.")
        return False
    raise ValueError(f"{aci_deg:g}° için doğrulanmış polar yok. Kullanılabilir açılar 0° ve {FLAP_SAPMA_DEG:g}°.")


def polar_flap_bilgisi(flapli: bool) -> dict[str, float]:
    return {
        "polar_flap_acisi_deg": FLAP_SAPMA_DEG if flapli else 0.0,
        "polar_flap_veter_orani": FLAP_VETER_ORANI,
        "polar_flap_mentese_x_c": FLAP_MENTESE_X_C,
    }


def polar_flap_geometrisini_dogrula(satirlar: list[dict], kaynak: Path, flapli: bool) -> None:
    """Geometri etiketlerini veya önceden doğrulanmış eski tablo özetini denetle."""
    if not satirlar:
        raise ValueError(f"Aerodinamik CSV'de veri satırı yok: {kaynak}")

    yol = Path(kaynak).resolve()
    beklenen = polar_flap_bilgisi(flapli)
    if not (beklenen.keys() & satirlar[0].keys()):
        ozet = hashlib.sha256(yol.read_bytes()).hexdigest()
        if ozet in _ESKI_POLAR_OZETLERI[flapli]:
            return
        raise ValueError(
            f"{yol}: polar_flap_acisi_deg ve diğer flap geometri alanları eksik. "
            "Seçilen konfigürasyona ait etiketli bir LLT veya drag CSV'si kullanın."
        )

    for no, satir in enumerate(satirlar, start=2):
        for alan, deger in beklenen.items():
            ham = satir.get(alan)
            try:
                sayi = float(ham)
            except (TypeError, ValueError):
                raise ValueError(f"{yol}, satır {no}: {alan} eksik veya geçersiz.") from None
            if not math.isclose(sayi, deger, rel_tol=0.0, abs_tol=1e-8):
                raise ValueError(f"{yol}, satır {no}: {alan}={sayi:g}, beklenen {deger:g}.")
