#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ATA Sizing Optimization - Ana Aday Değerlendirme ve Sıralama Modülü

Tüm performans modüllerinin (kalkış, tırmanış, seyir, yük bırakma, iniş)
ürettiği CSV çıktılarını ortak aday/konfigürasyon kimliği üzerinden birleştirir,
modüllerden gelen toplam puanları toplar, batarya ve süre kısıtlarını denetler
ve VLM/VSPAERO aşaması için en iyi ilk N (varsayılan: 500) adayı sıralar.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import shutil
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, Iterable, List, Optional, Tuple
from uuid import UUID, uuid4

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    from aday_pervane import (
        GERILIM_V,
        csv_oku as _ap_csv_oku,
        csv_yaz as _ap_csv_yaz,
        faz_sonuclarini_dogrula,
        kimlik_alanlari,
        performans_adaylarini_hazirla,
        temel_kimlik,
    )
except ImportError:
    GERILIM_V = 22.5
    _ap_csv_oku = None
    _ap_csv_yaz = None
    faz_sonuclarini_dogrula = None
    kimlik_alanlari = None
    performans_adaylarini_hazirla = None
    temel_kimlik = None


# Sabit Görev ve Batarya Sınırları
BATARYA_KAPASITE_MAH = 12000.0
INIS_REZERV_ORANI = 0.20
KULLANILABILIR_MAH = BATARYA_KAPASITE_MAH * (1.0 - INIS_REZERV_ORANI)  # 9600.0 mAh
MAX_GOREV_SURESI_SN = 600.0  # 10 dakika
# kalkis_hesabi.py ile aynı sınır. Hız sütunu metre/saniye cinsindedir.
MAX_AIRSPEED_40KTS_MS = 40.0 * 0.514444

GOREV_UYGUNLUK_SIRASI = {"uygun": 0, "kosullu": 1, "veri_eksik": 2, "uygunsuz": 3}
FAZ_KISIT_IHLALLERI = {
    "uygunsuz", "mtom_10kg_asimi", "boyut_4m_asimi", "hiz_40kts_asimi",
    "itki_yetersiz", "itki_yetersiz_kalkamaz", "cl_araligi_disinda",
    "yavaslama_yetersiz_duramaz",
}


def uygunluk_durumlarini_birlestir(durumlar: Iterable[str]) -> str:
    """Bilinen kısıt ihlali, eksik veri ve model varsayımından önce gelir."""
    return max(durumlar, key=GOREV_UYGUNLUK_SIRASI.__getitem__)


def uygunluk_sayim_metni(satirlar: Iterable[Dict[str, Any]], alan: str) -> str:
    sayilar = Counter(satir[alan] for satir in satirlar)
    return ", ".join(f"{durum}={sayilar[durum]}" for durum in GOREV_UYGUNLUK_SIRASI)


def _faz_uygunlugu(kod: str, kabul: bool, veri_tam: bool, kosullu: bool = False) -> str:
    if kod in FAZ_KISIT_IHLALLERI:
        return "uygunsuz"
    if not kabul or not veri_tam:
        return "veri_eksik"
    return "kosullu" if kosullu else "uygun"


FAZ_DOSYALARI = {
    "kutle": "kanat_kuyruk_govde_kutleli.csv",
    "kalkis": "kalkis_sonuclari.csv",
    "tirmanis": "tirmanis_sonuclari.csv",
    "seyir": "seyir_optimizasyon_sonuclari.csv",
    "yuk_birakma": "yuk_birakma_sonuclari.csv",
    "inis": "inis_sonuclari.csv",
}
KOSU_KAYDI_ADI = "faz_kosusu.json"
FAZ_KOD_DOSYALARI = (
    "aday_siralama.py", "aday_pervane.py", "llt_csv_okuyucu.py", "kalkis_hesabi.py",
    "tirmanis_hesabi.py", "seyir_deneme.py", "yuk_birakma.py", "inis_hesabi_deneme.py",
    "drag_hesabi.py", "lifting_line_cozucu.py", "vlm_entegrasyonu.py", "vspaero_cozucu.py",
    "vlm_verim.py",
)


def dosya_yolu_coz(dosya_adi: str | Path) -> Path:
    """Açık yolu çalışma dizinine göre çöz. Varsayılanları çağıran belirler."""
    return Path(dosya_adi).resolve()


def _faz_kod_ozetleri() -> dict[str, str]:
    return {
        ad: sha256((SCRIPT_DIR / ad).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
        for ad in FAZ_KOD_DOSYALARI
    }


def _json_ozeti(deger: Any) -> str:
    veri = json.dumps(deger, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(veri.encode("utf-8")).hexdigest()


def _dosya_ozeti(yol: Path) -> str:
    ozet = sha256()
    with yol.open("rb") as akim:
        for parca in iter(lambda: akim.read(1024 * 1024), b""):
            ozet.update(parca)
    return ozet.hexdigest()


def siralama_ayarlari_al(args: argparse.Namespace) -> dict[str, Any]:
    alanlar = ("ilk_n", "siralama_puani", "vlm_tekil_geometri", "sadece_uygun",
               "kalkis_20m_zorunlu", "inis_20m_zorunlu", "inis_ek_butce_mah")
    return {alan: getattr(args, alan) for alan in alanlar}


def faz_kosusu_baslat(girdi_yollari: dict[str, Path], ayarlar: dict[str, Any]) -> dict[str, Any]:
    """Fazlar çalışmadan önce kaynak yollarını, içerikleri ve ayarları kaydet."""
    girdiler = {ad: {"yol": str(yol.resolve()), "sha256": _dosya_ozeti(yol)} for ad, yol in girdi_yollari.items()}
    kod = _faz_kod_ozetleri()
    return {"surum": 2, "run_id": uuid4().hex, "kod": kod, "kod_sha256": _json_ozeti(kod),
            "girdiler": girdiler, "girdiler_sha256": _json_ozeti(girdiler),
            "ayarlar": ayarlar, "ayarlar_sha256": _json_ozeti(ayarlar)}


def faz_kosusu_kaydet(yollar: dict[str, Path], kosu: dict[str, Any]) -> Path:
    """Tamamlanan faz CSV’lerine koşu kimliğini yaz ve kayıtla birlikte doğrulanabilir kıl."""
    for girdi in kosu["girdiler"].values():
        yol = Path(girdi["yol"])
        if _dosya_ozeti(yol) != girdi["sha256"]:
            raise ValueError(f"Faz koşusu sırasında girdi değişti: {yol}")
    if kosu["kod"] != _faz_kod_ozetleri():
        raise ValueError("Faz koşusu sırasında hesaplama kodu değişti.")
    klasor = yollar["kutle"].parent
    for faz, yol in yollar.items():
        if faz == "kutle":
            continue
        satirlar = csv_oku(yol)
        if not satirlar or any("run_id" in satir for satir in satirlar):
            raise ValueError(f"Yeni ve boş olmayan bir faz çıktısı gerekli: {yol}")
        csv_yaz([{**satir, "run_id": kosu["run_id"]} for satir in satirlar], yol)
    dosyalar = {
        faz: {"ad": yollar[faz].name, "sha256": _dosya_ozeti(yollar[faz])}
        for faz in FAZ_DOSYALARI
    }
    kayit = klasor / KOSU_KAYDI_ADI
    kayit.write_text(
        json.dumps({**kosu, "dosyalar": dosyalar}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return kayit


def _faz_kosusunu_oku(args: argparse.Namespace) -> tuple[str, dict[str, tuple[Path, list[dict[str, str]]]]]:
    acik_yollar = {
        faz: dosya_yolu_coz(yol)
        for faz in FAZ_DOSYALARI if (yol := getattr(args, faz, None)) is not None
    }
    for yol in acik_yollar.values():
        if not yol.is_file():
            raise FileNotFoundError(f"Açıkça belirtilen CSV bulunamadı: {yol}")

    kayit_yolu = dosya_yolu_coz(args.faz_kosusu or SCRIPT_DIR / KOSU_KAYDI_ADI)
    if not kayit_yolu.is_file():
        raise FileNotFoundError(
            f"Faz koşusu kaydı bulunamadı: {kayit_yolu}. "
            "Beş fazı --fazlari-yenile KLASÖR ile birlikte üretin veya --faz-kosusu ile bir kayıt seçin."
        )
    kayit = json.loads(kayit_yolu.read_text(encoding="utf-8"))
    if not isinstance(kayit, dict) or kayit.get("surum") != 2:
        raise ValueError(f"Faz koşusu kayıt sürümü geçersiz: {kayit_yolu}. Fazları yeniden üretin.")
    run_id = kayit.get("run_id")
    try:
        if not isinstance(run_id, str) or UUID(hex=run_id).hex != run_id:
            raise ValueError
    except ValueError as exc:
        raise ValueError(f"Faz koşusunda geçerli bir run_id yok: {kayit_yolu}") from exc
    for alan in ("kod", "girdiler", "ayarlar"):
        deger = kayit.get(alan)
        if not isinstance(deger, dict) or not deger or kayit.get(f"{alan}_sha256") != _json_ozeti(deger):
            raise ValueError(f"Faz koşusu {alan} özeti eşleşmiyor: {kayit_yolu}")
    if kayit.get("kod") != _faz_kod_ozetleri():
        raise ValueError(f"Faz hesaplama kodu bu koşudan sonra değişmiş: {kayit_yolu}. Fazları yeniden üretin.")
    dosyalar = kayit.get("dosyalar")
    if not isinstance(dosyalar, dict) or dosyalar.keys() != FAZ_DOSYALARI.keys():
        raise ValueError(f"Faz koşusu kaydındaki CSV listesi eksik veya geçersiz: {kayit_yolu}")

    sonuc = {}
    for faz, bilgi in dosyalar.items():
        ad = bilgi.get("ad") if isinstance(bilgi, dict) else None
        if not isinstance(ad, str) or Path(ad).name != ad or not ad.endswith(".csv"):
            raise ValueError(f"Faz koşusu kaydında geçersiz CSV adı: {faz}, {kayit_yolu}")
        yol = acik_yollar.get(faz, kayit_yolu.parent / ad)
        if not yol.is_file():
            raise FileNotFoundError(f"Koşunun {faz} CSV’si bulunamadı: {yol}")
        veri = yol.read_bytes()
        if sha256(veri).hexdigest() != bilgi.get("sha256"):
            raise ValueError(f"{yol}: {faz} CSV’si seçilen faz koşusuyla eşleşmiyor ({kayit_yolu}).")
        with io.StringIO(veri.decode("utf-8-sig"), newline="") as akim:
            baslik = akim.readline()
            akim.seek(0)
            ayrac = ";" if baslik.count(";") > baslik.count(",") else ","
            satirlar = list(csv.DictReader(akim, delimiter=ayrac))
        if faz != "kutle" and (not satirlar or any(satir.get("run_id") != run_id for satir in satirlar)):
            raise ValueError(f"{yol}: faz satırlarının run_id değeri koşu kaydıyla uyuşmuyor.")
        sonuc[faz] = (yol, satirlar)
    return run_id, sonuc


def llt_fazlarini_yenile(hedef: Path, kutle: Path, itki: Path, *, siralama_ayarlari: Optional[dict[str, Any]] = None) -> Path:
    """LLT fazlarını birlikte çalıştır ve tamamlanan koşuyu yeni bir dizinde yayımla."""
    import inis_hesabi_deneme
    import kalkis_hesabi
    import seyir_deneme
    import tirmanis_hesabi
    import yuk_birakma

    hedef = hedef.resolve()
    if hedef.exists():
        raise ValueError(f"Faz koşusu için yeni bir klasör belirtin: {hedef}")
    hedef.parent.mkdir(parents=True, exist_ok=True)
    llt_flapli = SCRIPT_DIR / "llt_flapli_coklu_re.csv"
    llt_flapsiz = SCRIPT_DIR / "llt_flapsiz_coklu_re.csv"
    drag_flapli = REPO_ROOT / "openvsp_llt_flapli_aday_ozet.csv"
    drag_flapsiz = REPO_ROOT / "openvsp_llt_flapsiz_aday_ozet.csv"
    drag_polar = REPO_ROOT / "openvsp_llt_flapsiz_polar_detay.csv"
    girdiler = {"kutle": kutle, "itki": itki, "llt_flapli": llt_flapli, "llt_flapsiz": llt_flapsiz,
                "drag_flapli": drag_flapli, "drag_flapsiz": drag_flapsiz, "seyir_drag": drag_polar}
    kosu_kaydi = faz_kosusu_baslat(girdiler, {"model": "llt", "fazlar": {"seyir": {"strict_re": False}},
                                            "siralama": siralama_ayarlari or {}})
    with TemporaryDirectory(prefix="llt_faz_", dir=hedef.parent) as gecici:
        kosu = Path(gecici) / "kosu"
        kosu.mkdir()
        yollar = {faz: kosu / ad for faz, ad in FAZ_DOSYALARI.items()}
        shutil.copyfile(kutle, yollar["kutle"])
        itki_kopyasi = kosu / "itki_tablosu.csv"
        shutil.copyfile(itki, itki_kopyasi)
        ortak = ["--kutle", str(yollar["kutle"])]
        motorlu = ortak + ["--itki", str(itki_kopyasi)]

        kalkis = motorlu + ["--llt", str(llt_flapli), "--drag", str(drag_flapli)]
        flapsiz = motorlu + ["--llt", str(llt_flapsiz), "--drag", str(drag_flapsiz)]
        inis = ortak + [
            "--llt-flap", str(llt_flapli), "--drag-flap", str(drag_flapli),
            "--llt-flapsiz", str(llt_flapsiz), "--drag-flapsiz", str(drag_flapsiz),
        ]
        for faz, calistir, argumanlar in (
            ("kalkis", kalkis_hesabi.main, kalkis),
            ("tirmanis", tirmanis_hesabi.main, flapsiz),
            ("yuk_birakma", yuk_birakma.main, flapsiz),
            ("inis", inis_hesabi_deneme.main, inis),
        ):
            kod = calistir(argumanlar + ["--cikti", str(yollar[faz])])
            if kod != 0 or not yollar[faz].is_file():
                raise ValueError(f"{faz} fazı çıktı üretmedi (çıkış kodu: {kod}).")
        seyir_deneme.run_full_cruise_mission_optimization(
            llt_csv_path=llt_flapsiz, output_path=yollar["seyir"],
            kutle_path=yollar["kutle"], itki_path=itki_kopyasi, drag_path=drag_polar,
            kalkis_path=yollar["kalkis"], tirmanis_path=yollar["tirmanis"],
        )
        kayit = faz_kosusu_kaydet(yollar, kosu_kaydi)
        kosu.rename(hedef)
    return hedef / kayit.name


def csv_oku(yol: Path) -> List[Dict[str, str]]:
    """UTF-8 / UTF-8-SIG destekli güvenli CSV okuyucu."""
    if _ap_csv_oku is not None:
        try:
            return _ap_csv_oku(yol)
        except Exception:
            pass

    with yol.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return [dict(row) for row in reader]


def csv_yaz(satirlar: List[Dict[str, Any]], yol: Path, *, bos_sutunlar: Iterable[str] = ()) -> None:
    """UTF-8-SIG kodlamasıyla CSV dosyası yazar."""
    yol.parent.mkdir(parents=True, exist_ok=True)
    if not satirlar:
        with yol.open("w", encoding="utf-8-sig", newline="") as f:
            if bos_sutunlar:
                csv.DictWriter(f, fieldnames=list(bos_sutunlar)).writeheader()
        return

    alanlar: List[str] = []
    gorulen = set()
    for satir in satirlar:
        for anahtar in satir.keys():
            if anahtar not in gorulen:
                gorulen.add(anahtar)
                alanlar.append(anahtar)

    with yol.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=alanlar, extrasaction="ignore")
        writer.writeheader()
        for satir in satirlar:
            temiz = {
                k: ("" if v is None else v)
                for k, v in satir.items()
            }
            writer.writerow(temiz)


def sayi_al(row: Optional[Dict[str, Any]], *anahtarlar: str, varsayilan: Optional[float] = None) -> Optional[float]:
    """Sözlükten verilen anahtarlardan ilk geçerli float değeri döndürür."""
    if not row:
        return varsayilan
    for k in anahtarlar:
        val = row.get(k)
        if val is None:
            continue
        if isinstance(val, (int, float)):
            if math.isfinite(val):
                return float(val)
            continue
        metin = str(val).strip()
        if not metin or metin.lower() in ("none", "nan", "null", "-"):
            continue
        try:
            sayi = float(metin)
            if math.isfinite(sayi):
                return sayi
        except ValueError:
            continue
    return varsayilan


def inis_butcesi_argumani(deger: str) -> float:
    butce = sayi_al({"butce": deger}, "butce")
    if butce is None or butce < 0:
        raise argparse.ArgumentTypeError("İniş/yaklaşma bütçesi sonlu ve negatif olmayan bir sayı olmalı.")
    return butce


def gorev_enerji_butcesini_hesapla(
    faz_enerjileri: Dict[str, Tuple[Optional[float], Optional[float]]],
    inis_ek_butce_mah: Optional[float],
) -> Tuple[Optional[float], Optional[float], List[str]]:
    """Her fazın mAh ve Wh çifti tam olduğunda görev bütçesini döndür."""
    eksik_fazlar = [
        faz for faz, degerler in faz_enerjileri.items()
        if any(deger is None or not math.isfinite(deger) or deger < 0 for deger in degerler)
    ]
    if inis_ek_butce_mah is None or not math.isfinite(inis_ek_butce_mah) or inis_ek_butce_mah < 0:
        eksik_fazlar.append("inis_yaklasma")
    if eksik_fazlar:
        return None, None, eksik_fazlar

    toplam_mah = sum(mah for mah, _ in faz_enerjileri.values()) + inis_ek_butce_mah
    toplam_wh = sum(wh for _, wh in faz_enerjileri.values()) + inis_ek_butce_mah / 1000.0 * GERILIM_V
    if not math.isfinite(toplam_mah) or not math.isfinite(toplam_wh):
        return None, None, ["toplam"]
    return round(toplam_mah, 3), round(toplam_wh, 4), []


def bool_al(row: Optional[Dict[str, Any]], *anahtarlar: str, varsayilan: bool = False) -> bool:
    """Sözlükten boolean değer çözümler."""
    if not row:
        return varsayilan
    for k in anahtarlar:
        val = row.get(k)
        if val is None:
            continue
        if isinstance(val, bool):
            return val
        metin = str(val).strip().lower()
        if metin in ("true", "1", "evet", "yes", "uygun", "basarili"):
            return True
        if metin in ("false", "0", "hayir", "no"):
            return False
    return varsayilan


def metin_al(row: Optional[Dict[str, Any]], *anahtarlar: str, varsayilan: str = "") -> str:
    """Sözlükten ilk dolu metin değerini döndürür."""
    if not row:
        return varsayilan
    for k in anahtarlar:
        val = row.get(k)
        if val is not None and str(val).strip() != "":
            return str(val).strip()
    return varsayilan


def _normalize_pervane(pervane: str) -> str:
    return pervane.strip().lower()


def kimlikleri_hazirla(satirlar: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Satırlarda temel_aday_id ve konfigurasyon_id alanlarının bulunmasını garanti eder."""
    if not satirlar:
        return []
    ornek = satirlar[0]
    if "temel_aday_id" in ornek and "konfigurasyon_id" in ornek:
        return satirlar
    if performans_adaylarini_hazirla is not None:
        try:
            return performans_adaylarini_hazirla(satirlar)
        except Exception:
            pass
    return satirlar


class YinelenenAdayKaydi(ValueError):
    """Bir CSV içinde aday anahtarı birden fazla kez kullanılmış."""


def indeks_olustur(
    satirlar: List[Dict[str, Any]],
    kaynak: str | Path = "Aday girdisi",
) -> Tuple[Dict[str, Dict[str, Any]], Dict[Tuple[str, str], Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Konfigürasyon, aday/pervane ve açıkça pervanesiz temel aday indeksleri."""
    hazir = kimlikleri_hazirla(satirlar)
    konfig_haritasi: Dict[str, Dict[str, Any]] = {}
    aday_pervane_haritasi: Dict[Tuple[str, str], Dict[str, Any]] = {}
    temel_aday_haritasi: Dict[str, Dict[str, Any]] = {}
    ilk_kayit_numaralari: Dict[Tuple[str, Any], int] = {}

    for kayit_no, row in enumerate(hazir, start=1):
        konf_id = metin_al(row, "konfigurasyon_id")
        temel_id = metin_al(row, "temel_aday_id")
        if not temel_id and temel_kimlik is not None:
            try:
                temel_id = temel_kimlik(row)
            except Exception:
                temel_id = ""
        pervane = _normalize_pervane(metin_al(row, "pervane"))

        indeksler = []
        if konf_id:
            indeksler.append(("konfigurasyon_id", konf_id, konfig_haritasi))
        if temel_id and pervane:
            indeksler.append(("temel_aday_id + pervane", (temel_id, pervane), aday_pervane_haritasi))
        elif temel_id and not konf_id:
            indeksler.append(("pervaneden bağımsız temel_aday_id", temel_id, temel_aday_haritasi))

        for alan, anahtar, harita in indeksler:
            numara_anahtari = (alan, anahtar)
            ilk_kayit_no = ilk_kayit_numaralari.get(numara_anahtari)
            if ilk_kayit_no is not None:
                raise YinelenenAdayKaydi(
                    f"{kaynak}: yinelenen {alan} {anahtar!r}. "
                    f"Kayıtlar {ilk_kayit_no} ve {kayit_no} (başlık hariç)."
                )
            ilk_kayit_numaralari[numara_anahtari] = kayit_no
            harita[anahtar] = row

    return konfig_haritasi, aday_pervane_haritasi, temel_aday_haritasi


def eslesen_satir_bul(
    konf_id: str,
    temel_id: str,
    pervane: str,
    indeks: Tuple[Dict[str, Dict[str, Any]], Dict[Tuple[str, str], Dict[str, Any]], Dict[str, Dict[str, Any]]],
    pervaneden_bagimsiz_izin_ver: bool = False,
) -> Optional[Dict[str, Any]]:
    """Konfigürasyon veya (temel_aday_id, pervane) üzerinden eşleşen satırı döndürür."""
    konfig_haritasi, aday_pervane_haritasi, temel_aday_haritasi = indeks
    if konf_id and konf_id in konfig_haritasi:
        return konfig_haritasi[konf_id]
    perv_norm = _normalize_pervane(pervane)
    if temel_id and perv_norm and (temel_id, perv_norm) in aday_pervane_haritasi:
        return aday_pervane_haritasi[(temel_id, perv_norm)]
    if pervaneden_bagimsiz_izin_ver and temel_id and temel_id in temel_aday_haritasi:
        return temel_aday_haritasi[temel_id]
    return None


def adaylari_degerlendir_ve_sirala(args: argparse.Namespace) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """5 performans modülünün CSV çıktılarını birleştirir, puanlar ve sıralar."""
    run_id, girisler = _faz_kosusunu_oku(args)
    siralama_ayar_sha256 = _json_ozeti(siralama_ayarlari_al(args))
    kutle_yolu, kutle_verisi = girisler.pop("kutle")
    if performans_adaylarini_hazirla is None or faz_sonuclarini_dogrula is None:
        raise RuntimeError("Aday kimliği doğrulama modülü yüklenemedi.")
    kutle_satirlari = performans_adaylarini_hazirla(kutle_verisi)
    if not kutle_satirlari:
        raise ValueError(f"Kütle tablosunda aday kaydı yok: {kutle_yolu}")
    kutle_indeks = indeks_olustur(kutle_satirlari, kaynak=kutle_yolu)
    faz_girdileri = girisler
    faz_indeksleri = {}
    eksik_faz_kayitlari = []
    beklenen_kimlikler = kutle_indeks[0].keys()
    for faz, (yol, satirlar) in faz_girdileri.items():
        faz_sonuclarini_dogrula(kutle_satirlari, satirlar, yol)
        indeks = indeks_olustur(satirlar, kaynak=yol)
        faz_indeksleri[faz] = indeks
        eksik_kimlikler = sorted(beklenen_kimlikler - indeks[0].keys())
        if eksik_kimlikler:
            ornekler = ", ".join(eksik_kimlikler[:5])
            if len(eksik_kimlikler) > 5:
                ornekler += f" (+{len(eksik_kimlikler) - 5} diğer)"
            eksik_faz_kayitlari.append(
                f"{yol}: {len(eksik_kimlikler)}/{len(beklenen_kimlikler)} aday kaydı eksik. {ornekler}"
            )
    if eksik_faz_kayitlari:
        raise ValueError(
            f"Faz sonuçları kütle tablosunun tamamını kapsamıyor ({kutle_yolu}).\n  - "
            + "\n  - ".join(eksik_faz_kayitlari)
        )

    seyir_satirlari = kimlikleri_hazirla(faz_girdileri["seyir"][1])
    kalkis_indeks = faz_indeksleri["kalkis"]
    tirmanis_indeks = faz_indeksleri["tirmanis"]
    yuk_indeks = faz_indeksleri["yuk_birakma"]
    inis_indeks = faz_indeksleri["inis"]

    birlestirilmis: List[Dict[str, Any]] = []

    for seyir in seyir_satirlari:
        konf_id = metin_al(seyir, "konfigurasyon_id")
        temel_id = metin_al(seyir, "temel_aday_id")
        if not temel_id and temel_kimlik is not None:
            try:
                temel_id = temel_kimlik(seyir)
            except Exception:
                temel_id = ""
        pervane = metin_al(seyir, "pervane")

        kalkis = eslesen_satir_bul(konf_id, temel_id, pervane, kalkis_indeks)
        tirmanis = eslesen_satir_bul(konf_id, temel_id, pervane, tirmanis_indeks)
        yuk = eslesen_satir_bul(konf_id, temel_id, pervane, yuk_indeks)
        inis = eslesen_satir_bul(konf_id, temel_id, pervane, inis_indeks, pervaneden_bagimsiz_izin_ver=True)
        kutle = (
            eslesen_satir_bul(konf_id, temel_id, pervane, kutle_indeks, pervaneden_bagimsiz_izin_ver=True)
            if kutle_indeks is not None
            else None
        )

        # 1. Geometri ve Kütle Bilgileri
        su_kg = sayi_al(seyir, "su_kutlesi_kg")
        if su_kg is None:
            su_kg = sayi_al(kutle, "su_kutlesi_kg", "govde_m_water_kg", varsayilan=0.0)

        toplam_kutle_kg = sayi_al(seyir, "toplam_kutle_kg")
        if toplam_kutle_kg is None:
            toplam_kutle_kg = sayi_al(kutle, "total_kutle_kg", "toplam_kutle_kg", varsayilan=0.0)

        bos_kutle_kg = sayi_al(seyir, "bos_kutle_kg")
        if bos_kutle_kg is None:
            bos_kutle_kg = sayi_al(kutle, "total_susuz_kutle_kg", "bos_kutle_kg", varsayilan=0.0)

        # 2. Performans Modüllerinden Çıkan Toplam Puanlar
        puan_kalkis_60 = sayi_al(
            kalkis,
            "resmi_kalkis_puani_60",
            varsayilan=sayi_al(seyir, "resmi_kalkis_puani_60", varsayilan=0.0),
        )
        puan_kalkis_m2_20 = sayi_al(kalkis, "puan_M2_yuklu_kalkis_20", "kural_puani_20", varsayilan=0.0)
        tasarim_kalkis_100 = sayi_al(kalkis, "tasarim_kalkis_puani_100", varsayilan=0.0)

        puan_yuklu_2tur = sayi_al(seyir, "puan_yuklu_2tur", varsayilan=0.0)
        puan_bos_1tur = sayi_al(seyir, "puan_bos_1tur", varsayilan=0.0)
        puan_navigasyon_140 = sayi_al(
            seyir,
            "puan_navigasyon",
            varsayilan=(puan_yuklu_2tur or 0.0) + (puan_bos_1tur or 0.0),
        )
        puan_enerji_60 = sayi_al(seyir, "puan_enerji_60", varsayilan=0.0)

        # Yük bırakma puanı (yuk_birakma_sonuclari.csv'deki 'puan' sütunu)
        puan_yuk_birakma_120 = sayi_al(yuk, "puan", varsayilan=0.0)
        ham_puan_yuk_birakma = sayi_al(yuk, "ham_puan", varsayilan=0.0)

        # İniş puanı (inis_sonuclari.csv'deki 'resmi_inis_puani_140' sütunu)
        puan_inis_140 = sayi_al(inis, "resmi_inis_puani_140", varsayilan=0.0)
        puan_inis_m2_60 = sayi_al(inis, "puan_M2_inis_60", varsayilan=0.0)

        # Modüllerden gelen toplam puanların doğrudan toplamı (60 + 140 + 60 + 120 + 140 = 520)
        toplam_performans_puani = round(
            (puan_kalkis_60 or 0.0)
            + (puan_navigasyon_140 or 0.0)
            + (puan_enerji_60 or 0.0)
            + (puan_yuk_birakma_120 or 0.0)
            + (puan_inis_140 or 0.0),
            4,
        )

        # Bilgi amaçlı: Sadece Mission 2 (400 puan üzerinden) karşılığı
        mission2_400_puani = round(
            (puan_kalkis_m2_20 or 0.0)
            + (puan_navigasyon_140 or 0.0)
            + (puan_enerji_60 or 0.0)
            + (puan_yuk_birakma_120 or 0.0)
            + (puan_inis_m2_60 or 0.0),
            4,
        )

        # 3. Süre, Enerji (Wh) ve Batarya (mAh) Bütçesi Birleştirmesi
        kalkis_sure_s = sayi_al(kalkis, "sure_M2_kriter_s")
        kalkis_mah = sayi_al(kalkis, "tuketim_M2_kriter_mAh")
        kalkis_wh = sayi_al(kalkis, "enerji_M2_kriter_Wh")
        kalkis_mesafe_m = sayi_al(kalkis, "S_G_M2_kriter_m")
        kalkis_v_lof_m_s = sayi_al(kalkis, "V_LOF_M2_m_s")
        kalkis_olcumleri = {
            "sure_M2_kriter_s": kalkis_sure_s,
            "tuketim_M2_kriter_mAh": kalkis_mah,
            "enerji_M2_kriter_Wh": kalkis_wh,
            "S_G_M2_kriter_m": kalkis_mesafe_m,
            "V_LOF_M2_m_s": kalkis_v_lof_m_s,
        }
        eksik_kalkis_alanlari = [ad for ad, deger in kalkis_olcumleri.items() if deger is None]

        tirmanis_sure_s = sayi_al(tirmanis, "sure_s", varsayilan=sayi_al(seyir, "tirmanis_sure_sn"))
        tirmanis_mah = sayi_al(tirmanis, "tuketim_mAh")
        tirmanis_wh = sayi_al(tirmanis, "enerji_Wh")

        seyir_nav_sure_s = sayi_al(seyir, "navigasyon_suresi_sn")
        seyir_mah = sayi_al(seyir, "seyir_tuketim_mah")
        seyir_wh = sayi_al(seyir, "seyir_enerji_Wh")
        inis_ek_butce_mah = args.inis_ek_butce_mah
        if inis_ek_butce_mah is None:
            inis_ek_butce_mah = sayi_al(seyir, "inis_yaklasma_ek_butce_mah")

        yuk_toplam_sure_s = sayi_al(yuk, "sure_s")
        if yuk_toplam_sure_s is None:
            yuk_alt_sureleri = [sayi_al(yuk, alan) for alan in ("dalis_sure_s", "birakma_sure_s", "tirmanis_sure_s")]
            if all(sure is not None and sure >= 0.0 for sure in yuk_alt_sureleri):
                yuk_toplam_sure_s = sum(yuk_alt_sureleri)
        yuk_durum = metin_al(yuk, "durum", varsayilan="eksik")
        yuk_durum_duz = yuk_durum.lower()
        yuk_durum_kabul = yuk_durum_duz in ("uygun", "model_kapsaminda_hesaplandi", "kosullu_tahmin")
        yuk_kosullu = yuk_durum_duz == "kosullu_tahmin" or any(
            bool_al(yuk, alan) for alan in ("tahmini_guc", "dalis_frenleme_kosullu")
        )
        yuk_mah = sayi_al(yuk, "tuketim_mAh")
        yuk_wh = sayi_al(yuk, "enerji_Wh")
        # Eski "uygun" kayıtlarında tamlık bayrağı yoksa iki toplamın varlığına bakılır.
        eski_tamlik = yuk_durum_duz == "uygun" and yuk is not None and "tuketim_tam" not in yuk
        yuk_enerji_tam = (
            yuk_durum_kabul
            and bool_al(yuk, "tuketim_tam", varsayilan=eski_tamlik)
            and yuk_mah is not None and yuk_mah >= 0.0
            and yuk_wh is not None and yuk_wh >= 0.0
        )
        if not yuk_enerji_tam:
            yuk_mah = yuk_wh = None

        inis_sure_s = sayi_al(inis, "sure_inis_kriter_s", "sure_inis_ort_ivme_s")
        inis_mesafe_m = sayi_al(inis, "S_G_inis_kriter_m", "S_G_inis_ort_ivme_m")

        faz_sureleri = {
            "kalkis": kalkis_sure_s, "tirmanis": tirmanis_sure_s, "seyir": seyir_nav_sure_s,
            "yuk_birakma": yuk_toplam_sure_s, "inis": inis_sure_s,
        }
        eksik_sure_fazlari = [faz for faz, sure in faz_sureleri.items() if sure is None or sure < 0.0]
        gercek_toplam_sure_sn = None if eksik_sure_fazlari else round(sum(faz_sureleri.values()), 3)

        faz_enerjileri = {
            "kalkis": (kalkis_mah, kalkis_wh),
            "tirmanis": (tirmanis_mah, tirmanis_wh),
            "seyir": (seyir_mah, seyir_wh),
            "yuk_birakma": (yuk_mah, yuk_wh),
        }
        gercek_toplam_tuketim_mah, gercek_toplam_enerji_wh, eksik_enerji_fazlari = (
            gorev_enerji_butcesini_hesapla(faz_enerjileri, inis_ek_butce_mah)
        )
        kalan_batarya_yuzde = None
        if gercek_toplam_tuketim_mah is not None:
            kalan_batarya_yuzde = round(
                100.0 * (1.0 - gercek_toplam_tuketim_mah / BATARYA_KAPASITE_MAH),
                2,
            )

        # 4. Faz Bazlı Fizibilite (Uygunluk) Kontrolleri
        uygunsuzluklar: List[str] = []

        kalkis_durum = metin_al(kalkis, "durum", varsayilan="eksik")
        kalkis_m1_durum = metin_al(kalkis, "M1_durum", varsayilan="eksik")
        kalkis_m2_durum = metin_al(kalkis, "M2_durum", varsayilan="eksik")
        kalkis_durum_kodu = kalkis_durum.lower()
        kalkis_m2_durum_kodu = kalkis_m2_durum.lower()
        kalkis_mesafeye_gore_20m = (
            kalkis_mesafe_m is not None and 0.0 <= kalkis_mesafe_m <= 20.0
        )
        kalkis_bayraklari = [
            bool_al(kalkis, alan)
            for alan in ("kalkis_20m_basarili", "kutu_20m_icinde")
            if kalkis is not None and str(kalkis.get(alan, "")).strip()
        ]
        kalkis_mesafe_bayrak_celiskisi = (
            kalkis_mesafe_m is not None
            and kalkis_mesafe_m >= 0.0
            and (
                not kalkis_bayraklari
                or any(bayrak != kalkis_mesafeye_gore_20m for bayrak in kalkis_bayraklari)
                or (
                    kalkis_m2_durum_kodu in ("uygun", "mesafe_asimi_20m")
                    and (kalkis_m2_durum_kodu == "uygun") != kalkis_mesafeye_gore_20m
                )
                or (
                    kalkis_durum_kodu in ("uygun", "ok", "basarili", "mesafe_asimi_20m")
                    and (kalkis_durum_kodu != "mesafe_asimi_20m") != kalkis_mesafeye_gore_20m
                )
            )
        )
        kalkis_20m = (
            kalkis_mesafeye_gore_20m
            and kalkis_m2_durum_kodu == "uygun"
            and kalkis_durum_kodu != "mesafe_asimi_20m"
            and bool(kalkis_bayraklari)
            and all(kalkis_bayraklari)
        )

        kalkis_sorunu = None
        if kalkis_durum_kodu not in (
            "uygun", "ok", "basarili", "mesafe_asimi_20m", "kismi_sonuc_m1_hesaplanamadi",
        ):
            kalkis_sorunu = f"kalkis:{kalkis_durum}"
        elif kalkis_m2_durum_kodu not in ("uygun", "mesafe_asimi_20m"):
            kalkis_sorunu = f"kalkis_M2:{kalkis_m2_durum}"
        elif eksik_kalkis_alanlari:
            kalkis_sorunu = "kalkis_M2_verisi_eksik:" + ",".join(eksik_kalkis_alanlari)
        elif kalkis_mesafe_m < 0.0:
            kalkis_sorunu = "kalkis_M2_mesafesi_gecersiz"
        elif kalkis_mesafe_bayrak_celiskisi:
            kalkis_sorunu = "kalkis_M2_mesafe_bayrak_celiskisi"
        elif kalkis_v_lof_m_s <= 0.0:
            kalkis_sorunu = "kalkis:V_LOF_M2_gecersiz"
        elif kalkis_v_lof_m_s > MAX_AIRSPEED_40KTS_MS:
            kalkis_sorunu = "kalkis:hiz_40kts_asimi"
        elif args.kalkis_20m_zorunlu and not kalkis_20m:
            kalkis_sorunu = "kalkis_20m_asimi"

        kalkis_uygun = kalkis_sorunu is None
        if kalkis_sorunu is not None:
            uygunsuzluklar.append(kalkis_sorunu)

        tirmanis_durum = metin_al(tirmanis, "durum", varsayilan="eksik")
        tirmanis_uygun = tirmanis_durum.lower() == "uygun"
        if not tirmanis_uygun:
            uygunsuzluklar.append(f"tirmanis:{tirmanis_durum}")

        seyir_feasible = bool_al(seyir, "feasible", varsayilan=False)
        seyir_neden = metin_al(seyir, "uygunsuzluk_nedenleri")
        if not seyir_feasible:
            uygunsuzluklar.append(f"seyir:{seyir_neden or 'uygunsuz'}")

        yuk_uygun = yuk_durum_kabul and yuk_enerji_tam
        if not yuk_durum_kabul:
            uygunsuzluklar.append(f"yuk_birakma:{yuk_durum}")
        elif not yuk_enerji_tam:
            uygunsuzluklar.append("yuk_birakma:enerji_verisi_eksik")

        inis_durum = metin_al(inis, "durum", varsayilan="eksik")
        inis_durum_kodu = inis_durum.lower()
        inis_20m = bool_al(inis, "inis_20m_basarili", varsayilan=False)
        inis_mesafesi_var = inis_mesafe_m is not None and inis_mesafe_m >= 0.0
        inis_ihlali = args.inis_20m_zorunlu and (
            inis_durum_kodu == "mesafe_asimi_20m" or (inis_mesafesi_var and inis_mesafe_m > 20.0)
        )
        if args.inis_20m_zorunlu:
            inis_uygun = inis_durum_kodu == "uygun" and inis_20m and inis_mesafesi_var and not inis_ihlali
        else:
            # 20m aşımı olan uçaklar sert kuralları (10kg, 4m, 40kts) ihlal etmiyorsa 40 puan alır
            inis_uygun = inis_durum_kodu in ("uygun", "mesafe_asimi_20m")
        if not inis_uygun:
            uygunsuzluklar.append(f"inis:{inis_durum}")

        enerji_butcesi_durum = "eksik"
        if gercek_toplam_tuketim_mah is not None and gercek_toplam_enerji_wh is not None:
            enerji_butcesi_durum = "kosullu_tahmin" if yuk_kosullu else "hesaplandi"

        batarya_uygun = False
        if gercek_toplam_tuketim_mah is None:
            batarya_durum = "belirsiz"
            uygunsuzluklar.append("enerji_verisi_eksik_veya_gecersiz:" + ",".join(eksik_enerji_fazlari))
        elif gercek_toplam_tuketim_mah > KULLANILABILIR_MAH:
            batarya_durum = "uygun_degil"
            uygunsuzluklar.append("batarya_9600mAh_asimi")
        else:
            batarya_durum = "kosullu_uygun" if yuk_kosullu else "uygun"
            batarya_uygun = True

        sure_uygun = gercek_toplam_sure_sn is not None and gercek_toplam_sure_sn <= MAX_GOREV_SURESI_SN
        if eksik_sure_fazlari:
            uygunsuzluklar.append("sure_verisi_eksik_veya_gecersiz:" + ",".join(eksik_sure_fazlari))
        elif not sure_uygun:
            uygunsuzluklar.append("gorev_suresi_600s_asimi")

        eksik_fazlar = set(eksik_sure_fazlari + eksik_enerji_fazlari)
        kalkis_ihlali = (
            FAZ_KISIT_IHLALLERI.intersection((kalkis_durum_kodu, kalkis_m2_durum_kodu))
            or kalkis_sorunu in ("kalkis:hiz_40kts_asimi", "kalkis_20m_asimi")
        )
        seyir_nedenleri = {neden.strip() for neden in seyir_neden.lower().split(";") if neden.strip()}
        seyir_verisi_tam = "seyir" not in eksik_fazlar
        seyir_veri_hatasi = bool(seyir_nedenleri.intersection({
            "aday_veri_hatasi", "faz_verisi_eksik", "gecersiz_enerji_endeksi",
            "yuklu_lineer_aci_araligi", "bos_lineer_aci_araligi",
        }))
        eski_acik_ret = (
            not seyir_nedenleri and seyir_verisi_tam
            and metin_al(seyir, "feasible").lower() in ("false", "0", "hayir", "no")
        )
        seyir_ihlali = not seyir_feasible and not seyir_veri_hatasi and (
            eski_acik_ret or bool(seyir_nedenleri.intersection({
                "yuklu_stall", "bos_stall", "yuklu_itki", "bos_itki", "sure", "batarya", "uygunsuz",
            }))
        )
        seyir_durum = _faz_uygunlugu(
            "uygunsuz" if seyir_ihlali else "", seyir_feasible, seyir_verisi_tam and not seyir_veri_hatasi,
        )
        yuk_kodlari = {yuk_durum_duz}
        for alan in ("dalis_durum", "birakma_durum", "tirmanis_durum"):
            yuk_kodlari.update(metin_al(yuk, alan).lower().split("|"))
        faz_durumlari = {
            "kalkis": _faz_uygunlugu(
                "uygunsuz" if kalkis_ihlali else "", kalkis_uygun, "kalkis" not in eksik_fazlar,
                kalkis_durum_kodu == "kismi_sonuc_m1_hesaplanamadi",
            ),
            "tirmanis": _faz_uygunlugu(tirmanis_durum.lower(), tirmanis_uygun, "tirmanis" not in eksik_fazlar),
            "seyir": seyir_durum,
            "yuk_birakma": _faz_uygunlugu(
                "uygunsuz" if FAZ_KISIT_IHLALLERI & yuk_kodlari else yuk_durum_duz,
                yuk_uygun, "yuk_birakma" not in eksik_fazlar, yuk_kosullu,
            ),
            "inis": _faz_uygunlugu(
                "uygunsuz" if inis_ihlali else inis_durum_kodu, inis_uygun,
                "inis" not in eksik_fazlar and inis_mesafesi_var,
            ),
            "batarya": _faz_uygunlugu(
                "uygunsuz" if batarya_durum == "uygun_degil" else "", batarya_uygun,
                gercek_toplam_tuketim_mah is not None, yuk_kosullu,
            ),
            "sure": _faz_uygunlugu(
                "uygunsuz" if gercek_toplam_sure_sn is not None and not sure_uygun else "",
                sure_uygun, not eksik_sure_fazlari,
            ),
        }
        gorev_durumu = uygunluk_durumlarini_birlestir(faz_durumlari.values())

        kayit: Dict[str, Any] = {
            "sira": 0,
            "run_id": run_id,
            "siralama_ayar_sha256": siralama_ayar_sha256,
            "temel_aday_id": temel_id,
            "konfigurasyon_id": konf_id,
            "pervane": pervane,
            "kombinasyon_no": metin_al(seyir, "kombinasyon_no"),
            "kanat_aday_no": metin_al(seyir, "kanat_aday_no", varsayilan=metin_al(kutle, "aday_no")),
            "govde_aday_no": metin_al(seyir, "govde_aday_no"),
            "kanat_airfoil": metin_al(seyir, "kanat_airfoil", varsayilan=metin_al(kutle, "kanat_airfoil")),
            "AR_w": sayi_al(seyir, "AR_w", varsayilan=sayi_al(kutle, "AR")),
            "b_w_m": sayi_al(seyir, "b_w_m", varsayilan=sayi_al(kutle, "b_w_m", "aciklik_m")),
            "S_w_m2": sayi_al(seyir, "S_w_m2", varsayilan=sayi_al(kutle, "S_w_m2", "alan_m2")),
            "c_w_m": sayi_al(seyir, "c_w_m", varsayilan=sayi_al(kutle, "c_w_m", "veter_m")),
            "govde_D_m": sayi_al(seyir, "govde_D_m", varsayilan=sayi_al(kutle, "govde_D_m")),
            "govde_L_m": sayi_al(seyir, "govde_L_m", varsayilan=sayi_al(kutle, "govde_L_total_m")),
            "su_kutlesi_kg": su_kg,
            "bos_kutle_kg": bos_kutle_kg,
            "toplam_kutle_kg": toplam_kutle_kg,
            "su_kutle_orani": sayi_al(seyir, "su_kutle_orani"),
            # Fizibilite Özeti
            "gorev_uygunluk_durumu": gorev_durumu,
            "tum_fazlar_uygun": gorev_durumu == "uygun",
            "kalkis_20m_zorunlu": args.kalkis_20m_zorunlu,
            "inis_20m_zorunlu": args.inis_20m_zorunlu,
            **{f"{faz}_uygunluk_durumu": durum for faz, durum in faz_durumlari.items()},
            "kosullu_fazlar": ",".join(faz for faz, durum in faz_durumlari.items() if durum == "kosullu"),
            "verisi_eksik_fazlar": ",".join(faz for faz, durum in faz_durumlari.items() if durum == "veri_eksik"),
            "kalkis_uygun": faz_durumlari["kalkis"] == "uygun",
            "kalkis_durum": kalkis_durum,
            "kalkis_M1_durum": kalkis_m1_durum,
            "kalkis_M2_durum": kalkis_m2_durum,
            "tirmanis_uygun": faz_durumlari["tirmanis"] == "uygun",
            "tirmanis_durum": tirmanis_durum,
            "seyir_uygun": seyir_feasible,
            "yuk_birakma_uygun": faz_durumlari["yuk_birakma"] == "uygun",
            "yuk_birakma_durum": yuk_durum,
            "inis_uygun": faz_durumlari["inis"] == "uygun",
            "inis_durum": inis_durum,
            "batarya_uygun": batarya_uygun,
            "batarya_durum": batarya_durum,
            "enerji_butcesi_durum": enerji_butcesi_durum,
            "sure_uygun": sure_uygun,
            "uygunsuzluk_ozeti": "; ".join(uygunsuzluklar),
            # Puan Sütunları (Modüllerden Çıkan Toplam Puanlar)
            "toplam_performans_puani": toplam_performans_puani,
            "resmi_kalkis_puani_60": puan_kalkis_60,
            "puan_navigasyon_140": puan_navigasyon_140,
            "puan_yuklu_2tur_120": puan_yuklu_2tur,
            "puan_bos_1tur_20": puan_bos_1tur,
            "puan_enerji_60": puan_enerji_60,
            "puan_yuk_birakma_120": puan_yuk_birakma_120,
            "ham_puan_yuk_birakma": ham_puan_yuk_birakma,
            "resmi_inis_puani_140": puan_inis_140,
            # Ek Puan Karşılaştırmaları
            "mission2_400_puani": mission2_400_puani,
            "puan_M2_yuklu_kalkis_20": puan_kalkis_m2_20,
            "puan_M2_inis_60": puan_inis_m2_60,
            "tasarim_kalkis_puani_100": tasarim_kalkis_100,
            # Performans, Süre ve Enerji Metrikleri
            "kalkis_mesafe_m": kalkis_mesafe_m,
            "V_LOF_M2_m_s": kalkis_v_lof_m_s,
            "kalkis_20m_icinde": kalkis_20m,
            "inis_mesafe_m": inis_mesafe_m,
            "inis_20m_icinde": inis_20m,
            "kalkis_sure_s": kalkis_sure_s,
            "tirmanis_sure_s": tirmanis_sure_s,
            "seyir_nav_sure_s": seyir_nav_sure_s,
            "yuk_birakma_sure_s": yuk_toplam_sure_s,
            "inis_sure_s": inis_sure_s,
            "gercek_toplam_sure_sn": gercek_toplam_sure_sn,
            "kalkis_tuketim_mAh": kalkis_mah,
            "tirmanis_tuketim_mAh": tirmanis_mah,
            "seyir_tuketim_mAh": seyir_mah,
            "yuk_birakma_tuketim_mAh": yuk_mah,
            "kalkis_enerji_Wh": kalkis_wh,
            "tirmanis_enerji_Wh": tirmanis_wh,
            "seyir_enerji_Wh": seyir_wh,
            "yuk_birakma_enerji_Wh": yuk_wh,
            "inis_yaklasma_ek_butce_mah": inis_ek_butce_mah,
            "gercek_toplam_tuketim_mAh": gercek_toplam_tuketim_mah,
            "kalan_batarya_yuzde": kalan_batarya_yuzde,
            "gercek_toplam_enerji_Wh": gercek_toplam_enerji_wh,
            "CD_0": sayi_al(seyir, "CD_0"),
            "e_oswald": sayi_al(seyir, "e_oswald"),
            "LD_yuklu_duz": sayi_al(seyir, "LD_yuklu_duz"),
            "LD_bos_duz": sayi_al(seyir, "LD_bos_duz"),
        }
        birlestirilmis.append(kayit)

    # Enerji puanı, batarya bütçesinde kullanılan nihai görev enerjisine dayanır.
    enerji_endeksleri = {}
    for kayit in birlestirilmis:
        toplam_enerji = kayit["gercek_toplam_enerji_Wh"]
        if kayit["seyir_uygun"] and kayit["su_kutlesi_kg"] > 0 and toplam_enerji is not None and toplam_enerji > 0:
            enerji_endeksleri[kayit["konfigurasyon_id"]] = kayit["su_kutlesi_kg"] * 20.0 / toplam_enerji

    en_iyi_endeks = max(enerji_endeksleri.values(), default=0.0)
    for kayit in birlestirilmis:
        endeks = enerji_endeksleri.get(kayit["konfigurasyon_id"])
        yeni_puan = 60.0 * endeks / en_iyi_endeks if endeks is not None and en_iyi_endeks > 0 else 0.0
        kayit["puan_enerji_60"] = yeni_puan
        ortak_puan = kayit["puan_navigasyon_140"] + yeni_puan + kayit["puan_yuk_birakma_120"]
        kayit["toplam_performans_puani"] = round(
            kayit["resmi_kalkis_puani_60"] + ortak_puan + kayit["resmi_inis_puani_140"], 4
        )
        kayit["mission2_400_puani"] = round(
            kayit["puan_M2_yuklu_kalkis_20"] + ortak_puan + kayit["puan_M2_inis_60"], 4
        )

    # Sıralama:
    # 1) Görev uygunluk durumu
    # 2) Seçilen sıralama ölçütüne göre toplam puan (azalan)
    # 3) Eşitlik bozucu: tasarım kalkış puanı (azalan), toplam enerji Wh (artan), toplam kütle kg (artan)
    puan_anahtari = "mission2_400_puani" if args.siralama_puani == "mission2" else "toplam_performans_puani"

    birlestirilmis.sort(
        key=lambda r: (
            GOREV_UYGUNLUK_SIRASI[r["gorev_uygunluk_durumu"]],
            -(r[puan_anahtari] or 0.0),
            -(r["tasarim_kalkis_puani_100"] or 0.0),
            r["gercek_toplam_enerji_Wh"] if r["gercek_toplam_enerji_Wh"] is not None else float("inf"),
            r["toplam_kutle_kg"] if r["toplam_kutle_kg"] is not None else float("inf"),
        )
    )

    for idx, satir in enumerate(birlestirilmis, start=1):
        satir["sira"] = idx

    # VLM için İlk N Adayın Seçimi
    aday_havuzu = (
        [r for r in birlestirilmis if r["tum_fazlar_uygun"]]
        if args.sadece_uygun
        else birlestirilmis
    )

    ilk_n_listesi: List[Dict[str, Any]] = []
    gorulen_geometriler = set()

    for satir in aday_havuzu:
        if args.vlm_tekil_geometri:
            geom_id = satir["temel_aday_id"]
            if geom_id and geom_id in gorulen_geometriler:
                continue
            if geom_id:
                gorulen_geometriler.add(geom_id)

        kopya = dict(satir)
        kopya["vlm_sira"] = len(ilk_n_listesi) + 1
        ilk_n_listesi.append(kopya)
        if len(ilk_n_listesi) >= args.ilk_n:
            break

    return birlestirilmis, ilk_n_listesi


def argumanlari_coz(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tüm performans modüllerinin çıktılarını birleştirip aday uçakları puanlar ve sıralar."
    )
    kosu = parser.add_mutually_exclusive_group()
    kosu.add_argument("--faz-kosusu", type=Path, help="Tamamlanmış bir koşunun faz_kosusu.json dosyası.")
    kosu.add_argument("--fazlari-yenile", type=Path, metavar="KLASÖR",
                      help="Beş LLT fazını çalıştır ve sonuçları yeni bir klasörde sakla.")
    for faz in FAZ_DOSYALARI:
        parser.add_argument("--" + faz.replace("_", "-"), type=Path,
                            help=f"{faz} CSV’sinin açık yolu.")
    parser.add_argument("--itki", type=Path, help="Yeni LLT koşusu için itki tablosu.")
    parser.add_argument(
        "--cikti",
        type=Path,
        help="Genel sıralama CSV yolu (varsayılan: koşu klasöründe tum_adaylar_siralama.csv)",
    )
    parser.add_argument(
        "--vlm-cikti",
        dest="vlm_cikti",
        type=Path,
        help="VLM aday CSV yolu (varsayılan: koşu klasöründe vlm_ilk_500_aday.csv)",
    )
    parser.add_argument(
        "--ilk-n",
        dest="ilk_n",
        type=int,
        default=500,
        help="VLM için seçilecek aday sayısı (varsayılan: 500)",
    )
    parser.add_argument(
        "--siralama-puani",
        dest="siralama_puani",
        choices=("modul_toplamlari", "mission2"),
        default="modul_toplamlari",
        help="Sıralamada baz alınacak toplam puan: 'modul_toplamlari' (520p) veya 'mission2' (400p)",
    )
    parser.add_argument(
        "--vlm-tekil-geometri",
        dest="vlm_tekil_geometri",
        action="store_true",
        default=False,
        help="Etkinleştirilirse VLM listesinde her temel_aday_id (uçak geometrisi) yalnızca en iyi pervanesiyle 1 kez yer alır.",
    )
    parser.add_argument(
        "--sadece-uygun",
        dest="sadece_uygun",
        action="store_true",
        default=False,
        help="VLM listesine yalnızca görev durumu 'uygun' olan adayları alır.",
    )
    parser.add_argument(
        "--kalkis-20m-zorunlu",
        dest="kalkis_20m_zorunlu",
        action="store_true",
        default=True,
        help="20m kutu içi kalkışı zorunlu fizibilite kriteri olarak uygular (varsayılan: True).",
    )
    parser.add_argument(
        "--inis-20m-zorunlu",
        dest="inis_20m_zorunlu",
        action="store_true",
        default=False,
        help="Etkinleştirilirse 20m kutu içi duruşu zorunlu fizibilite kriteri yapar (varsayılan: False, 20m aşımı 40p alır).",
    )
    parser.add_argument(
        "--inis-ek-butce-mah",
        dest="inis_ek_butce_mah",
        type=inis_butcesi_argumani,
        help="İniş/yaklaşma bütçesini mAh olarak değiştir (varsayılan: seyir CSV'deki değer).",
    )
    return parser.parse_args(argv)


def _siralama_csv_yayimla(satirlar, hedef: Path, *, bos_sutunlar=()) -> None:
    hedef.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="aday_siralama_", dir=hedef.parent) as gecici:
        taslak = Path(gecici) / hedef.name
        csv_yaz(satirlar, taslak, bos_sutunlar=bos_sutunlar)
        taslak.replace(hedef)


def main(argv: Optional[List[str]] = None) -> int:
    args = argumanlari_coz(argv)
    try:
        yeni_klasor = dosya_yolu_coz(args.fazlari_yenile) if args.fazlari_yenile else None
        kayit = (yeni_klasor / KOSU_KAYDI_ADI if yeni_klasor else
                 dosya_yolu_coz(args.faz_kosusu or SCRIPT_DIR / KOSU_KAYDI_ADI))
        genel_ad, vlm_ad = "tum_adaylar_siralama.csv", "vlm_ilk_500_aday.csv"
        cikti_yolu = dosya_yolu_coz(args.cikti or kayit.parent / genel_ad)
        vlm_cikti_yolu = dosya_yolu_coz(args.vlm_cikti or kayit.parent / vlm_ad)
        faz_yollari = {kayit.parent / ad for ad in FAZ_DOSYALARI.values()}
        if yeni_klasor is None and kayit.is_file():
            kayit_verisi = json.loads(kayit.read_text(encoding="utf-8"))
            if isinstance(kayit_verisi, dict) and isinstance(kayit_verisi.get("dosyalar"), dict):
                faz_yollari.update(kayit.parent / bilgi["ad"] for bilgi in kayit_verisi["dosyalar"].values()
                                  if isinstance(bilgi, dict) and isinstance(bilgi.get("ad"), str))
        faz_yollari.update(dosya_yolu_coz(getattr(args, ad)) for ad in FAZ_DOSYALARI if getattr(args, ad) is not None)
        korunan_yollar = {kayit, kayit.parent / "itki_tablosu.csv", *faz_yollari}
        if args.itki is not None:
            korunan_yollar.add(dosya_yolu_coz(args.itki))
        if cikti_yolu == vlm_cikti_yolu or {cikti_yolu, vlm_cikti_yolu} & korunan_yollar:
            raise ValueError("Sıralama çıktı yolları birbirinden, faz CSV’lerinden ve koşu kaydından farklı olmalı.")

        if yeni_klasor is not None:
            if any(getattr(args, faz) is not None for faz in FAZ_DOSYALARI if faz != "kutle"):
                raise ValueError("--fazlari-yenile ile hazır faz CSV’leri birlikte kullanılamaz.")
            if yeni_klasor.exists():
                raise ValueError(f"Faz koşusu için yeni bir klasör belirtin: {yeni_klasor}")
            yeni_klasor.parent.mkdir(parents=True, exist_ok=True)
            kutle = args.kutle or SCRIPT_DIR / FAZ_DOSYALARI["kutle"]
            itki = args.itki or SCRIPT_DIR / "itki_tablosu.csv"
            with TemporaryDirectory(prefix="gorev_kosusu_", dir=yeni_klasor.parent) as gecici:
                taslak = Path(gecici) / "kosu"
                args.faz_kosusu = llt_fazlarini_yenile(taslak, kutle, itki, siralama_ayarlari=siralama_ayarlari_al(args))
                args.kutle = None
                tum_sirali, vlm_ilk_n = adaylari_degerlendir_ve_sirala(args)
                bos_vlm_sutunlari = [*tum_sirali[0], "vlm_sira"] if tum_sirali else ()
                csv_yaz(tum_sirali, taslak / genel_ad)
                csv_yaz(vlm_ilk_n, taslak / vlm_ad, bos_sutunlar=bos_vlm_sutunlari)
                taslak.rename(yeni_klasor)
        else:
            if args.itki is not None:
                raise ValueError("--itki, --fazlari-yenile ile kullanılır.")
            tum_sirali, vlm_ilk_n = adaylari_degerlendir_ve_sirala(args)
            bos_vlm_sutunlari = [*tum_sirali[0], "vlm_sira"] if tum_sirali else ()

        if yeni_klasor is None or cikti_yolu != yeni_klasor / genel_ad:
            _siralama_csv_yayimla(tum_sirali, cikti_yolu)
        if yeni_klasor is None or vlm_cikti_yolu != yeni_klasor / vlm_ad:
            _siralama_csv_yayimla(vlm_ilk_n, vlm_cikti_yolu, bos_sutunlar=bos_vlm_sutunlari)
    except (ValueError, OSError, csv.Error) as exc:
        print(f"HATA: {exc}", file=sys.stderr)
        return 2

    print(f"Toplam değerlendirilen konfigürasyon : {len(tum_sirali)}")
    print(f"Görev uygunluğu                     : {uygunluk_sayim_metni(tum_sirali, 'gorev_uygunluk_durumu')}")
    print(f"Genel sıralama çıktısı               : {cikti_yolu}")
    print(f"VLM ilk {len(vlm_ilk_n)} aday çıktısı              : {vlm_cikti_yolu}")

    if tum_sirali:
        en_iyi = tum_sirali[0]
        tuketim_ozeti = "belirsiz"
        if en_iyi["gercek_toplam_tuketim_mAh"] is not None:
            tuketim_ozeti = (
                f"{en_iyi['gercek_toplam_tuketim_mAh']} mAh "
                f"(Kalan: %{en_iyi['kalan_batarya_yuzde']})"
            )
        print(
            "\nEn İyi 1. Aday Özeti:\n"
            f"  konfigurasyon_id        : {en_iyi['konfigurasyon_id']}\n"
            f"  görev uygunluğu         : {en_iyi['gorev_uygunluk_durumu']}\n"
            f"  kanat_airfoil / pervane : {en_iyi['kanat_airfoil']} / {en_iyi['pervane']}\n"
            f"  toplam_performans_puani : {en_iyi['toplam_performans_puani']} "
            f"(Kalkış: {en_iyi['resmi_kalkis_puani_60']}, Nav: {en_iyi['puan_navigasyon_140']}, "
            f"Enerji: {en_iyi['puan_enerji_60']}, Yük: {en_iyi['puan_yuk_birakma_120']}, "
            f"İniş: {en_iyi['resmi_inis_puani_140']})\n"
            f"  mission2_400_puani      : {en_iyi['mission2_400_puani']}\n"
            f"  toplam_tuketim / süre   : {tuketim_ozeti} / {en_iyi['gercek_toplam_sure_sn']} s" +
            f"\n  batarya_durum / enerji  : {en_iyi['batarya_durum']} / {en_iyi['enerji_butcesi_durum']}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
