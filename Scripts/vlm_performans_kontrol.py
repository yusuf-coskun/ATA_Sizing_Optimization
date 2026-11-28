from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile


def dogrula(kosul: bool, aciklama: str) -> None:
    if not kosul:
        raise SystemExit(f"BAŞARISIZ — {aciklama}")


def durum_oku(cikti: Path) -> dict:
    durum = cikti.with_name(f"{cikti.name}.durum.json")
    dogrula(durum.is_file(), f"Durum kaydı yok: {durum.name}.")
    return json.loads(durum.read_text(encoding="utf-8"))


def performansi_kontrol_et(scripts: Path, gecici: Path) -> None:
    from aday_siralama import csv_oku, csv_yaz
    from lifting_line_cozucu import logger
    import kalkis_hesabi
    import vlm_entegrasyonu as vlm

    logger.setLevel(logging.ERROR)
    adaylar = csv_oku(scripts / "vlm_ilk_500_aday.csv")
    dogrula(bool(adaylar), "Test için aday listesi gerekli.")
    aday = adaylar[0]
    kimlik = aday["konfigurasyon_id"]
    secim = gecici / "secim.csv"
    csv_yaz([aday], secim)

    proje = scripts.parent
    argumanlar = [
        "--cozucu", "numpy_vlm",
        "--girdi", str(secim),
        "--kutle", str(scripts / "kanat_kuyruk_govde_kutleli.csv"),
        "--llt-flapsiz", str(scripts / "llt_flapsiz_coklu_re.csv"),
        "--llt-flapli", str(scripts / "llt_flapli_coklu_re.csv"),
        "--drag-polar", str(proje / "openvsp_llt_flapsiz_polar_detay.csv"),
        "--drag-ozet", str(proje / "openvsp_llt_flapsiz_aday_ozet.csv"),
        "--drag-polar-flapli", str(proje / "openvsp_llt_flapli_polar_detay.csv"),
        "--drag-ozet-flapli", str(proje / "openvsp_llt_flapli_aday_ozet.csv"),
    ]

    def calistir(klasor, cikti, *ek_argumanlar, itki=scripts / "itki_tablosu.csv"):
        gunluk = io.StringIO()
        with contextlib.redirect_stdout(gunluk), contextlib.redirect_stderr(gunluk):
            kod = vlm.main([
                *argumanlar, "--itki", str(itki),
                "--vlm-klasoru", str(klasor), "--cikti", str(cikti), *ek_argumanlar,
            ])
        return kod, gunluk.getvalue()

    faz_klasoru = gecici / "fazlar"
    normal_csv = gecici / "vlm_nihai_ucak_siralamasi.csv"
    analytic_csv = gecici / "vlm_analitik_siralama.csv"
    with patch.object(vlm, "_analitik_vlm_yeniden_puanla", side_effect=AssertionError("Analitik hesap çağrıldı.")):
        kod, gunluk = calistir(faz_klasoru, normal_csv)
    dogrula(kod == 0 and normal_csv.is_file(), gunluk)
    normal = csv_oku(normal_csv)
    dogrula(
        len(normal) == 1
        and normal[0]["konfigurasyon_id"] == kimlik
        and normal[0]["performans_hesap_yontemi"] == "faz_yeniden_hesaplama"
        and "gercek_toplam_tuketim_mAh_vlm" in normal[0]
        and "tahmini_toplam_tuketim_mAh_vlm" not in normal[0],
        "Normal sıralama yöntem veya kimlik bakımından tutarsız.",
    )
    fazlar = (
        "kalkis_sonuclari", "tirmanis_sonuclari", "seyir_optimizasyon_sonuclari",
        "yuk_birakma_sonuclari", "inis_sonuclari",
    )
    for ad in fazlar:
        yol = faz_klasoru / f"vlm_{ad}.csv"
        dogrula(
            yol.is_file() and [r["konfigurasyon_id"] for r in csv_oku(yol)] == [kimlik],
            f"{ad} fazı beklenen tek konfigürasyonu üretmedi.",
        )
    dogrula(durum_oku(normal_csv)["durum"] == "basarili", "Normal çalışma durumu hatalı.")
    print("GEÇTİ — Beş faz çalıştı ve normal sıralama faz_yeniden_hesaplama olarak etiketlendi.")

    onceki_csv = normal_csv.read_bytes()
    with patch.object(
        vlm, "performans_modullerini_vlm_ile_calistir", side_effect=AssertionError("Faz modülü çağrıldı."),
    ):
        kod, gunluk = calistir(gecici / "analitik", normal_csv, "--analitik-olcekleme")
    dogrula(kod == 0 and analytic_csv.is_file(), gunluk)
    analitik = csv_oku(analytic_csv)
    dogrula(
        len(analitik) == 1
        and analitik[0]["performans_hesap_yontemi"] == "analitik_olcekleme"
        and "tahmini_toplam_tuketim_mAh_vlm" in analitik[0]
        and "tahmini_toplam_enerji_Wh_vlm" in analitik[0]
        and "gercek_toplam_tuketim_mAh_vlm" not in analitik[0]
        and "gercek_toplam_enerji_Wh_vlm" not in analitik[0]
        and normal_csv.read_bytes() == onceki_csv,
        "Analitik tahmin etiketi, alanları veya çıktı ayrımı hatalı.",
    )
    dogrula(durum_oku(analytic_csv)["durum"] == "basarili", "Analitik çalışma durumu hatalı.")
    print("GEÇTİ — Açıkça seçilen analitik mod ayrı bir CSV ve tahmini tüketim alanları üretti.")

    hata_csv = gecici / "hata.csv"
    hatali_itki = gecici / "vlm_kontrol_olmayan_itki.csv"
    with patch.object(vlm, "_analitik_vlm_yeniden_puanla", side_effect=AssertionError("Analitik yedek çağrıldı.")):
        kod, gunluk = calistir(gecici / "hata", hata_csv, itki=hatali_itki)
    hata = durum_oku(hata_csv)
    dogrula(
        kod != 0
        and hata["durum"] == "basarisiz"
        and hata["faz"] == "kalkis_hesabi"
        and hata["cikis_kodu"] not in (0, None)
        and hatali_itki.name in hata["hata_mesaji"]
        and not hata["nihai_csv_yazildi"]
        and not hata_csv.exists()
        and not (gecici / "hata_analitik.csv").exists(),
        gunluk,
    )
    print(f"GEÇTİ — {hata['faz']} hatası kaydedildi. Çıkış kodu {hata['cikis_kodu']}. Sıralama yayımlanmadı.")

    eski_faz = faz_klasoru / "vlm_kalkis_sonuclari.csv"
    onceki_faz = eski_faz.read_bytes()
    with patch.object(kalkis_hesabi, "main", return_value=0):
        kod, gunluk = calistir(faz_klasoru, normal_csv)
    hata = durum_oku(normal_csv)
    dogrula(
        kod != 0
        and hata["faz"] == "kalkis_hesabi"
        and hata["hata_turu"] == "eksik_cikti"
        and not hata["nihai_csv_yazildi"]
        and normal_csv.read_bytes() == onceki_csv
        and eski_faz.read_bytes() == onceki_faz,
        gunluk,
    )
    print("GEÇTİ — Eski faz CSV’si eksik yeni çıktıyı maskelemedi.")


def main() -> None:
    parser = argparse.ArgumentParser(description="VLM performans yöntemini ve hata akışını kontrol eder.")
    parser.add_argument("--scripts", required=True, type=Path, help="Projenin Scripts klasörü")
    parser.add_argument("--paket", type=Path, default=Path(__file__).with_name("vlm_geometri_duzeltmesi.zip"))
    args = parser.parse_args()
    scripts = args.scripts.resolve()
    moduller = (
        "vlm_entegrasyonu.py", "llt_csv_okuyucu.py", "vspaero_cozucu.py",
        "tirmanis_hesabi.py", "aday_pervane.py",
    )
    with TemporaryDirectory(prefix="vlm_performans_kontrol_") as klasor:
        gecici = Path(klasor)
        with ZipFile(args.paket) as paket:
            for ad in moduller:
                (gecici / ad).write_bytes(paket.read(ad))
        sys.dont_write_bytecode = True
        sys.path[:0] = [str(gecici), str(scripts)]
        performansi_kontrol_et(scripts, gecici)


if __name__ == "__main__":
    main()
