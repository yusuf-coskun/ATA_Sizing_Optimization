"""Gerçek faz modülleriyle 20 sentetik aday, iki ZIP ve hata senaryoları."""
from ortak import DIZIN, SCRIPTS, KUTLE, ID, ITKI, ana, bol, calistir, birlestir, oku, yaz
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from unittest.mock import patch


def reddet(kok, mesaj):
    try:
        birlestir(kok)
    except ValueError as hata:
        assert mesaj in str(hata), hata
        assert not (kok / "nihai").exists()
        print("Beklenen ret:", hata)
    else:
        raise AssertionError(mesaj)


def dene():
    if not (DIZIN.parent / ".test-kopyasi").exists():
        raise RuntimeError("Yalnızca geçici kopyada çalıştırılabilir.")
    with TemporaryDirectory(dir=DIZIN) as tmp:
        kok = Path(tmp)
        kaynak = ana.csv_oku(SCRIPTS / KUTLE)
        adaylar = []
        esleme = {}
        for i in range(20):
            r = kaynak[i * len(kaynak) // 20].copy()
            eski = r["temel_aday_id"]
            for alan in (ID, "temel_aday_id"):
                r.pop(alan, None)
            for alan in ("total_kutle", "total_susuz_kutle"):
                for birim, carpan in (("_g", 1), ("_kg", .001)):
                    r[alan+birim] = str(float(r[alan+birim]) + (1+int(eski[-2:],16)%20)*carpan)
            adaylar.append(r)
            esleme[eski] = ana.performans_adaylarini_hazirla([r])[0]["temel_aday_id"]
        # Yalnız geçici proje kopyasındaki referans kimliklerini eşleştir.
        import csv
        from flap_konfigurasyonu import polar_flap_bilgisi
        for p in [*SCRIPTS.glob("llt*csv"), *DIZIN.parent.glob("openvsp*csv")]:
            etiket = polar_flap_bilgisi("flapli" in p.name)
            with p.open(encoding="utf-8-sig", newline="") as f, p.with_suffix(".tmp").open(
                    "w", encoding="utf-8-sig", newline="") as out:
                reader = csv.DictReader(f)
                writer = csv.DictWriter(out, list(dict.fromkeys([*reader.fieldnames, *etiket])))
                writer.writeheader()
                for row in reader:
                    eski = row.get("temel_aday_id")
                    if eski and eski not in esleme:
                        continue
                    if eski:
                        row["temel_aday_id"] = esleme[eski]
                        if ID in row:
                            row[ID] = row[ID].replace(eski, esleme[eski])
                    writer.writerow({**etiket, **row})
            p.with_suffix(".tmp").replace(p)
        ana.csv_yaz(ana.performans_adaylarini_hazirla(adaylar), kok / KUTLE)
        bol(kok, kok / KUTLE, 2)
        for i in (2, 1):
            uye = kok / str(i)
            with ZipFile(kok / "dagitim" / f"veri{i}.zip") as z:
                z.extractall(uye)
            if i == 2:
                with patch("ortak.paket", side_effect=OSError("ZIP kesildi")):
                    try:
                        calistir(uye)
                    except OSError as hata:
                        assert str(hata) == "ZIP kesildi"
                    else:
                        raise AssertionError("ZIP hatası bekleniyordu")
                assert not (uye / f"sonuc{i}.zip").exists()
                with patch.object(ana, "llt_fazlarini_yenile", side_effect=AssertionError("Tekrar hesaplandı")):
                    calistir(uye)
            else:
                calistir(uye)
            with ZipFile(uye / f"sonuc{i}.zip") as z:
                z.extractall(kok / "tümsonuçlar")
            if i == 2:
                reddet(kok, "sonuc1")
        parca = kok / "tümsonuçlar" / "sonuc1"
        meta = parca / "parca.json"
        bilgi = oku(meta)
        for alan in ("kosu", "ayar", "ortam"):
            yaz(meta, dict(bilgi, **{alan: "farklı"}))
            reddet(kok, "uyuşmuyor")
        yaz(meta, bilgi)
        yollar = {f: parca / ad for f, ad in ana.FAZ_DOSYALARI.items()}
        yol = yollar["kalkis"]
        satirlar = ana.csv_oku(yol)
        for rows, mesaj in [(satirlar[:-1], "eksik"), (satirlar + satirlar[:1], "tekrarlı"),
                            ([dict(satirlar[0], durum="veri_hatasi")] + satirlar[1:], "veri hatası")]:
            ana.csv_yaz(rows, yol)
            ana.faz_kosusu_kaydet(yollar)
            reddet(kok, mesaj)
        ana.csv_yaz(list(reversed(satirlar)), yol)
        ana.faz_kosusu_kaydet(yollar)
        birlestir(kok)
        kayit = ana.llt_fazlarini_yenile(kok / "tek", kok / KUTLE, ITKI)
        assert ana.main(["--faz-kosusu", str(kayit)]) == 0
        for ad in ("tum_adaylar_siralama.csv", "vlm_ilk_500_aday.csv"):
            a, b = (ana.csv_oku(kok / d / ad) for d in ("tek", "nihai"))
            assert len(a) == len(b) and a
            for x, y in zip(a, b):
                assert x == y, {k: (x[k], y.get(k)) for k in x if x[k] != y.get(k)}
            print(ad, len(a), "satır, tüm alanlar eşleşti.")
        (kok / "nihai").rename(kok / "ilk_nihai")
        tirmanis = ana.csv_oku(yollar["tirmanis"])
        tirmanis[0]["durum"] = "veri_araligi_disinda"
        ana.csv_yaz(tirmanis, yollar["tirmanis"])
        ana.faz_kosusu_kaydet(yollar)
        birlestir(kok)
        sonuc = ana.csv_oku(kok / "nihai" / "tum_adaylar_siralama.csv")
        assert len(sonuc) == len(adaylar)
        assert next(r for r in sonuc if r[ID] == tirmanis[0][ID])["tirmanis_uygunluk_durumu"] == "veri_eksik"


def test_zip():
    import shutil
    import subprocess
    import sys
    from ortak import ortam
    with TemporaryDirectory(dir=DIZIN) as tmp:
        for ad in [*ortam(), "Scripts/" + KUTLE]:
            hedef = Path(tmp) / ad
            hedef.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(DIZIN.parent / ad, hedef)
        (Path(tmp) / ".test-kopyasi").touch()
        subprocess.run([sys.executable, "-B", "-u", "-c",
                        "import test_sentetik; test_sentetik.dene()"],
                       cwd=Path(tmp) / DIZIN.name, check=True)


if __name__ == "__main__":
    test_zip()
