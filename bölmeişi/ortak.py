"""LLT dağıtımı, parça doğrulaması ve toplu sıralama."""
import hashlib
import json
import re
import shutil
import sys
import tempfile
import uuid
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

DIZIN = Path(__file__).resolve().parent
SCRIPTS = DIZIN.parent / "Scripts"
sys.dont_write_bytecode = True
sys.path.insert(0, str(SCRIPTS))
import aday_siralama as ana

ID = "konfigurasyon_id"
KUTLE = ana.FAZ_DOSYALARI["kutle"]
ITKI = SCRIPTS / "itki_tablosu.csv"


def kontrol(kosul, mesaj):
    if not kosul:
        raise ValueError(mesaj)


def oku(yol):
    return json.loads(yol.read_text(encoding="utf-8"))


def yaz(yol, veri):
    yol.write_text(json.dumps(veri, indent=2, ensure_ascii=False), encoding="utf-8")


def ozet(yol, metin=False):
    h = hashlib.sha256()
    with yol.open("rb") as f:
        for satir in f:
            h.update(satir.replace(b"\r\n", b"\n") if metin else satir)
    return h.hexdigest()


def ortam():
    # Ortak referans tabloları üyelerin deposundan okunur.
    dosyalar = [*SCRIPTS.glob("*.py"), *DIZIN.glob("*.py"), ITKI,
                SCRIPTS / "sabitler.txt", SCRIPTS / "llt_flapli_coklu_re.csv",
                SCRIPTS / "llt_flapsiz_coklu_re.csv"]
    dosyalar += [DIZIN.parent / ("openvsp_llt_" + ad + ".csv") for ad in
                 ("flapli_aday_ozet", "flapsiz_aday_ozet", "flapsiz_polar_detay")]
    return {p.relative_to(DIZIN.parent).as_posix(): ozet(p, True) for p in dosyalar}


def ortam_kontrol(beklenen):
    mevcut = ortam()
    fark = [k for k in mevcut.keys() | beklenen.keys() if mevcut.get(k) != beklenen.get(k)]
    kontrol(not fark, f"Kod, ayar veya ortak veri farklı: {fark}")


def paket(klasor, hedef=None):
    if hedef is None:
        hedef = klasor.with_suffix(".zip")
    with ZipFile(hedef, "x", ZIP_DEFLATED) as z:
        for p in klasor.iterdir():
            z.write(p, p.relative_to(klasor.parent).as_posix())
    return hedef


def yeni(yol):
    kontrol(not yol.exists(), f"Önce eski çıktıyı arşivleyin: {yol}")


def bol(kok, kaynak, adet):
    hedef = kok / "dagitim"
    yeni(hedef)
    adaylar = ana.performans_adaylarini_hazirla(ana.csv_oku(kaynak))
    kontrol(1 <= adet <= len(adaylar), f"Parça sayısı 1–{len(adaylar)} arasında olmalı.")
    ortak = {"kosu": uuid.uuid4().hex, "ortam": ortam(), "ayar": "LLT-varsayilan"}
    plan = {}
    with tempfile.TemporaryDirectory(dir=kok) as tmp:
        cikti = Path(tmp) / "dagitim"
        cikti.mkdir()
        for i in range(adet):
            no = str(i + 1)
            grup = adaylar[i*len(adaylar)//adet:(i+1)*len(adaylar)//adet]
            veri = cikti / ("veri" + no)
            ana.csv_yaz(grup, veri / KUTLE)
            plan[no] = dict(ortak, parca=no, adaylar=[r[ID] for r in grup],
                            kutle=ozet(veri / KUTLE))
            yaz(veri / "parca.json", plan[no])
            paket(veri)
            shutil.rmtree(veri)
        yaz(cikti / "plan.json", plan)
        (kok / "tümsonuçlar").mkdir(exist_ok=True)
        cikti.rename(hedef)
    print(f"{len(adaylar)} aday, {adet} ZIP: {hedef}")


def sonuclari_oku(klasor, bilgi):
    kontrol(oku(klasor / "parca.json") == bilgi, f"{klasor.name}: koşu/parça uyuşmuyor.")
    kontrol(ozet(klasor / KUTLE) == bilgi["kutle"], f"{klasor.name}: aday girdisi değişmiş.")
    kayit = klasor / ana.KOSU_KAYDI_ADI
    for faz, ad in ana.FAZ_DOSYALARI.items():
        kontrol(oku(kayit)["dosyalar"][faz]["ad"] == ad, f"{klasor.name}: yanlış faz dosyası.")
    args = ana.argumanlari_coz(["--faz-kosusu", str(kayit)])
    beklenen = set(bilgi["adaylar"])
    for faz, (_, satirlar) in ana._faz_kosusunu_oku(args).items():
        indeks = {}
        for r in satirlar:
            k = r[ID]
            kontrol(k in beklenen and k not in indeks, f"{klasor.name}/{faz}: yabancı/tekrarlı {k}")
            kontrol(not any("_hatasi" in str(v).lower() for v in r.values()),
                    f"{klasor.name}/{faz}: veri hatası {k} {r.get('hata_aciklamasi', '')}")
            indeks[k] = r
        kontrol(beklenen == indeks.keys(), f"{klasor.name}/{faz}: eksik {list(beklenen-indeks.keys())[:5]}")
        yield faz, [indeks[k] for k in bilgi["adaylar"]]


def calistir(kok):
    veriler = [p for p in kok.iterdir() if p.is_dir() and re.fullmatch(r"veri[1-9][0-9]*", p.name)]
    kontrol(len(veriler) == 1, "Bu klasöre tek bir veriN klasörü koyun.")
    veri = veriler[0]
    bilgi = oku(veri / "parca.json")
    kontrol(veri.name == "veri" + bilgi["parca"] and bilgi["ayar"] == "LLT-varsayilan",
            "Parça adı veya ayar yanlış.")
    hedef = kok / ("sonuc" + bilgi["parca"])
    zip_yolu = hedef.with_suffix(".zip")
    yeni(zip_yolu)
    ortam_kontrol(bilgi["ortam"])
    kontrol(ozet(veri / KUTLE) == bilgi["kutle"], "Aday girdisi değişmiş.")
    ara = kok / ("ara_" + hedef.name)
    kimlik = ara / "parca.json"
    if not ara.exists():
        yeni(hedef)
        ara.mkdir()
        yaz(kimlik, bilgi)
    kontrol(oku(kimlik) == bilgi, f"Eski koşunun ara sonuçlarını arşivleyin: {ara}")
    sonuc = hedef if hedef.exists() else ara / hedef.name
    if not sonuc.exists():
        ana.llt_fazlarini_yenile(sonuc, veri / KUTLE, ITKI)
    ortam_kontrol(bilgi["ortam"])
    if not (sonuc / "parca.json").exists() and sonuc != hedef:
        yaz(sonuc / "parca.json", bilgi)
    for _ in sonuclari_oku(sonuc, bilgi):
        pass
    for p in sonuc.iterdir():
        if p.name not in (*ana.FAZ_DOSYALARI.values(), ana.KOSU_KAYDI_ADI, "parca.json"):
            p.unlink()
    with tempfile.TemporaryDirectory(dir=ara) as tmp:
        arsiv = paket(sonuc, Path(tmp) / zip_yolu.name)
        if sonuc != hedef:
            sonuc.rename(hedef)
        arsiv.rename(zip_yolu)
    kimlik.unlink()
    ara.rmdir()
    print(f"Gönderilecek dosya: {zip_yolu}")


def kalkis_puanlarini_yenile(rows):
    # kalkis_hesabi.calculate içindeki bağıl tasarım puanı (varsayılan 20 m).
    # Başarısız kalkışların puanı diğer adaylardan bağımsızdır.
    uygun = [r for r in rows if ana.bool_al(r, "kalkis_20m_basarili")]
    if not uygun:
        return
    verim = []
    for r in uygun:
        enerji = float(r["enerji_M2_ort_ivme_Wh"])
        verim.append(float(r["su_payload_kg"]) / enerji if enerji > 0 else 0.)
    en_iyi = max(verim) or 1.
    hiz = max(float(r["V_stall_M2_m_s"]) for r in uygun) or 1.
    for r, e in zip(uygun, verim):
        s = (20. - float(r["S_G_M2_kriter_m"])) / 20.
        v = 1. - float(r["V_stall_M2_m_s"]) / hiz
        r["tasarim_kalkis_puani_100"] = round(100. * (.50*s + .35*(e/en_iyi) + .15*v), 4)


def birlestir(kok):
    hedef = kok / "nihai"
    yeni(hedef)
    plan = oku(kok / "dagitim" / "plan.json")
    gelen = kok / "tümsonuçlar"
    beklenen = {"sonuc" + no for no in plan}
    bulunan = {p.name for p in gelen.iterdir() if not p.name.startswith(".")}
    kontrol(beklenen == bulunan, f"Eksik: {beklenen-bulunan}, beklenmeyen: {bulunan-beklenen}")
    ilk = plan["1"]
    ortam_kontrol(ilk["ortam"])
    tablolar = {faz: [] for faz in ana.FAZ_DOSYALARI}
    sahip = {}
    for no, bilgi in plan.items():
        klasor = gelen / ("sonuc" + no)
        kontrol(bilgi["parca"] == no and all(bilgi[k] == ilk[k] for k in ("kosu", "ortam", "ayar")),
                f"Dağıtım planı tutarsız: {no}")
        for k in bilgi["adaylar"]:
            kontrol(k not in sahip, f"Dağıtımda tekrarlı ID: {k}")
            sahip[k] = klasor.name
        for faz, satirlar in sonuclari_oku(klasor, bilgi):
            tablolar[faz].extend(satirlar)
    kalkis_puanlarini_yenile(tablolar["kalkis"])
    for i, r in enumerate(tablolar["seyir"], 1):
        r["kombinasyon_no"] = i
        # Parçaya göre normalize edilmiş geçici puanları taşımayın.
        for alan in ("puan_enerji_60", "toplam_yarisma_puani", "tam_gorev_toplam_puani"):
            r.pop(alan, None)
    with tempfile.TemporaryDirectory(dir=kok) as tmp:
        cikti = Path(tmp) / "nihai"
        yollar = {faz: cikti / ad for faz, ad in ana.FAZ_DOSYALARI.items()}
        for faz, yol in yollar.items():
            ana.csv_yaz(tablolar[faz], yol)
        tablolar.clear()
        kayit = ana.faz_kosusu_kaydet(yollar)
        sirali, vlm = ana.adaylari_degerlendir_ve_sirala(
            ana.argumanlari_coz(["--faz-kosusu", str(kayit)]))
        ana.csv_yaz(sirali, cikti / "tum_adaylar_siralama.csv")
        ana.csv_yaz(vlm, cikti / "vlm_ilk_500_aday.csv", bos_sutunlar=[*sirali[0], "vlm_sira"])
        yaz(cikti / "plan.json", plan)
        cikti.rename(hedef)
    print(f"{len(sirali)} aday: {hedef}")
