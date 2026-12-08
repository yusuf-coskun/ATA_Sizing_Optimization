"""Aday üretimini gövde başına ayrı süreçlerde çalıştır ve kaldığı yerden sürdür."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


GOVDE_ISI = """
import sys
from contextlib import redirect_stdout
from io import StringIO

import ana
import govde_agirlik_tahmini as govde

with redirect_stdout(StringIO()):
    import govde_boyutlandirma as geometri

if len(sys.argv) == 1:
    print(len(geometri.D_arr))
else:
    i = int(sys.argv[1])
    hesapla = govde.geometriden_agirlik_hesapla
    govde.geometriden_agirlik_hesapla = lambda g: hesapla(g)[i:i + 1]
    raise SystemExit(ana.main(["--cikti", sys.argv[2]]))
"""


def kosu_imzasi(proje):
    scripts = proje / "Scripts"
    dosyalar = [*scripts.glob("*.py"), scripts / "itki_tablosu.csv"]
    if (scripts / "sabitler.txt").is_file():
        dosyalar.append(scripts / "sabitler.txt")
    dosyalar.extend((proje / "airfoils").glob("*.dat"))
    dosyalar.extend((proje / "airfoils_flap").glob("*.dat"))
    return {
        "python": sys.version,
        "dosyalar": {
            p.relative_to(proje).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(dosyalar)
        },
    }


def kilitle(dosya):
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(dosya.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(dosya.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def birlestir(parcalar, cikti):
    with TemporaryDirectory(dir=cikti.parent) as tmp:
        ara = Path(tmp) / cikti.name
        kimlikler = set()
        baslik = None
        with ara.open("w", encoding="utf-8-sig", newline="") as f:
            yazici = csv.writer(f)
            for parca in parcalar:
                with parca.open(encoding="utf-8-sig", newline="") as g:
                    okuyucu = csv.reader(g)
                    sutunlar = next(okuyucu)
                    if baslik is None:
                        baslik = sutunlar
                        kimlik_indeksi = baslik.index("konfigurasyon_id")
                        yazici.writerow(baslik)
                    if sutunlar != baslik:
                        raise ValueError(f"CSV sütunları farklı: {parca}")
                    for satir in okuyucu:
                        if len(satir) != len(baslik):
                            raise ValueError(f"Geçersiz CSV satırı: {parca}")
                        kimlik = satir[kimlik_indeksi]
                        if not kimlik or kimlik in kimlikler:
                            raise ValueError(f"Boş veya tekrarlı konfigürasyon kimliği: {kimlik}")
                        kimlikler.add(kimlik)
                        yazici.writerow(satir)
        if cikti.exists():
            raise FileExistsError(f"Çıktı zaten var: {cikti}")
        ara.rename(cikti)
    return len(kimlikler)


def calistir(proje, cikti):
    scripts = proje / "Scripts"
    komut = [sys.executable, "-u", "-B", "-c", GOVDE_ISI]
    durum = cikti.with_name(f".{cikti.name}.parcalar")
    durum.mkdir(parents=True, exist_ok=True)
    with (durum / "kosu.lock").open("a+b") as kilit:
        kilit.seek(0)
        try:
            kilitle(kilit)
        except OSError as exc:
            raise RuntimeError("Bu çıktı için başka bir koşu çalışıyor.") from exc
        if cikti.exists():
            raise FileExistsError(f"Çıktı zaten var: {cikti}")
        imza = kosu_imzasi(proje)
        sayi = int(subprocess.check_output(komut, cwd=scripts, text=True).strip())
        if sayi < 1:
            raise ValueError("Gövde kombinasyonu bulunamadı.")
        meta = {"girdi": imza, "govde_sayisi": sayi}
        plan = durum / "plan.json"
        if plan.exists():
            if json.loads(plan.read_text(encoding="utf-8")) != meta:
                raise ValueError("Kod veya girdi değişmiş. Yeni bir çıktı adı seçin.")
        else:
            gecici_plan = durum / "plan.tmp"
            gecici_plan.write_text(json.dumps(meta), encoding="utf-8")
            gecici_plan.replace(plan)
        parcalar = [durum / f"{i + 1:04d}.csv" for i in range(sayi)]
        for i, parca in enumerate(parcalar):
            if parca.is_file():
                print(f"Gövde {i + 1}/{sayi} hazır, devam ediliyor.", flush=True)
                continue
            print(f"Gövde {i + 1}/{sayi} hesaplanıyor.", flush=True)
            with TemporaryDirectory(dir=durum) as tmp:
                ara = Path(tmp) / parca.name
                sonuc = subprocess.run([*komut, str(i), str(ara)], cwd=scripts)
                if sonuc.returncode:
                    print(f"Gövde {i + 1} tamamlanamadı (kod {sonuc.returncode}).", file=sys.stderr)
                    return sonuc.returncode if sonuc.returncode > 0 else 128 - sonuc.returncode
                if kosu_imzasi(proje) != imza:
                    raise ValueError("Hesap sırasında kod veya girdi değişti.")
                ara.rename(parca)
        toplam = birlestir(parcalar, cikti)
        print(f"{toplam:,} uçak-pervane konfigürasyonu kaydedildi: {cikti}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proje", type=Path, default=Path.cwd())
    parser.add_argument("--cikti", type=Path, required=True)
    args = parser.parse_args()
    try:
        return calistir(args.proje.resolve(), args.cikti.resolve())
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"HATA: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
