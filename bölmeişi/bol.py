import argparse
from pathlib import Path
from ortak import DIZIN, SCRIPTS, KUTLE, bol

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pervaneli LLT adaylarını ZIP olarak dağıt.")
    parser.add_argument("adet", type=int)
    parser.add_argument("--kutle", type=Path, default=SCRIPTS / KUTLE)
    args = parser.parse_args()
    bol(DIZIN, args.kutle, args.adet)
