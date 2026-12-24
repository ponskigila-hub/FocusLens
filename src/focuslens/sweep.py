"""Jalankan semua skenario dengan beberapa seed. Aman dihentikan: run yang selesai dilewati saat dijalankan lagi.

python -m focuslens.sweep
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

# Seed 42 untuk B0-E3 sudah ada dari training pertama.
PLAN = [(e, s) for s in (42, 43, 44) for e in ("E3a", "E3b", "E5", "B0", "E1", "E2", "E3", "E4")
        if not (s == 42 and e in ("B0", "E1", "E2", "E3"))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("runs/seeds"))
    ap.add_argument("--smoke", action="store_true", help="1 epoch, 64 klip, satu run")
    args = ap.parse_args()
    plan, extra, root = PLAN, [], args.out
    if args.smoke:
        plan, extra, root = PLAN[:1], ["--limit", "64", "--epochs", "1"], args.out.with_name("smoke-seeds")
    root.mkdir(parents=True, exist_ok=True)
    failed = []
    for i, (exp, seed) in enumerate(plan, 1):
        out = root / f"{exp}-s{seed}"
        if (out / "summary.json").exists():
            print(f"[{i}/{len(plan)}] {out.name}: sudah selesai, dilewati", flush=True)
            continue
        if out.exists():
            shutil.rmtree(out)  # sisa run yang terputus; train.py menolak folder yang sudah berisi
        print(f"[{i}/{len(plan)}] {out.name}", flush=True)
        with open(root / f"{out.name}.log", "w", encoding="utf-8") as log:
            cmd = [sys.executable, "-m", "focuslens.train", "--exp", exp, "--seed", str(seed), "--out", str(out), *extra]
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as p:
                for line in p.stdout:
                    log.write(line)
                    print("   ", line, end="", flush=True)
        if p.returncode:
            failed.append(out.name)
    print("SELESAI" if not failed else f"GAGAL: {failed}. Jalankan perintah yang sama lagi untuk mengulang.")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
