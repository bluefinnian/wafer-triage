"""Watched drop folder: every file that appears in IN is scored, results go to OUT (CSV, JSON and E142 per wafer),
and the input moves to IN/processed (or IN/failed with a .error.txt). Polls every few seconds; standard library only.
Run: python drop_folder.py --in /data/in --out /data/out"""
import os, time, shutil, argparse, traceback
import triage_service as ts

def once(src, dst, e142=True):
    os.makedirs(os.path.join(src, "processed"), exist_ok=True); os.makedirs(os.path.join(src, "failed"), exist_ok=True)
    done = 0
    for f in sorted(os.listdir(src)):
        p = os.path.join(src, f)
        if not os.path.isfile(p) or f.startswith(".") or f.endswith(".part"): continue
        if time.time() - os.path.getmtime(p) < 2: continue          # still being copied
        try:
            wafers, res = ts.score_files([p]); ts.write_results(res, dst, os.path.splitext(f)[0], wafers, e142)
            shutil.move(p, os.path.join(src, "processed", f)); done += 1
        except Exception:
            shutil.move(p, os.path.join(src, "failed", f)); open(os.path.join(src, "failed", f + ".error.txt"), "w").write(traceback.format_exc())
    return done

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--in", dest="src", required=True); a.add_argument("--out", required=True)
    a.add_argument("--every", type=float, default=5); a.add_argument("--no-e142", action="store_true"); a = a.parse_args()
    print("watching %s -> %s" % (a.src, a.out), flush=True)
    while True:
        n = once(a.src, a.out, not a.no_e142)
        if n: print("scored %d file(s)" % n, flush=True)
        time.sleep(a.every)
