"""Record a ~2 minute walk-through of the app with no one at the keyboard.

Starts the Streamlit app, drives it with Playwright (Chromium) and films the browser window (JPEG frames at about
6 per second, joined by ffmpeg), with a caption bar saying what is on screen: the reviewer workspace on the demo
STDF lots (keyboard review, bin view, lot view), then the Trends page. Output: demo/wafer_triage_demo.mp4.
Needs: pip install playwright streamlit; a Chromium (playwright install chromium, or --chrome PATH); ffmpeg.
Usage: python demo/record_demo.py [--chrome /path/to/chrome] [--port 8599]"""
import argparse, os, shutil, subprocess, sys, time, glob, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--chrome", default=None); ap.add_argument("--port", type=int, default=8599)
ap.add_argument("--out", default=os.path.join(ROOT, "demo", "wafer_triage_demo.mp4")); a = ap.parse_args()
W, H = 1440, 900
CAPTION_JS = """(t) => {
  let d = document.getElementById('demo-caption');
  if (!d) { d = document.createElement('div'); d.id = 'demo-caption';
    d.style.cssText = 'position:fixed;left:0;right:0;bottom:0;z-index:999999;padding:14px 28px;background:rgba(20,24,33,.88);' +
      'color:#fff;font:500 20px/1.35 system-ui,-apple-system,Segoe UI,sans-serif;text-align:center;pointer-events:none';
    document.body.appendChild(d); }
  d.textContent = t; }"""


def wait_up(url, secs=60):
    for _ in range(secs):
        try: urllib.request.urlopen(url, timeout=2); return
        except Exception: time.sleep(1)
    raise RuntimeError("app did not start at " + url)


def main():
    from playwright.sync_api import sync_playwright
    url = f"http://localhost:{a.port}"
    app = subprocess.Popen([sys.executable, "-m", "streamlit", "run", os.path.join(ROOT, "app", "streamlit_app.py"), "--server.headless", "true",
                            "--server.port", str(a.port), "--browser.gatherUsageStats", "false", "--client.toolbarMode", "viewer"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    vid_dir = os.path.join(ROOT, "demo", "_frames"); shutil.rmtree(vid_dir, ignore_errors=True); os.makedirs(vid_dir)
    frames = []   # (path, seconds on screen)
    try:
        wait_up(url + "/_stcore/health")
        with sync_playwright() as p:
            b = p.chromium.launch(executable_path=a.chrome) if a.chrome else p.chromium.launch()
            ctx = b.new_context(viewport={"width": W, "height": H}); pg = ctx.new_page()
            def film(secs, fps=6):
                """Keep filming for secs of real time; each frame lasts until the next one is taken."""
                end = time.time() + secs
                while True:
                    t0 = time.time(); f = os.path.join(vid_dir, "%05d.jpg" % len(frames)); pg.screenshot(path=f, type="jpeg", quality=80)
                    left = end - time.time(); dt = max(1 / fps - (time.time() - t0), 0)
                    if left <= 0: frames.append([f, time.time() - t0]); break
                    time.sleep(min(dt, left)); frames.append([f, time.time() - t0])
            def say(text, secs):
                pg.evaluate(CAPTION_JS, text); film(secs)
            def click(text, exact=True, secs=0.0):
                pg.get_by_text(text, exact=exact).first.click(); film(max(secs, 0.2))
            pg.goto(url + "/Reviewer_workspace"); pg.wait_for_selector("text=Reviewer workspace", timeout=60000)
            say("Wafer triage: an automatic defect check for wafer test maps. This is the reviewer workspace.", 5)
            click("Load the demo lots with bin codes", exact=False)
            pg.wait_for_selector("text=Model call", timeout=120000)
            say("Three lots arrive as STDF tester files. The tool scored all 75 wafers and queued only the ones it flagged.", 6)
            say("For each flagged wafer: the call, the reasons in plain words, and the most similar confirmed wafers.", 6)
            pg.keyboard.press("a"); film(2.5)
            say("Agree? Press A. The review is logged and the next flagged wafer opens.", 4)
            click("Bins", secs=2)
            say("Bin view: failing dies coloured by tester bin. The tool states which bin the pattern is made of. (Demo bins are simulated.)", 7)
            pg.get_by_text("Model call", exact=False).first.click()   # move focus off the radio so J reaches the page
            pg.keyboard.press("j"); film(2.5)
            say("J and K move through the queue. A reviewer can correct the types and save; corrections become training data.", 6)
            click("Lot view", secs=2); pg.mouse.wheel(0, 500); film(1.5)
            say("Lot view: every wafer of a lot at a glance, flagged wafers ringed in red.", 6)
            pg.mouse.wheel(0, -2000)
            pg.goto(url + "/Trends"); pg.wait_for_selector("text=Trends and alerts", timeout=60000); pg.wait_for_timeout(3000)
            say("Trends: every scored wafer goes into a history. The tool watches each product and tester lot by lot.", 6)
            say("An alert fires when a defect type is clearly more common than over the 20 lots before.", 5)
            pg.mouse.wheel(0, 700); film(1.5)
            say("Here a simulated scratch problem on tester T3: the rate jumps and the alert fires on the first bad lot.", 7)
            pg.mouse.wheel(0, 600); film(1.0)
            say("It reads STDF, SEMI E142 and CSV, runs on a CPU on-site as a web API or a drop folder, and writes results back as E142.", 7)
            say("Defect calls are set for about 1% missed defects with no human reviewer; each product can choose its own level.", 6)
            ctx.close(); b.close()
    finally:
        app.terminate(); app.wait(10)
    lst = os.path.join(vid_dir, "frames.txt")
    with open(lst, "w") as f:
        for path, d in frames: f.write("file '%s'\nduration %.3f\n" % (os.path.basename(path), d))
        f.write("file '%s'\n" % os.path.basename(frames[-1][0]))   # ffmpeg concat: the last frame is listed twice
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-vf", "fps=30,format=yuv420p",
                    "-c:v", "libx264", "-crf", "26", "-preset", "medium", "-movflags", "+faststart", a.out], check=True, cwd=vid_dir)
    shutil.rmtree(vid_dir, ignore_errors=True); print("wrote", a.out, "%.0f s" % sum(d for _, d in frames))


if __name__ == "__main__":
    main()
