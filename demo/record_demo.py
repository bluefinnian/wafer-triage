"""Record the walk-through of the app and the pictures for the README, with no one at the keyboard.

Starts the Streamlit app, drives it with Playwright (Chromium) and films the browser window (JPEG frames, joined by
ffmpeg), with a caption bar and a pointer: the demo batch, the reviewer workspace on the demo STDF lots, Trends and
Process causes. Writes to demo/:
  wafer_triage_demo.mp4   the whole walk-through
  preview.gif             a short cut of it, which GitHub plays inside the README (it does not play a repo's .mp4 there)
  screenshot.png          the results of the demo batch
Needs: pip install playwright streamlit; a Chromium (playwright install chromium, or --chrome PATH); ffmpeg.
Usage: python demo/record_demo.py [--chrome /path/to/chrome] [--port 8599] [--out FOLDER]"""
import argparse, os, shutil, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser(); ap.add_argument("--chrome", default=None); ap.add_argument("--port", type=int, default=8599)
ap.add_argument("--out", default=HERE); a = ap.parse_args()
W, H, SCALE = 1440, 900, 4 / 3
OVERLAY_JS = """() => {
  const add = (id, css) => { const d = document.createElement('div'); d.id = id; d.style.cssText = css; document.body.appendChild(d); return d; };
  add('demo-caption', 'position:fixed;left:0;right:0;bottom:0;z-index:999999;padding:15px 28px 16px;background:#10222e;color:#fff;' +
    'font:500 19px/1.4 "IBM Plex Sans",system-ui,sans-serif;text-align:center;text-wrap:balance;pointer-events:none');
  add('demo-pointer', 'position:fixed;left:760px;top:520px;z-index:999998;width:22px;height:22px;margin:-11px 0 0 -11px;border-radius:50%;' +
    'background:rgba(16,34,46,.28);border:2px solid #10222e;box-sizing:border-box;pointer-events:none;transition:left .6s ease,top .6s ease,transform .15s'); }"""


def wait_up(url, secs=60):
    for _ in range(secs):
        try: urllib.request.urlopen(url, timeout=2); return
        except Exception: time.sleep(1)
    raise RuntimeError("app did not start at " + url)


class Film:
    """Frames of the page, each on screen until the next one was taken. Frames shot while `cut` is on go into the GIF too."""
    def __init__(self, pg, folder): self.pg, self.dir, self.frames, self.cut, self.speed = pg, folder, [], False, 1

    def run(self, secs, fps=10):
        end = time.time() + secs
        while True:
            t0 = time.time(); f = "%05d.jpg" % len(self.frames)
            self.pg.screenshot(path=os.path.join(self.dir, f), type="jpeg", quality=88)
            time.sleep(max(0, min(t0 + 1 / fps, end) - time.time())); self.frames.append((f, (time.time() - t0) / self.speed, self.cut))
            if time.time() >= end: return

    def say(self, text, secs):
        self.pg.evaluate("t => { document.getElementById('demo-caption').textContent = t }", text); self.run(secs)

    def click(self, target, secs=0.6):
        """Glide the pointer to the element, press it, and film what happens."""
        target.scroll_into_view_if_needed(); b = target.bounding_box(); x, y = b["x"] + b["width"] / 2, b["y"] + b["height"] / 2
        move = "([x, y, s]) => { const p = document.getElementById('demo-pointer').style; p.left = x + 'px'; p.top = y + 'px'; p.transform = 'scale(' + s + ')' }"
        self.pg.evaluate(move, [x, y, 1]); self.run(0.8); self.pg.evaluate(move, [x, y, 0.7]); target.click(); self.run(0.2)
        self.pg.evaluate(move, [x, y, 1]); self.run(secs)

    def scroll(self, px, secs=1.2):
        self.pg.evaluate("px => document.querySelector('[data-testid=stMain]').scrollBy({top: px, behavior: 'smooth'})", px); self.run(secs)

    def show(self, target, secs=1.2):
        """Scroll until the element is near the top of the page."""
        self.scroll(target.bounding_box()["y"] - 80, secs)

    def until(self, target, secs=120):
        """Film until the element is on the page and the app has finished running."""
        end = time.time() + secs; busy = self.pg.locator("[data-testid=stStatusWidget]")
        self.speed = 4   # waiting is played at four times the speed; the caption of the long wait says so
        while time.time() < end:
            self.run(0.3)
            if target.count() and not busy.count(): self.speed = 1; return
        raise RuntimeError("the app did not get there: %s" % target)

    def join(self, frames, args, out):
        lst = os.path.join(self.dir, "frames.txt")
        with open(lst, "w") as f:
            for name, d, _ in frames: f.write("file '%s'\nduration %.3f\n" % (name, d))
            f.write("file '%s'\n" % frames[-1][0])   # ffmpeg concat: the last frame is listed twice
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst] + args + [out], check=True)
        print("wrote", out, "%.0f s, %.1f MB" % (sum(d for _, d, _ in frames), os.path.getsize(out) / 1e6))


def walk(pg, film, url):
    menu = lambda name: pg.get_by_role("link", name=name)
    button = lambda name: pg.get_by_role("button", name=name)
    tab = lambda name: pg.get_by_role("tab", name=name)
    text = lambda t: pg.get_by_text(t).first
    pg.goto(url); pg.get_by_text("Scratch", exact=True).first.wait_for(timeout=60000); pg.wait_for_timeout(1500); pg.evaluate(OVERLAY_JS)
    film.say("Wafer triage finds defect patterns in wafer test maps. These are the eight patterns it knows.", 5)
    film.cut = True
    film.say("Give it a batch: here, 200 wafers from production lots the model never saw in training.", 2)
    film.click(button("Use the demo batch")); film.say("Scoring 200 wafers (sped up 4x).", 0); film.until(text("What was found")); film.run(1)
    film.say("Every wafer gets a call, with the most likely defects first.", 3.5)
    film.cut = False; film.scroll(620); film.say("Below: how often each pattern was found, and a table of every wafer.", 4.5)

    film.say("Reviewer workspace: load three lots of STDF tester files, 75 wafers.", 0); film.click(menu("Reviewer workspace")); film.until(button("Load the demo lots with bin codes"))
    film.run(2)
    film.click(button("Load the demo lots with bin codes")); film.until(text("Model call"))
    film.say("Only the flagged wafers are queued.", 2.5); film.cut = True; film.show(tab("Review queue"))
    film.say("For each one: the call, the reasons in plain words, and the most similar confirmed wafers.", 5); film.cut = False
    film.click(pg.get_by_text("Bins", exact=True).first, 1.5); film.show(tab("Review queue"))
    film.say("Bin view colours the failing dies by tester bin and says which bin makes up the pattern. (Demo bins are simulated.)", 6)
    tab("Review queue").click()   # move the focus off the radio buttons, so that keys reach the page
    film.say("Agree? Press A: the review is logged and the next flagged wafer opens.", 2.5); pg.keyboard.press("a"); film.run(3)
    film.show(tab("Review queue"), 0.6); film.click(tab("Lot view"), 1.5)
    film.say("Lot view shows a whole lot at a glance, with flagged wafers ringed in red.", 5)

    film.say("Trends watches every product and tester, lot by lot.", 0); film.click(menu("Trends and alerts")); film.until(text("Alert settings"))
    film.run(3); film.cut = True; film.show(text("Defect rate per lot"))
    film.say("Here a simulated scratch problem on tester T3 raised an alert (red triangles).", 5); film.cut = False

    film.say("Process causes lists the process steps to check first for each defect shape.", 0); film.click(menu("Process causes"))
    film.until(text("How it works, and how well it works")); film.run(4); film.show(text("2. Which tool do the affected wafers have in common?"))
    film.cut = True; film.say("With route history, it names the tool the affected lots share. (Demo routes are simulated.)", 6); film.cut = False
    film.say("It runs in your browser, or on site from STDF, SEMI E142 or CSV files, with no GPU.", 5)


def main():
    from playwright.sync_api import sync_playwright
    url = f"http://localhost:{a.port}"; frames = os.path.join(a.out, "_frames"); shutil.rmtree(frames, ignore_errors=True); os.makedirs(frames)
    app = subprocess.Popen([sys.executable, "-m", "streamlit", "run", os.path.join(ROOT, "app", "streamlit_app.py"), "--server.headless", "true",
                            "--server.port", str(a.port), "--browser.gatherUsageStats", "false", "--client.toolbarMode", "viewer"],
                           cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_up(url + "/_stcore/health")
        with sync_playwright() as p:
            b = p.chromium.launch(executable_path=a.chrome) if a.chrome else p.chromium.launch()
            pg = b.new_context(viewport={"width": W, "height": H}, device_scale_factor=2, color_scheme="light").new_page()   # the README picture
            pg.goto(url); pg.get_by_role("button", name="Use the demo batch").click(timeout=60000)
            pg.get_by_text("What was found").wait_for(timeout=120000); pg.wait_for_timeout(2500)
            pg.screenshot(path=os.path.join(a.out, "screenshot.png")); pg.close()
            pg = b.new_context(viewport={"width": W, "height": H}, device_scale_factor=SCALE, color_scheme="light").new_page()
            film = Film(pg, frames); walk(pg, film, url); b.close()
    finally:
        app.terminate(); app.wait(10)
    film.join(film.frames, ["-vf", "fps=30,format=yuv420p", "-c:v", "libx264", "-crf", "24", "-preset", "medium", "-movflags", "+faststart"],
              os.path.join(a.out, "wafer_triage_demo.mp4"))
    film.join([f for f in film.frames if f[2]], ["-vf", "fps=8,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=192[p];"
              "[b][p]paletteuse=dither=none:diff_mode=rectangle"], os.path.join(a.out, "preview.gif"))
    shutil.rmtree(frames, ignore_errors=True)


if __name__ == "__main__":
    main()
