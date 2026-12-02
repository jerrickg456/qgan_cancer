"""Record each scene of the walkthrough from the live app with Playwright.

Run with the backend serving the built UI on http://127.0.0.1:8000:
    python record_scenes.py [scene_id ...]
Needs build/audio/durations.json (from make_voice.py). Writes build/video/<scene>.webm
and build/video/offsets.json (seconds of page-load lead-in to trim).
"""

import json
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
APP = "http://127.0.0.1:8000/"
SLIDES = (HERE / "slides.html").as_uri()
W, H = 1920, 1080

CURSOR_JS = """
(() => {
  localStorage.setItem('qdiff-theme', 'light');
  const add = () => {
    if (document.getElementById('__cursor')) return;
    const c = document.createElement('div');
    c.id = '__cursor';
    c.style.cssText = 'position:fixed;left:0;top:0;width:22px;height:22px;z-index:2147483647;pointer-events:none;transform:translate(-3px,-2px);transition:transform .05s;';
    c.innerHTML = '<svg width="22" height="22" viewBox="0 0 24 24"><path d="M3 2l7.5 19 2.6-7.6L21 10.8z" fill="#151935" stroke="#fff" stroke-width="1.6" stroke-linejoin="round"/></svg>';
    document.body.appendChild(c);
    window.addEventListener('mousemove', (e) => { c.style.left = e.clientX + 'px'; c.style.top = e.clientY + 'px'; }, true);
    window.addEventListener('mousedown', (e) => {
      const r = document.createElement('div');
      r.style.cssText = `position:fixed;left:${e.clientX - 18}px;top:${e.clientY - 18}px;width:36px;height:36px;border-radius:50%;border:3px solid #8b5cf6;z-index:2147483646;pointer-events:none;opacity:.9;transition:transform .5s ease,opacity .5s ease;`;
      document.body.appendChild(r);
      requestAnimationFrame(() => { r.style.transform = 'scale(1.9)'; r.style.opacity = '0'; });
      setTimeout(() => r.remove(), 600);
    }, true);
  };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', add); else add();
})();
"""


class Scene:
    def __init__(self, page, ready):
        self.page = page
        self.ready = ready
        self.mouse = (W / 2, H / 2)

    def at(self, t):
        """Block until t seconds after the scene became ready."""
        delay = self.ready + t - time.time()
        if delay > 0:
            time.sleep(delay)

    def move(self, locator, steps=10):
        try:
            locator.scroll_into_view_if_needed(timeout=3000)
            last = None
            for _ in range(20):  # wait until any smooth scroll has stopped
                y = self.page.evaluate("window.scrollY")
                if y == last:
                    break
                last = y
                time.sleep(0.08)
            box = locator.bounding_box(timeout=3000)
        except Exception as error:  # noqa: BLE001
            print("   move failed:", error)
            return False
        if not box:
            return False
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        self.page.mouse.move(x, y, steps=steps)
        self.mouse = (x, y)
        return True

    def click(self, locator, steps=10):
        if self.move(locator, steps):
            time.sleep(0.25)
            self.page.mouse.down()
            time.sleep(0.08)
            self.page.mouse.up()
            return True
        return False

    def scroll(self, y, smooth=True):
        self.page.evaluate(f"window.scrollTo({{top: {y}, behavior: '{'smooth' if smooth else 'instant'}'}})")

    def scroll_to(self, locator, offset=110):
        try:
            box = locator.bounding_box(timeout=3000)
            if box:
                current = self.page.evaluate("window.scrollY")
                self.scroll(max(0, current + box["y"] - offset))
        except Exception as error:  # noqa: BLE001
            print("   scroll_to failed:", error)


def btn(page, name, exact=False):
    return page.get_by_role("button", name=name, exact=exact).first


def radio(page, name):
    return page.get_by_role("radio", name=name, exact=True).first


# ---------------------------------------------------------------- scene actions

def s_overview(s, d):
    p = s.page
    s.at(1.5); s.move(p.get_by_text("Real images").first)
    s.at(6); s.move(p.get_by_text("Trained classifiers").first)
    s.at(9.5); s.scroll_to(p.get_by_text("End-to-end workflow").first)
    s.at(11); s.move(p.get_by_text("Train the classifier on real data").first)
    s.at(14); s.click(btn(p, "Jobs"))
    s.at(d - 2.2); s.click(btn(p, "Close jobs"))


def s_dataset(s, d):
    p = s.page
    s.at(2); s.move(p.get_by_text("Patients", exact=True).first)
    s.at(5.5); s.scroll_to(p.get_by_text("Patient-level splits").first)
    s.at(9.5); s.move(p.get_by_text("Composition").first)
    s.at(12.5); s.scroll_to(p.get_by_text("Sample browser").first)
    s.at(14.5); s.click(radio(p, "Malignant"))
    s.at(16.5); s.click(btn(p, "Shuffle"))


def s_quantum(s, d):
    p = s.page
    s.at(1.5); s.move(p.locator("svg[aria-label='Parameterized quantum circuit diagram']"))
    s.at(4); s.move(p.get_by_text("layer 1").first)
    s.at(9.5); s.click(radio(p, "Malignant"))
    s.at(11.5); s.click(btn(p, "Execute on simulator"))
    s.at(14.5); s.scroll_to(p.get_by_text("Measurements", exact=True).first)
    s.at(17.5); s.move(p.get_by_text("Bloch vectors").first)
    s.at(19.5); s.scroll_to(p.get_by_text("Conditioning vector").first, offset=300)


def s_generate(s, d):
    p = s.page
    s.at(1.5); s.move(p.locator("select").first)
    s.at(4); s.click(radio(p, "Malignant"))
    s.at(6.5); s.move(p.get_by_text("DDIM steps").first)
    s.at(9); s.click(p.get_by_role("button", name="Generate 8 malignant images"))
    s.at(15.5); s.move(p.locator(".img-tile").first)
    s.at(18.5); s.move(p.locator(".img-tile").nth(5))
    s.at(21.5); s.move(p.locator(".img-tile .tile-actions button").nth(10))


def s_gallery(s, d):
    p = s.page
    s.at(0.8); s.scroll_to(p.get_by_text("Build a synthetic training set").first)
    s.at(3); s.move(p.locator("input[type=range]").nth(1))
    s.at(7.5); s.scroll_to(p.get_by_text("Synthetic gallery").first)
    s.at(10); s.move(p.locator(".img-tile").nth(14))
    s.at(11.5); s.click(btn(p, "Label check"))
    s.at(15); s.move(p.locator(".img-tile").nth(3))


def s_training(s, d):
    p = s.page
    s.at(1.2); s.move(p.get_by_text("Diffusion model").first)
    s.at(4.5); s.move(p.get_by_text("GAN refiner").first)
    s.at(7); s.move(p.get_by_text("Classifier", exact=True).first)
    s.at(8.5); s.click(radio(p, "C4 +C"))
    s.at(11); s.scroll_to(p.get_by_text("Training curves").first)
    s.at(13); s.click(radio(p, "Classifier val acc"))
    s.at(14.5); s.scroll_to(p.get_by_text("Sample timeline").first)
    try:
        p.locator("select").last.select_option("diffusion_quantum")
    except Exception as error:  # noqa: BLE001
        print("   select failed:", error)
    slider = p.locator("input[type=range]").last
    s.at(15.5)
    try:
        s.move(slider)
        slider.focus()
        p.keyboard.press("Home")
        for _ in range(23):
            time.sleep(0.08)
            p.keyboard.press("ArrowRight")
            box = slider.bounding_box()
            value = p.evaluate("() => { const e = [...document.querySelectorAll('input[type=range]')].pop(); return e.value / e.max; }")
            p.mouse.move(box["x"] + box["width"] * value, box["y"] + box["height"] / 2, steps=3)
    except Exception as error:  # noqa: BLE001
        print("   slider failed:", error)


def s_classify(s, d):
    p = s.page
    s.at(1.2); s.click(radio(p, "Real BreakHis"))
    s.at(4.5); s.click(p.locator(".img-tile").nth(1))
    s.at(7); s.click(btn(p, "Classify", exact=True))
    s.at(10.5); s.move(p.get_by_text("Predicted class").first)
    s.at(11.5); s.click(btn(p, "Compare"))
    s.at(14.5); s.scroll_to(p.get_by_text("Regime comparison").first)
    s.at(16); s.move(p.get_by_text("Regime comparison").first)


def s_explain(s, d):
    p = s.page
    s.at(1); s.click(radio(p, "Real BreakHis"))
    s.at(3.5); s.click(p.locator(".img-tile").nth(2))
    s.at(5); s.click(btn(p, "Generate Grad-CAM"))
    s.at(11); s.move(p.get_by_text("Grad-CAM heatmap").first)
    s.at(13.5); s.move(p.get_by_text("Overlay").first)
    s.at(16); s.scroll_to(p.get_by_text("Plain-language explanation").first, offset=320)
    s.at(18); s.move(p.get_by_text("Plain-language explanation").first)


def s_results(s, d):
    p = s.page
    s.at(1.5); s.scroll_to(p.get_by_text("Generation ablations").first)
    s.at(4.5); s.move(p.get_by_text("Quantum diffusion + GAN", exact=True).first)
    s.at(14); s.move(p.get_by_text("GAN only", exact=True).first)
    s.at(18.5); s.move(p.locator("th", has_text="Memorization"))
    s.at(22); s.scroll_to(p.get_by_text("Classifier regimes").first)
    s.at(25); s.move(p.get_by_text("C4-filtered").first)
    s.at(28); s.scroll(s.page.evaluate("window.scrollY") + 650)
    s.at(d - 4); s.scroll(s.page.evaluate("document.body.scrollHeight"))


def s_outro(s, d):
    p = s.page
    s.at(1.2); s.click(p.locator(".theme-toggle"))
    s.at(5); s.move(p.get_by_text("Quantum-conditioned diffusion").first)
    s.at(9); s.scroll(500)
    s.at(13); s.scroll(0)


ACTIONS = {
    "04_overview": s_overview, "05_dataset": s_dataset, "06_quantum": s_quantum,
    "07_generate": s_generate, "08_gallery": s_gallery, "09_training": s_training,
    "10_classify": s_classify, "11_explain": s_explain, "12_results": s_results,
    "13_outro": s_outro,
}

READY_SELECTOR = {
    "": "text=End-to-end workflow", "dataset": "text=Sample browser", "quantum": "text=Run the circuit",
    "generate": "text=Synthetic gallery", "training": "text=Training curves", "classify": "text=Input image",
    "explain": "text=Explanation", "results": "text=Classifier regimes",
}


def record(scene, duration, browser, out_dir):
    context = browser.new_context(
        viewport={"width": W, "height": H}, record_video_dir=str(out_dir),
        record_video_size={"width": W, "height": H}, device_scale_factor=1,
    )
    context.add_init_script(CURSOR_JS)
    page = context.new_page()
    start = time.time()
    if scene["kind"] == "slide":
        page.goto(f"{SLIDES}?slide={scene['slide']}", wait_until="networkidle")
        page.wait_for_timeout(400)
    else:
        page.goto(APP + scene["page"], wait_until="load")
        page.wait_for_selector(READY_SELECTOR[scene["page"]], timeout=30000)
        page.wait_for_timeout(2200)  # let data, charts and entrance animations settle
        page.mouse.move(W * 0.62, H * 0.55)
    ready = time.time()
    s = Scene(page, ready)
    action = ACTIONS.get(scene["id"])
    if action:
        try:
            action(s, duration)
        except Exception as error:  # noqa: BLE001
            print(f"   action error in {scene['id']}: {error}")
    s.at(duration + 0.3)
    video = page.video
    context.close()
    target = out_dir / f"{scene['id']}.webm"
    target.unlink(missing_ok=True)
    Path(video.path()).rename(target)
    return round(ready - start, 3)


def main():
    script = json.loads((HERE / "script.json").read_text(encoding="utf-8"))
    durations = json.loads((BUILD / "audio" / "durations.json").read_text(encoding="utf-8"))
    out_dir = BUILD / "video"
    out_dir.mkdir(parents=True, exist_ok=True)
    offsets_path = out_dir / "offsets.json"
    offsets = json.loads(offsets_path.read_text()) if offsets_path.is_file() else {}
    only = set(sys.argv[1:])
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for scene in script["scenes"]:
            if only and scene["id"] not in only:
                continue
            duration = durations[scene["id"]]
            print(f"recording {scene['id']} ({duration:.1f}s)", flush=True)
            offsets[scene["id"]] = record(scene, duration, browser, out_dir)
            offsets_path.write_text(json.dumps(offsets, indent=2))
        browser.close()


if __name__ == "__main__":
    main()
