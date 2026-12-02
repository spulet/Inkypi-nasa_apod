# nasa_apod/nasa_apod.py
import html
import json
import io
import os
import struct
import random
import re
from datetime import date, datetime, timedelta
import requests
import logging
from urllib.parse import urlparse, parse_qs, urlencode, urlunparse
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
from plugins.base_plugin.base_plugin import BasePlugin

DEFAULT_SIZE = (800, 480)
MIN_IMAGE_SIDE = 640  # smaller than this should be a video thumbnail
# Wording that clearly refers to a video. Kept narrow on purpose: generic
# phrases like "watch the" or "time-lapse" also describe ordinary photos
# ("people gather to watch the Moon", "a time-lapse image of star trails").
VIDEO_HINTS = re.compile(
    r"\b(featured video|this video|the (?:featured |above |following )?video (?:shows|follows|was|captures|depicts)"
    r"|video shows|time-?lapse video|this (?:animation|movie)|animation shows|watch the video)\b",
    re.IGNORECASE,
)
logger = logging.getLogger(__name__)

API_URL = "https://science.nasa.gov/wp-json/wp/v2/apod-basic"

# Pixels hidden by a picture-frame mat on each edge of the display. The photo
# still fills the whole screen, but the caption is kept inside this visible
# area. Override per playlist instance with plugin settings topMargin /
# bottomMargin / leftMargin / rightMargin (the same names the Style section
# uses for other plugins), or set these to 0 for an unframed display.
SAFE_AREA = {"top": 20, "bottom": 8, "left": 63, "right": 35}

# Caption text size relative to the default banner (1.0 = original size).
CAPTION_SCALE = 0.85

# "fill" mode crops to the most interesting part of the picture (detail,
# colour, brightness) instead of always the centre. False = centre crop.
SMART_CROP = True
# Only move away from the centre when the chosen crop is at least this much
# more interesting, so balanced pictures stay centred.
SMART_CROP_MIN_GAIN = 1.10
# Only detail that stands out from the picture's background counts: the
# interest level this percentile of the picture reaches is treated as
# background and subtracted. Busy texture all over (lunar soil, rock fields)
# then cancels out and the picture stays centred. 0 = count everything.
SMART_CROP_BACKGROUND_PCT = 60
# Keep faces in frame: when a face is found, the crop puts it about a third
# of the way down the screen. Uses the small pico face finder (facefinder
# file next to this one, MIT licence) and numpy; skipped if either is missing.
SMART_CROP_FACES = True
FACE_MIN_SCORE = 20.0    # real faces score well above this; texture scores < 10
FACE_SCAN_SIZE = 180     # faces are looked for on a copy this many pixels across
FACE_POSITION = 0.38     # face centre this far down (or across) the screen

# Manual reframe (button B on the Inky Impression): cycles the picture on
# screen through these crop positions. "auto" is the smart crop. The choice is
# saved for that APOD date and used every time that picture is shown again
# (refreshes, video-day fallbacks, random picks).
REFRAME_ORDER = ["auto", "top", "centre", "bottom"]
_HERE = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(_HERE, "last_shown.json")       # picture on screen
CHOICES_FILE = os.path.join(_HERE, "crop_choices.json")   # {"YYYY-MM-DD": "top" or 0.42, ...}
PREVIEW_FILE = "last_shown_preview.jpg"   # picture on screen, for the web crop editor
# Random pictures (button D) and video-day replacements come from the whole
# APOD archive, which starts on this date. Set RANDOM_DAYS_BACK to a number of
# days (e.g. 365) to limit them to the recent past instead.
ARCHIVE_START = date(1995, 6, 16)
RANDOM_DAYS_BACK = None

FONT_CANDIDATES = [
    "DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "Arial.ttf",
]



# ---------- face finder ----------
# Runner for the pico "facefinder" cascade by Nenad Markus
# (https://github.com/nenadmarkus/pico, MIT licence, see LICENSE-pico).
_FACE_CASCADE = None


def _load_face_cascade():
    global _FACE_CASCADE
    if _FACE_CASCADE is None:
        import numpy as np
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "facefinder")
        with open(path, "rb") as f:
            b = f.read()
        pos = 8
        tdepth, ntrees = struct.unpack_from("<ii", b, pos)
        pos += 8
        n = 2 ** tdepth
        codes, luts, thresholds = [], [], []
        for _ in range(ntrees):
            c = np.zeros(4 * n, np.int32)
            c[4:] = np.frombuffer(b, np.int8, 4 * (n - 1), pos)
            pos += 4 * (n - 1)
            codes.append(c)
            luts.append(np.frombuffer(b, "<f4", n, pos))
            pos += 4 * n
            thresholds.append(struct.unpack_from("<f", b, pos)[0])
            pos += 4
        _FACE_CASCADE = (tdepth, np.array(codes), np.array(luts), np.array(thresholds))
    return _FACE_CASCADE


def find_faces(img, min_score=FACE_MIN_SCORE, scan=FACE_SCAN_SIZE):
    """Faces in a PIL image as (centre_x, centre_y, size) fractions of the
    picture. Only faces at least ~13% of the picture's short side count."""
    import numpy as np
    tdepth, codes, luts, thresholds = _load_face_cascade()
    n = 2 ** tdepth
    gray = img.convert("L")
    gray.thumbnail((scan, scan))
    px = np.asarray(gray, np.int32)
    H, W = px.shape
    flat = px.ravel()
    last = len(flat) - 1
    hits = []
    size = 24
    while size <= min(H, W):
        step = max(1, int(0.1 * size))
        half = size // 2
        rr, cc = np.meshgrid(np.arange(half + 1, H - half, step),
                             np.arange(half + 1, W - half, step), indexing="ij")
        r, c = rr.ravel() * 256, cc.ravel() * 256
        score = np.zeros(len(r), np.float32)
        for t in range(len(thresholds)):
            if not len(r):
                break
            idx = np.ones(len(r), np.int32)
            code = codes[t]
            for _ in range(tdepth):
                k = 4 * idx
                p1 = ((r + code[k] * size) >> 8) * W + ((c + code[k + 1] * size) >> 8)
                p2 = ((r + code[k + 2] * size) >> 8) * W + ((c + code[k + 3] * size) >> 8)
                idx = 2 * idx + (flat[np.clip(p1, 0, last)] <= flat[np.clip(p2, 0, last)])
            score += luts[t][idx - n]
            keep = score > thresholds[t]
            r, c, score = r[keep], c[keep], score[keep]
        for ri, ci, si in zip(r, c, score - thresholds[-1]):
            if si > 0:
                hits.append([ri / 256.0, ci / 256.0, size, float(si)])
        nxt = int(size * 1.2)
        size = nxt if nxt > size else size + 1
    # merge overlapping detections; a real face collects many strong hits
    hits.sort(key=lambda h: -h[3])
    groups = []
    for h in hits:
        for g in groups:
            if abs(h[0] - g[0]) < 0.5 * max(h[2], g[2]) and abs(h[1] - g[1]) < 0.5 * max(h[2], g[2]):
                g[4] += h[3]
                break
        else:
            groups.append(h + [h[3]])
    return [(g[1] / W, g[0] / H, g[2] / min(H, W)) for g in groups if g[4] >= min_score]


class NasaApod(BasePlugin):
    def __init__(self, config):
        super().__init__(config)

    # ---------- display sizing ----------
    def _get_display_size(self, device_config, inky_display=None):
        """Resolve target size: physical display > device config > default."""
        width = height = None

        # 1. Physical Inky display (inky exposes .resolution and/or .width/.height)
        if inky_display is not None:
            res = getattr(inky_display, "resolution", None)
            if res and len(res) == 2:
                width, height = res
            else:
                width = getattr(inky_display, "width", None)
                height = getattr(inky_display, "height", None)

        # 2. Device config (object with get_resolution(), or plain dict)
        if not (width and height) and device_config is not None:
            if hasattr(device_config, "get_resolution"):
                width, height = device_config.get_resolution()
            elif hasattr(device_config, "get"):
                width = device_config.get("width")
                height = device_config.get("height")

        # 3. Fallback
        if not (width and height):
            width, height = DEFAULT_SIZE

        width, height = int(width), int(height)

        # Honor vertical orientation if configured
        orientation = None
        if hasattr(device_config, "get_config"):
            orientation = device_config.get_config("orientation")
        elif hasattr(device_config, "get"):
            orientation = device_config.get("orientation")
        if orientation == "vertical" and width > height:
            width, height = height, width

        return width, height

    # ---------- post helpers ----------
    def _get_title(self, post):
        raw_title = post.get("title", "NASA APOD")
        if isinstance(raw_title, dict):
            title = raw_title.get("rendered", "NASA APOD")
        else:
            title = str(raw_title)
        # Decode every HTML entity (&amp; &#8211; &#039; ...), drop stray tags, tidy spaces
        title = html.unescape(title)
        title = re.sub(r"<[^>]+>", "", title)
        return " ".join(title.split()) or "NASA APOD"

    _STOP = {"the", "and", "with", "from", "over", "into", "that", "this", "after", "before", "near"}

    def _title_matches_link(self, post):
        """False when the feed's title shares no words with the post's web
        address (NASA's feed occasionally carries a stale title)."""
        slug = str(post.get("url", "")).rstrip("/").split("/")[-1].lower()
        if not slug.startswith("apod-"):
            return True                       # nothing to compare against
        words = [w for w in re.split(r"[^a-z0-9]+", self._get_title(post).lower())
                 if len(w) > 3 and w not in self._STOP]
        return not words or any(w in slug for w in words)

    def _fix_title(self, post):
        """Replace a stale feed title with the article page's real title
        (falls back to one built from the web address). Changes post in place."""
        if self._title_matches_link(post):
            return
        wrong = self._get_title(post)
        url = str(post.get("url", ""))
        fixed = None
        try:
            resp = requests.get(url, timeout=20, headers={"User-Agent": "InkyPi-nasa_apod"})
            resp.raise_for_status()
            m = re.search(r"<h1[^>]*>(.*?)</h1>", resp.text, re.S | re.I)
            if m:
                fixed = " ".join(html.unescape(re.sub(r"<[^>]+>", "", m.group(1))).split())
        except Exception as e:
            logger.warning("Could not read the article page for the title: %s", e)
        if not fixed:
            # apod-2026-december-1-asteroids-didymos-and-dimorphos-after-impact
            slug = url.rstrip("/").split("/")[-1]
            rest = re.sub(r"^apod-\d{4}-[a-z]+-\d{1,2}-", "", slug)
            small = {"a", "an", "and", "the", "of", "in", "on", "at", "to", "for", "over", "with", "from"}
            parts = rest.split("-")
            fixed = " ".join(w if (i and w in small) else w.capitalize() for i, w in enumerate(parts))
        if fixed:
            logger.warning("NASA's feed title %r doesn't match this post; using %r", wrong, fixed)
            post["title"] = fixed

    def _get_date_text(self, post):
        """Format the post date (YYYY-MM-DD) as e.g. 'Oct 15, 2026'."""
        raw = post.get("date")
        if not raw:
            return ""
        try:
            return datetime.strptime(str(raw)[:10], "%Y-%m-%d").strftime("%b %d, %Y").replace(" 0", " ")
        except ValueError:
            return str(raw)

    def _get_image_url(self, post):
        return post.get("hdurl") or post.get("url")

    def _static_image_reason(self, post):
        """Return None if the post is a usable static photo, else a short reason why not."""
        img_url = self._get_image_url(post)
        if not img_url:
            return "no image URL"

        media_type = post.get("media_type")
        if media_type and media_type != "image":
            return f"media_type is {media_type!r}"
        if not media_type and not img_url.lower().split("?")[0].endswith((".png", ".jpg", ".jpeg")):
            return "URL is not an image file"

        # Video days are sometimes mislabeled "image": look for video wording in the visible text
        text = re.sub(r"<[^>]+>", " ", post.get("explanation", "") or "")
        match = VIDEO_HINTS.search(text)
        if match:
            return f"explanation mentions video ({match.group(0)!r})"

        # Picture missing on NASA's site: the post points at a generic placeholder
        if "news-thumbnail" in img_url.lower():
            return "picture missing on NASA's site (placeholder image)"

        # Thumbnail-sized asset (dimensions are in the URL query, e.g. ?w=512&h=512)
        try:
            q = parse_qs(urlparse(img_url).query)
            w = int(q.get("w", ["0"])[0])
            h = int(q.get("h", ["0"])[0])
            if w > 0 and h > 0 and max(w, h) < MIN_IMAGE_SIDE:
                return f"thumbnail-sized image ({w}x{h})"
        except (ValueError, TypeError):
            pass

        return None

    def _is_static_image(self, post):
        return self._static_image_reason(post) is None

    def _sized_url(self, url, box):
        """NASA's image service honors w/h, so ask for a display-sized copy
        instead of the multi-megabyte original (avoids timeouts on slow devices)."""
        parts = urlparse(url)
        if "/dynamicimage/" not in parts.path:
            return None
        query = parse_qs(parts.query)
        query["w"] = [str(box)]
        query["h"] = [str(box)]
        query.setdefault("fit", ["clip"])
        return urlunparse(parts._replace(query=urlencode(query, doseq=True)))

    def _download_image(self, post, box=None):
        url = self._get_image_url(post)
        attempts = []
        if box:
            sized = self._sized_url(url, box)
            if sized:
                attempts.append(sized)
        attempts.append(url)  # original as a fallback

        last_error = None
        for attempt in attempts:
            try:
                resp = requests.get(attempt, timeout=(10, 60))
                resp.raise_for_status()
                return Image.open(io.BytesIO(resp.content)).convert("RGB")
            except Exception as e:
                last_error = e
                logger.warning("Image download failed (%s): %s", attempt, e)
        raise last_error

    # ---------- fetching ----------
    def _get_posts(self, params):
        response = requests.get(API_URL, params=params, timeout=15)
        response.raise_for_status()
        posts = response.json()
        if not isinstance(posts, list):
            raise RuntimeError("Invalid data array returned from the NASA WordPress API.")
        return posts

    @staticmethod
    def _post_date(post):
        try:
            return datetime.strptime(str(post.get("date"))[:10], "%Y-%m-%d").date()
        except (TypeError, ValueError):
            return None

    def _random_candidates(self, attempts=6):
        """Static-image posts from a random spot in the archive, shuffled.

        Asks the feed for a 10-day window around a random date (WordPress
        `after`/`before`). If the feed ignores those, falls back to a random
        page of older posts. Old windows where every picture is too small or
        missing are skipped and another date is tried. Returns [] if nothing
        usable is found."""
        today = date.today()
        oldest = today - timedelta(days=RANDOM_DAYS_BACK) if RANDOM_DAYS_BACK else ARCHIVE_START
        span = max(1, (today - oldest).days)
        in_range = lambda p: (self._post_date(p) is not None and oldest <= self._post_date(p) < today)
        for _ in range(attempts):
            target = today - timedelta(days=random.randint(1, span))
            try:
                posts = self._get_posts({"per_page": 10,
                                         "after": f"{target - timedelta(days=10)}T00:00:00",
                                         "before": f"{target + timedelta(days=1)}T00:00:00"})
            except Exception as e:
                logger.warning("Random APOD lookup around %s failed: %s", target, e)
                continue
            honored = posts and all(self._post_date(p) and self._post_date(p) <= target for p in posts)
            if not honored:
                # Feed ignored the date range: page back through older posts instead
                page = random.randint(2, max(2, span // 10))
                try:
                    posts = self._get_posts({"per_page": 10, "page": page})
                except Exception as e:
                    logger.warning("Random APOD page %d failed: %s", page, e)
                    continue
            usable = [p for p in posts if in_range(p) and self._is_static_image(p)]
            if usable:
                random.shuffle(usable)
                logger.info("Random APOD: %d candidate(s) from around %s",
                            len(usable), self._get_date_text(usable[0]))
                return usable
            logger.info("Random APOD: nothing usable around %s, trying another date", target)
        return []

    # kept for anything still calling the old name
    _random_past_year_candidates = _random_candidates

    # ---------- main entry ----------
    def generate_image(self, settings, device_config, inky_display=None):
        settings = settings or {}
        width, height = self._get_display_size(device_config, inky_display)

        try:
            candidates = []
            reframe = False
            self._last_crop = None
            state = self._load_json(STATE_FILE)
            choices = self._load_json(CHOICES_FILE)
            # settings["reframe"]: redraw the picture on screen at its next crop
            # position (button B). Falls back to normal if nothing is saved.
            if str(settings.get("reframe", "")).lower() in ("true", "1", "yes", "on") and state.get("post"):
                candidates = [state["post"]]
                reframe = True
            # settings["crop_pos"]: a crop chosen in the web page's crop editor for
            # the picture on screen (crop_date). Applied once per crop_nonce, so
            # a copy left in saved settings never overrides a later change.
            web_crop = None
            if (not candidates and settings.get("crop_pos") not in (None, "")
                    and state.get("post") and str(settings.get("crop_date", "")) == str(state["post"].get("date", ""))[:10]
                    and str(settings.get("crop_nonce", "")) != str(choices.get("_nonce", ""))):
                web_crop = str(settings["crop_pos"])
                candidates = [state["post"]]
            # settings["random_last_year"] (name kept for the buttons): show a
            # random picture from the archive (the Inky Impression's button D).
            # Falls back to the normal behaviour if the archive can't be reached.
            if not candidates and str(settings.get("random_last_year", "")).lower() in ("true", "1", "yes", "on"):
                candidates = self._random_candidates()
                if not candidates:
                    logger.warning("No random APOD found; showing the latest instead.")

            if not candidates:
                # Request a batch of recent posts so we have previous days to fall back on
                posts = self._get_posts({"per_page": 30})
                if not posts:
                    raise RuntimeError("Invalid data array returned from the NASA WordPress API.")

                # Today's post first; if it isn't usable (a video day), show a
                # random picture from the archive, with recent days as a backup
                reason = self._static_image_reason(posts[0])
                previous = [p for p in posts[1:] if self._is_static_image(p)]
                random.shuffle(previous)
                if reason:
                    logger.warning("Latest post %r (%s) skipped: %s; picking a random APOD instead",
                                   self._get_title(posts[0]), self._get_date_text(posts[0]), reason)
                    candidates = self._random_candidates() + previous
                else:
                    candidates = [posts[0]] + previous

            # Ask NASA's image service for roughly 2x the display size, not the full original
            box = max(1000, 2 * max(width, height))

            chosen_post, raw_img = None, None
            for post in candidates:
                label = f"{self._get_title(post)!r} ({self._get_date_text(post)})"
                try:
                    img = self._download_image(post, box)
                except Exception as e:
                    logger.warning("Skipping %s: download failed: %s", label, e)
                    continue
                if max(img.size) < MIN_IMAGE_SIDE:
                    logger.warning("Skipping %s: image is only %dx%d", label, img.size[0], img.size[1])
                    continue
                raw_img, chosen_post = img, post
                logger.info("Using %s", label)
                break

            if raw_img is None:
                return self._create_error_fallback(
                    "No static APOD photograph available right now.", width, height)

            self._fix_title(chosen_post)
            title = self._get_title(chosen_post)
            key = str(chosen_post.get("date", ""))[:10]
            position = choices.get(key, "auto")
            if reframe:
                order = REFRAME_ORDER
                position = order[(order.index(position) + 1) % len(order)] if position in order else "top"
                if position == "auto":
                    choices.pop(key, None)
                else:
                    choices[key] = position
                self._save_json(CHOICES_FILE, choices)
                logger.info("Reframe: %r (%s) now at %s", title, key, position)
            elif web_crop is not None:
                choices["_nonce"] = str(settings.get("crop_nonce", ""))
                if web_crop == "auto":
                    choices.pop(key, None)
                    position = "auto"
                else:
                    try:
                        position = round(min(1.0, max(0.0, float(web_crop))), 4)
                    except ValueError:
                        position = "auto"
                    if position != "auto":
                        choices[key] = position
                self._save_json(CHOICES_FILE, choices)
                logger.info("Crop set in the web page for %r (%s): %s", title, key, position)
            elif position != "auto":
                logger.info("Using your saved crop for %s: %s", key, position)

            # settings["fit_mode"]: "fill" (crop to cover, default) or "fit" (letterbox, no crop)
            fit_mode = settings.get("fit_mode", "fill")
            if fit_mode == "fit":
                processed_img = self._fit_image_letterbox(raw_img, width, height)
            else:
                processed_img = self._fit_image(raw_img, width, height, position)

            final = self._overlay_text(processed_img, title, self._get_date_text(chosen_post),
                                       self._safe_area(settings))

            keep = ("date", "title", "url", "hdurl", "media_type", "explanation", "alt")
            state = {"post": {k: chosen_post[k] for k in keep if k in chosen_post},
                     "position": position, "crop": getattr(self, "_last_crop", None),
                     "caption": round(getattr(self, "_caption_frac", 0.088), 4),
                     "safe": self._safe_area(settings), "display": [width, height]}
            self._save_preview(raw_img)
            self._save_json(STATE_FILE, state)
            if web_crop is not None:
                self._update_playlist_images(final, device_config)
            return final

        except Exception as e:
            raise RuntimeError(f"NASA WordPress REST API processing error: {str(e)}")

    # ---------- web crop editor ----------
    def generate_settings_template(self):
        params = super().generate_settings_template()
        state = self._load_json(STATE_FILE)
        post = state.get("post")
        crop = state.get("crop") or {}
        preview = os.path.join(_HERE, PREVIEW_FILE)
        if post and crop.get("axis") and os.path.exists(preview):
            pos = state.get("position", "auto")
            params["apod_crop"] = {
                "date": str(post.get("date", ""))[:10],
                "title": self._get_title(post),
                "date_text": self._get_date_text(post),
                "preview": PREVIEW_FILE,
                "version": int(os.path.getmtime(preview)),
                "axis": crop["axis"],
                "view": crop.get("view", 1.0),
                "pos": crop.get("pos", 0.5),
                "mode": "auto" if pos == "auto" else ("custom" if isinstance(pos, (int, float)) else pos),
                "caption": state.get("caption", 0.088),
            }
        else:
            params["apod_crop"] = None
        return params

    def _save_preview(self, img):
        try:
            pic = img.convert("RGB")
            pic.thumbnail((900, 900))
            tmp = os.path.join(_HERE, PREVIEW_FILE + ".tmp")
            pic.save(tmp, "JPEG", quality=85)
            os.replace(tmp, os.path.join(_HERE, PREVIEW_FILE))
        except Exception as e:
            logger.warning("Could not save the crop editor preview: %s", e)

    @staticmethod
    def _update_playlist_images(image, device_config):
        """Store the re-cropped picture as the APOD's saved playlist image, so
        the playlist shows it when it cycles back before the next download."""
        try:
            for playlist in device_config.get_playlist_manager().playlists:
                for inst in playlist.plugins or []:
                    if inst.plugin_id == "nasa_apod":
                        path = os.path.join(device_config.plugin_image_dir, inst.get_image_path())
                        if os.path.exists(path):
                            image.save(path)
        except Exception as e:
            logger.warning("Could not update the playlist's saved picture: %s", e)

    # ---------- remembered picture and crop choices ----------
    @staticmethod
    def _load_json(path):
        try:
            with open(path) as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    @staticmethod
    def _save_json(path, data):
        try:
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(data, f, indent=1, sort_keys=True)
            os.replace(tmp, path)
        except Exception as e:
            logger.warning("Could not save %s: %s", os.path.basename(path), e)

    # ---------- image fitting ----------
    def _fit_image(self, img, target_w, target_h, position="auto"):
        """Scale to cover the display, then crop: to the picture's focal point
        when SMART_CROP is on, else to the centre. position "top", "centre" or
        "bottom" (left / centre / right for wide pictures) overrides that."""
        img_w, img_h = img.size
        ratio = max(target_w / img_w, target_h / img_h)
        new_w = max(target_w, int(round(img_w * ratio)))
        new_h = max(target_h, int(round(img_h * ratio)))
        left = (new_w - target_w) // 2
        top = (new_h - target_h) // 2
        if isinstance(position, (int, float)) and not isinstance(position, bool):
            # exact spot from the web crop editor: 0 = top/left, 1 = bottom/right
            if new_h > target_h:
                top = int(round(position * (new_h - target_h)))
            else:
                left = int(round(position * (new_w - target_w)))
        elif position in ("top", "bottom"):
            if new_h > target_h:
                top = 0 if position == "top" else new_h - target_h
            else:
                left = 0 if position == "top" else new_w - target_w
        elif position == "centre":
            pass
        elif SMART_CROP and (new_w > target_w or new_h > target_h):
            try:
                left, top = self._focus_crop(img, new_w, new_h, target_w, target_h)
            except Exception as e:
                logger.warning("Smart crop failed, using centre crop: %s", e)
        # remembered for the web crop editor: where the screen sits in the picture
        if new_h > target_h:
            self._last_crop = {"axis": "y", "view": target_h / new_h, "pos": top / (new_h - target_h)}
        elif new_w > target_w:
            self._last_crop = {"axis": "x", "view": target_w / new_w, "pos": left / (new_w - target_w)}
        else:
            self._last_crop = {"axis": None, "view": 1.0, "pos": 0.5}
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        return img.crop((left, top, left + target_w, top + target_h))

    @staticmethod
    def _interest_map(img):
        """Small greyscale map of where the picture is 'interesting': fine
        detail (edges), saturated colour and brightness, blurred so that a
        nebula or galaxy outweighs scattered single stars."""
        small = img.convert("RGB")
        small.thumbnail((160, 160))
        gray = small.convert("L")
        _h, sat, val = small.convert("HSV").split()
        edges = gray.filter(ImageFilter.FIND_EDGES).point(lambda v: int(v * 0.45))
        colour = ImageChops.multiply(sat, val).point(lambda v: int(v * 0.35))
        bright = val.point(lambda v: int(v * 0.20))
        interest = ImageChops.add(ImageChops.add(edges, colour), bright)
        return interest.filter(ImageFilter.GaussianBlur(3))

    @staticmethod
    def _standout(interest, pct):
        """Interest map minus its background level (the value `pct` percent
        of pixels are at or below), so only detail that stands out counts."""
        if not pct:
            return interest
        hist = interest.histogram()
        cut, seen = 0, 0
        need = sum(hist) * pct / 100.0
        for level, count in enumerate(hist):
            seen += count
            if seen >= need:
                cut = level
                break
        return interest.point(lambda v: max(0, v - cut))

    def _focus_crop(self, img, new_w, new_h, target_w, target_h):
        """(left, top) of the crop window, in resized-image pixels, that holds
        the most interest. Only one axis has room to move."""
        interest = self._interest_map(img)
        sw, sh = interest.size
        vertical = new_h > target_h
        centred = ((new_w - target_w) // 2, (new_h - target_h) // 2)

        def line_profile(m):
            px = m.load()
            if vertical:
                return [sum(px[x, y] for x in range(sw)) for y in range(sh)]
            return [sum(px[x, y] for y in range(sh)) for x in range(sw)]

        if SMART_CROP_FACES:
            try:
                faces = find_faces(img)
            except Exception as e:          # numpy or the cascade file missing
                logger.warning("Face finder unavailable: %s", e)
                faces = []
            if faces:
                lo = min((fy if vertical else fx) - sz / 2 for fx, fy, sz in faces)
                hi = max((fy if vertical else fx) + sz / 2 for fx, fy, sz in faces)
                full, win = (new_h, target_h) if vertical else (new_w, target_w)
                mid = (lo + hi) / 2 * full
                start = mid - FACE_POSITION * win if vertical else mid - win / 2
                # all faces in view if they fit, even off the preferred spot
                start = min(start, lo * full - 0.05 * win)
                start = max(start, hi * full + 0.05 * win - win)
                start = int(max(0, min(full - win, start)))
                logger.info("Smart crop: %d face(s) found, framed at %d%%",
                            len(faces), round(100 * start / max(1, full - win)))
                return (centred[0], start) if vertical else (start, centred[1])

        profile = line_profile(interest)
        if vertical:
            length = max(1, round(sh * target_h / new_h))
            slack_px = new_h - target_h
        else:
            length = max(1, round(sw * target_w / new_w))
            slack_px = new_w - target_w
        n = len(profile)
        if length >= n:
            return centred

        # Weight positions inside the window: the caption band covers the
        # bottom ~12% of the screen, so a subject there counts for less.
        weights = [1.0] * length
        if vertical:
            for i in range(int(length * 0.88), length):
                weights[i] = 0.4

        def score(prof, off):
            return sum(prof[off + i] * weights[i] for i in range(length))

        centre = (n - length) // 2
        best_off, best = centre, score(profile, centre)
        for off in range(0, n - length + 1):
            sc = score(profile, off)
            if sc > best:
                best_off, best = off, sc
        if best < score(profile, centre) * SMART_CROP_MIN_GAIN:
            return centred           # not clearly better: keep it centred

        # Option 1: the move must also pay off when only detail that stands
        # out from the background counts. If the gain came from texture that
        # covers the whole picture (lunar soil, rock fields), stay centred.
        if SMART_CROP_BACKGROUND_PCT:
            standout = line_profile(self._standout(interest, SMART_CROP_BACKGROUND_PCT))
            if score(standout, best_off) < score(standout, centre) * SMART_CROP_MIN_GAIN:
                logger.info("Smart crop: kept centred (no subject stands out from the background)")
                return centred

        shift = round(best_off / max(1, n - length) * slack_px)
        shift = max(0, min(slack_px, shift))
        logger.info("Smart crop: shifted %s to %d%% (centre is 50%%)",
                    "down" if vertical else "right", round(100 * shift / max(1, slack_px)))
        if vertical:
            return centred[0], shift
        return shift, centred[1]

    def _fit_image_letterbox(self, img, target_w, target_h):
        """Scale to fit entirely inside the display, padding with black."""
        img_w, img_h = img.size
        ratio = min(target_w / img_w, target_h / img_h)
        new_w = max(1, int(round(img_w * ratio)))
        new_h = max(1, int(round(img_h * ratio)))
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (target_w, target_h), (0, 0, 0))
        canvas.paste(img, ((target_w - new_w) // 2, (target_h - new_h) // 2))
        return canvas

    # ---------- text ----------
    def _load_font(self, size):
        for name in FONT_CANDIDATES:
            try:
                return ImageFont.truetype(name, size)
            except (IOError, OSError):
                continue
        try:
            return ImageFont.load_default(size=size)  # Pillow >= 10.1
        except TypeError:
            return ImageFont.load_default()

    @staticmethod
    def _safe_area(settings):
        """Visible area insets: plugin margin settings if given, else SAFE_AREA."""
        out = dict(SAFE_AREA)
        for edge in out:
            raw = (settings or {}).get(f"{edge}Margin")
            if raw not in (None, ""):
                try:
                    out[edge] = max(0, int(float(raw)))
                except (TypeError, ValueError):
                    pass
        return out

    def _overlay_text(self, img, text, date_text="", safe=None):
        """Draw a semi-transparent banner (title + date) that scales with the display.

        The banner runs to the bottom edge, but the text sits inside the
        visible area given by `safe` (pixels hidden by a frame on each edge)."""
        safe = safe or {"top": 0, "bottom": 0, "left": 0, "right": 0}
        w, h = img.size
        visible_h = max(1, h - safe["top"] - safe["bottom"])
        band_h = max(20, int(visible_h * 0.09 * CAPTION_SCALE))   # visible part of the banner
        font_size = max(10, int(band_h * 0.5))
        pad = max(6, int(w * 0.02))
        font = self._load_font(font_size)
        band_top = h - safe["bottom"] - band_h
        self._caption_frac = (h - band_top) / h    # for the web crop editor's marker

        base = img.convert("RGBA")
        overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        odraw.rectangle([(0, band_top), (w, h)], fill=(0, 0, 0, 180))
        base = Image.alpha_composite(base, overlay)

        draw = ImageDraw.Draw(base)
        max_text_w = w - safe["left"] - safe["right"] - 2 * pad
        suffix = f" - {date_text}" if date_text else ""

        # Truncate only the title so the date always stays visible
        if draw.textlength(text + suffix, font=font) > max_text_w:
            while text and draw.textlength(text + "..." + suffix, font=font) > max_text_w:
                text = text[:-1]
            text = text.rstrip() + "..."
        full_text = text + suffix

        text_h = font.getbbox("Ag")[3] if hasattr(font, "getbbox") else font_size
        y = band_top + (band_h - text_h) // 2
        draw.text((safe["left"] + pad, y), full_text, fill=(255, 255, 255), font=font)
        return base.convert("RGB")

    def _create_error_fallback(self, message, width, height):
        img = Image.new("RGB", (width, height), color=(20, 20, 30))
        draw = ImageDraw.Draw(img)
        font = self._load_font(max(12, int(height * 0.04)))
        draw.text((SAFE_AREA["left"] + int(width * 0.03), height // 2), message, fill=(255, 255, 255), font=font)
        return img
