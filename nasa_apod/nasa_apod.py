# nasa_apod/nasa_apod.py
import html
import io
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
RANDOM_DAYS_BACK = 365   # "random from the past year"

FONT_CANDIDATES = [
    "DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "Arial.ttf",
]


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

    def _random_past_year_candidates(self):
        """Static-image posts from a random spot in the past year, shuffled.

        Asks the feed for a 10-day window around a random date (WordPress
        `after`/`before`). If the feed ignores those, falls back to a random
        page of older posts. Returns [] if nothing usable is found."""
        today = date.today()
        oldest = today - timedelta(days=RANDOM_DAYS_BACK)
        in_range = lambda p: (self._post_date(p) is not None and oldest <= self._post_date(p) < today)
        for _ in range(3):
            target = today - timedelta(days=random.randint(1, RANDOM_DAYS_BACK))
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
                page = random.randint(2, max(2, RANDOM_DAYS_BACK // 10))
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
        return []

    # ---------- main entry ----------
    def generate_image(self, settings, device_config, inky_display=None):
        settings = settings or {}
        width, height = self._get_display_size(device_config, inky_display)

        try:
            candidates = []
            # settings["random_last_year"]: show a random picture from the past
            # year (used by the Inky Impression's button D). Falls back to the
            # normal behaviour if the archive can't be reached.
            if str(settings.get("random_last_year", "")).lower() in ("true", "1", "yes", "on"):
                candidates = self._random_past_year_candidates()
                if not candidates:
                    logger.warning("No random past-year APOD found; showing the latest instead.")

            if not candidates:
                # Request a batch of recent posts so we have previous days to fall back on
                posts = self._get_posts({"per_page": 30})
                if not posts:
                    raise RuntimeError("Invalid data array returned from the NASA WordPress API.")

                # Today's post first; if it isn't usable, fall back to random previous days
                reason = self._static_image_reason(posts[0])
                if reason:
                    logger.warning("Latest post %r (%s) skipped: %s",
                                   self._get_title(posts[0]), self._get_date_text(posts[0]), reason)
                previous = [p for p in posts[1:] if self._is_static_image(p)]
                random.shuffle(previous)
                candidates = previous if reason else [posts[0]] + previous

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

            title = self._get_title(chosen_post)

            # settings["fit_mode"]: "fill" (crop to cover, default) or "fit" (letterbox, no crop)
            fit_mode = settings.get("fit_mode", "fill")
            if fit_mode == "fit":
                processed_img = self._fit_image_letterbox(raw_img, width, height)
            else:
                processed_img = self._fit_image(raw_img, width, height)

            return self._overlay_text(processed_img, title, self._get_date_text(chosen_post),
                                      self._safe_area(settings))

        except Exception as e:
            raise RuntimeError(f"NASA WordPress REST API processing error: {str(e)}")

    # ---------- image fitting ----------
    def _fit_image(self, img, target_w, target_h):
        """Scale to cover the display, then crop: to the picture's focal point
        when SMART_CROP is on, else to the centre."""
        img_w, img_h = img.size
        ratio = max(target_w / img_w, target_h / img_h)
        new_w = max(target_w, int(round(img_w * ratio)))
        new_h = max(target_h, int(round(img_h * ratio)))
        left = (new_w - target_w) // 2
        top = (new_h - target_h) // 2
        if SMART_CROP and (new_w > target_w or new_h > target_h):
            try:
                left, top = self._focus_crop(img, new_w, new_h, target_w, target_h)
            except Exception as e:
                logger.warning("Smart crop failed, using centre crop: %s", e)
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

    def _focus_crop(self, img, new_w, new_h, target_w, target_h):
        """(left, top) of the crop window, in resized-image pixels, that holds
        the most interest. Only one axis has room to move."""
        interest = self._interest_map(img)
        sw, sh = interest.size
        px = interest.load()
        vertical = new_h > target_h
        if vertical:
            profile = [sum(px[x, y] for x in range(sw)) for y in range(sh)]
            length = max(1, round(sh * target_h / new_h))
            slack_px = new_h - target_h
        else:
            profile = [sum(px[x, y] for y in range(sh)) for x in range(sw)]
            length = max(1, round(sw * target_w / new_w))
            slack_px = new_w - target_w
        n = len(profile)
        if length >= n:
            return (new_w - target_w) // 2, (new_h - target_h) // 2

        # Weight positions inside the window: the caption band covers the
        # bottom ~12% of the screen, so a subject there counts for less.
        weights = [1.0] * length
        if vertical:
            for i in range(int(length * 0.88), length):
                weights[i] = 0.4

        def score(off):
            return sum(profile[off + i] * weights[i] for i in range(length))

        centre = (n - length) // 2
        best_off, best = centre, score(centre)
        for off in range(0, n - length + 1):
            sc = score(off)
            if sc > best:
                best_off, best = off, sc
        if best < score(centre) * SMART_CROP_MIN_GAIN:
            best_off = centre        # not clearly better: keep it centred

        shift = round(best_off / max(1, n - length) * slack_px)
        shift = max(0, min(slack_px, shift))
        if best_off != centre:
            logger.info("Smart crop: shifted %s to %d%% (centre is 50%%)",
                        "down" if vertical else "right", round(100 * shift / max(1, slack_px)))
        if vertical:
            return (new_w - target_w) // 2, shift
        return shift, (new_h - target_h) // 2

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
