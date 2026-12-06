"""Deterministic Krea2 (Qwen3VL-4B) Prompt Compiler, Character-Outfit Linker, and Outfit-Anatomy Occlusion Engine.

Self-contained module porting the proven Wildcard-GPT Krea2CompilerV2 (scoped, balanced, compact, rich),
the 1:1 Character-Outfits & Universe bindings, Duo/Trio interactions, and the automatic Outfit -> Anatomy
occlusion filter + Full-Prompt exclusion heuristics.
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

KREA2_COMPILER_VERSION = "2.0.0"
KREA2_LONG_PROMPT_CHARS = 1600
KREA2_VERY_LONG_PROMPT_CHARS = 2000

_WILDCARD_RE = re.compile(r"__(?:(?!__)[^\r\n])+?__")
_SPACE_RE = re.compile(r"\s+")
_BEFORE_PUNCTUATION_RE = re.compile(r"\s+([,.;:])")
_REPEATED_COMMA_RE = re.compile(r",{2,}")
_REPEATED_DOT_RE = re.compile(r"\.{2,}")

# ---------------------------------------------------------------------------
# 1. Full-Scene Prompt Exclusion Rules (Files & Multi-Pillar Line Heuristics)
# ---------------------------------------------------------------------------

FULL_PROMPT_FILENAME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:^|/)(?:theme|themes)[-_]", re.I),
    re.compile(r"[-_]scene\d*$", re.I),
    re.compile(r"[-_]prompts?\d*$", re.I),
    re.compile(r"(?:^|/)(?:diorama|packaging|tcg|sheet)[-_]", re.I),
    re.compile(r"(?:^|/)test[-_ ]", re.I),
    re.compile(r"(?:^|/)(?:atester|concours|action-scenartio|incredible-scenario|romantic-scenario|prompt conception|new text document|wordflux|myrandom)$", re.I),
    re.compile(r"^collection/themes/[^/]+/all$", re.I),
    re.compile(r"^collection/universes/[^/]+/all$", re.I),
    re.compile(r"^collection/universes/[^/]+/scene-canonical$", re.I),
    re.compile(r"^collection/canonical/", re.I),
    re.compile(r"^collection/combos/(?!pools/)", re.I),
    re.compile(r"^collection/formats-wild/", re.I),
    re.compile(r"^collection/sheet/", re.I),
    re.compile(r"^collection/format-dev/", re.I),
    re.compile(r"^ziggart/scenes/", re.I),
    re.compile(r"^krea2", re.I),
    re.compile(r"/forbidden/", re.I),
    re.compile(r"age-infant|age-teen|mineur|ageplay", re.I),
)


def is_full_prompt_wildcard_key(norm_key: str) -> bool:
    """Returns True if `norm_key` points to a full pre-assembled scene prompt or unsafe/forbidden card."""
    k = norm_key.strip().replace("\\", "/").strip("/_ ").lower()
    if not k:
        return True
    for pat in FULL_PROMPT_FILENAME_PATTERNS:
        if pat.search(k):
            return True
    return False


_FULL_SCENE_LINE_MARKERS = re.compile(
    r"(?:\(\s*render\s+style\s*:|\bstudio\s+(?:medium|wide|close-up)\s+shot\b|\bcollectible\s+trading\s+card\b|\bmultiple\s+views,\s*character\s+model\s+sheet\b|\btilt-shift\s+miniature\s+diorama\b|\bcollectible\s+scale\s+model\s+in\s+a\s+clear\s+blister\b)",
    re.I,
)


def is_full_scene_line(line: str, max_words: int = 85) -> bool:
    """Detects whether a single line inside a wildcard file is actually an already-complete multi-pillar scene prompt."""
    s = line.strip()
    if not s:
        return False
    if _FULL_SCENE_LINE_MARKERS.search(s):
        return True
    words = s.split()
    if len(words) > max_words and s.count(",") >= 6 and s.count(".") >= 2:
        return True
    # Check if line references multiple distinct facet wildcards (e.g. Character + Outfit + Environment + Style)
    tags = _WILDCARD_RE.findall(s.lower())
    if len(tags) >= 3:
        facets = sum(
            1
            for f_kw in ("character", "outfit", "environment", "style", "pose")
            if any(f_kw in t for t in tags)
        )
        if facets >= 3:
            return True
    return False


# ---------------------------------------------------------------------------
# 2. Automatic Outfit -> Anatomy Occlusion Filter
# ---------------------------------------------------------------------------

ANATOMY_ZONES = (
    "BREASTS_CHEST",
    "NIPPLES_AREOLAS",
    "WAIST_MIDRIFF",
    "BACK_SPINE",
    "ARMS_SHOULDERS",
    "BUTTOCKS_HIPS",
    "INTIMATE_GENITALS",
    "LEGS_THIGHS",
    "FEET_ANKLES",
)

# Keywords indicating the outfit is completely nude or absent
_NUDE_OUTFIT_RE = re.compile(
    r"\b(?:nude|naked|unclothed|bare\s+body|nude\s+body|fully\s+naked|completely\s+nude|completely\s+unclothed|nothing\s+at\s+all|sky-clad|au\s+naturel|birthday\s+suit)\b",
    re.I,
)
_EXPLICIT_NUDE_RE = re.compile(
    r"\b(?:naked|unclothed|bare\s+body|nude\s+body|fully\s+naked|completely\s+nude|completely\s+unclothed|nothing\s+at\s+all|sky-clad|au\s+naturel|birthday\s+suit)\b",
    re.I,
)
_FOOTWEAR_ACCESSORY_RE = re.compile(
    r"\b(?:heels|high\s+heels|stilettos|pumps|flats|loafers|slippers|sandals|stockings|pantyhose|tights|socks|gloves|belt|scarf|hat|beret|cap|choker|necklace|bracelet|earrings|jewelry|lipstick|makeup|nail\s+polish|lingerie|lace|bodysuit|swimwear|bikini|bra|panties|cape|cloak|veil|ribbon|harness|corset)\b",
    re.I,
)

# Keywords indicating sheer / see-through / wet-thin / torn fabrics that reveal underlying anatomy
_SHEER_OR_TORN_RE = re.compile(
    r"\b(?:sheer|see-through|see\s+through|transparent|translucent|gossamer|"
    r"(?<!tactical\s)(?<!ballistic\s)(?<!chain\s)(?<!wire\s)mesh(?!\s+(?:armor|vest|plate|padding|panel|helmet|boot|glove|gear|rig))|"
    r"fishnet|unlined\s+lace|"
    r"(?:wet|soaked)\s+(?:white\s+)?(?:t-shirt|tee|shirt|blouse|top|dress|gown|silk|cotton|linen|chiffon|gauze|fabric|muslin|lace|sheer)|"
    r"torn|shredded|ripped|battle-damaged|battle\s+damaged|tattered|"
    r"(?:torn|shredded|ripped)\s+(?:into\s+)?strips)\b",
    re.I,
)

# Keywords covering the upper torso / chest completely (blocking breast contour & cleavage unless modified)
_HEAVY_CHEST_COVER_RE = re.compile(
    r"\b(?:full\s+plate|plate\s+armor|tactical\s+(?:mesh\s+)?armor|mesh\s+armor|body\s+armor|breastplate|cuirass|hauberk|chainmail\s+hauberk|heavy\s+coat|winter\s+coat|parka|trench\s+coat|raincoat|overcoat|cloak|cape\s+fastened|hoodie|sweater|turtleneck|spacesuit|power\s+armor|mech\s+suit|hazmat|padded\s+armor|gambeson|tunic|doublet|habit|cassock|robe|robes|kimono|combat\s+suit|tactical\s+vest)\b",
    re.I,
)

# Modifiers that explicitly reveal or emphasize breast contour / cleavage even with an upper garment
_CHEST_REVEAL_RE = re.compile(
    r"\b(?:cleavage|plunging|low-cut|low\s+cut|deep\s+v|open-chest|open\s+over\s+the\s+chest|open\s+shirt|open\s+front|bikini|micro-bikini|microbikini|bra|bralette|corset|bustier|lingerie|bodysuit|monokini|swimsuit|leotard|skin-tight|skintight|form-fitting|clinging|latex|pvc|spandex|underboob|sideboob|pasties|strapless|tube\s+top|halter\s+top|crop\s+top)\b",
    re.I,
)

# Any upper garment that covers the nipples unless sheer/topless/cupless
_UPPER_GARMENT_RE = re.compile(
    r"\b(?:shirt|blouse|tunic|top|dress|gown|robe|robes|armor|breastplate|cuirass|hauberk|jacket|coat|raincoat|overcoat|vest|doublet|sweater|hoodie|bodysuit|leotard|swimsuit|monokini|bikini|bra|bralette|corset|bustier|kimono|uniform|suit|jumpsuit|pasties|tape)\b",
    re.I,
)

# Explicit nipple exposure keywords
_NIPPLE_EXPOSED_RE = re.compile(
    r"\b(?:topless|bare\s+breasts|bare\s+chest|exposed\s+breasts?|exposed\s+chest|exposed\s+nipples?|open-cup|cupless|sheer|see-through|see\s+through|transparent|translucent|"
    r"(?:wet|soaked)\s+(?:white\s+)?(?:t-shirt|tee|shirt|blouse|top|silk|cotton|chiffon|gauze|sheer)|"
    r"(?:torn|shredded|ripped)\s+(?:open|bodice|top|bra|shirt|front)|"
    r"pulling\s+aside|"
    r"unbuttoned\s+(?:shirt|blouse|top)\s+(?:with\s+no\s+bra|completely|to\s+the\s+navel|exposing\s+breasts?))\b",
    re.I,
)

# Note: pasties cover ONLY the nipples -> BREASTS_CHEST is visible, NIPPLES_AREOLAS is covered!
_PASTIES_ONLY_RE = re.compile(r"\b(?:pasties|nipple\s+tape|x-shaped\s+tape)\b", re.I)

# Midriff / Waist coverage vs exposure
_MIDRIFF_COVER_RE = re.compile(
    r"\b(?:dress|gown|robe|robes|tunic|doublet|vest|jacket|hauberk|armor|breastplate|cuirass|coat|raincoat|overcoat|jumpsuit|bodysuit|leotard|one-piece|monokini|overalls|suit|sweater|shirt|blouse|hoodie|corset|kimono|uniform)\b",
    re.I,
)
_MIDRIFF_REVEAL_RE = re.compile(
    r"\b(?:bare\s+midriff|exposed\s+midriff|crop\s+top|cropped|bikini|two-piece|bra\s+and|pasties|loincloth|belly\s+dancer|low-rise|cutout|cut-out|open\s+front|topless|shirtless)\b",
    re.I,
)

# Back / Spine coverage vs exposure
_BACK_COVER_RE = re.compile(
    r"\b(?:full\s+plate|plate\s+armor|tactical\s+(?:mesh\s+)?armor|mesh\s+armor|body\s+armor|cuirass|breastplate|hauberk|heavy\s+coat|winter\s+coat|parka|trench\s+coat|raincoat|overcoat|cloak|cape|hoodie|sweater|turtleneck|tunic|jacket|shirt|blouse|dress|gown|robe|robes|jumpsuit|spacesuit|power\s+armor|mech\s+suit|uniform|suit)\b",
    re.I,
)
_BACK_REVEAL_RE = re.compile(
    r"\b(?:backless|open\s+back|open-back|low\s+back|low-back|bare\s+back|exposed\s+back|halter|strapless|tube\s+top|bikini|two-piece|bra|bralette|pasties|topless|shirtless|loincloth|cutout|cut-out)\b",
    re.I,
)

# Arms / Shoulders coverage vs exposure
_ARMS_COVER_RE = re.compile(
    r"\b(?:full\s+plate|plate\s+armor|tactical\s+(?:mesh\s+)?armor|mesh\s+armor|body\s+armor|pauldrons|vambraces|long\s+sleeves?|long-sleeved|heavy\s+coat|winter\s+coat|parka|trench\s+coat|raincoat|overcoat|cloak|hoodie|sweater|spacesuit|power\s+armor|mech\s+suit|hazmat|jacket|suit|robe|robes)\b",
    re.I,
)
_ARMS_REVEAL_RE = re.compile(
    r"\b(?:sleeveless|strapless|off-shoulder|off-the-shoulder|bare\s+shoulders?|bare\s+arms?|tank\s+top|camisole|halter|tube\s+top|bikini|swimsuit|monokini|bra|bralette|corset|bustier|short\s+sleeves?|short-sleeved|rolled\s+sleeves|topless|shirtless|loincloth|leotard)\b",
    re.I,
)

# Buttocks / Hips coverage vs exposure
_GLUTES_HEAVY_COVER_RE = re.compile(
    r"\b(?:ballgown|long\s+skirt|floor-length|flowing\s+robes?|heavy\s+cloak|long\s+coat|trench\s+coat|raincoat|overcoat|travelling\s+cape|mantle|baggy\s+pants|cargo\s+pants|trousers|pants|jeans|plate\s+armor|tassets|greaves|riding\s+boots|high\s+leather\s+boots)\b",
    re.I,
)
_GLUTES_REVEAL_RE = re.compile(
    r"\b(?:thong|g-string|micro\s+skirt|micro-skirt|miniskirt|mini\s+skirt|hot\s+pants|booty\s+shorts|micro\s+shorts|shorts|high-cut|high\s+cut|cheeky|leggings|yoga\s+pants|latex|skin-tight|skintight|bodysuit|leotard|swimsuit|bikini|loincloth|bottomless|high-slit)\b",
    re.I,
)

# Intimate genital coverage vs exposure
_LOWER_GARMENT_RE = re.compile(
    r"\b(?:pants|trousers|jeans|shorts|hot\s+pants|skirt|miniskirt|dress|gown|robe|robes|tunic|bikini|swimsuit|monokini|bodysuit|leotard|panties|underwear|briefs|boxers|thong|g-string|loincloth|kilt|leggings|tights|armor|jumpsuit|suit)\b",
    re.I,
)
_INTIMATE_EXPOSED_RE = re.compile(
    r"\b(?:nude|naked|bottomless|crotchless|open-crotch|no\s+panties|no\s+underwear|pulled\s+aside|exposed\s+vulva|exposed\s+groin|spread\s+legs\s+naked|unclothed)\b",
    re.I,
)

# Legs / Thighs coverage vs exposure
_LEGS_COVER_RE = re.compile(
    r"\b(?:full\s+plate|plate\s+armor|greaves|cuisse|trousers|pants|jeans|cargo\s+pants|baggy\s+pants|ballgown|floor-length|long\s+skirt|maxi\s+skirt|maxi\s+dress|flowing\s+robes?|jumpsuit|overalls|spacesuit|power\s+armor|mech\s+suit|suit)\b",
    re.I,
)
_LEGS_REVEAL_RE = re.compile(
    r"\b(?:shorts|hot\s+pants|booty\s+shorts|miniskirt|mini\s+skirt|micro-skirt|micro\s+skirt|short\s+skirt|short\s+dress|high\s+slit|high-slit|side\s+slit|thigh-high|garter|bikini|swimsuit|monokini|leotard|bodysuit|loincloth|leggings|yoga\s+pants|skin-tight|skintight|bottomless|bare\s+legs|exposed\s+thighs?)\b",
    re.I,
)

# Feet / Ankles coverage vs exposure
_FEET_COVER_RE = re.compile(
    r"\b(?:boots|greaves|sabatons|shoes|sneakers|combat\s+boots|riding\s+boots|thigh-high\s+boots|knee-high\s+boots|ankle\s+boots|loafers|oxfords|pumps|closed-toe|socks|stockings|spacesuit|power\s+armor|mech\s+suit)\b",
    re.I,
)
_FEET_REVEAL_RE = re.compile(
    r"\b(?:barefoot|bare\s+feet|bare\s+ankles?|sandals|strappy\s+sandals|open-toe|flip-flops|thong\s+sandals|anklet|foot\s+jewelry|toeless)\b",
    re.I,
)


@dataclass(frozen=True)
class OutfitOcclusionReport:
    """Result of analyzing an outfit description for anatomical visibility."""
    outfit_text: str
    is_nude: bool
    allowed_zones: dict[str, bool]
    blocked_zones: tuple[str, ...]
    visible_zones: tuple[str, ...]
    reason_summary: str


def is_nude_outfit(text: str) -> bool:
    """
    Returns True when `text` describes an unclothed/nude state rather than a skin-toned
    garment/accessory (e.g., 'nude heels', 'nude lace dress').
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    if _EXPLICIT_NUDE_RE.search(cleaned):
        return True
    if _NUDE_OUTFIT_RE.search(cleaned):
        has_garment = bool(
            _UPPER_GARMENT_RE.search(cleaned)
            or _LOWER_GARMENT_RE.search(cleaned)
            or _FEET_COVER_RE.search(cleaned)
            or _FOOTWEAR_ACCESSORY_RE.search(cleaned)
        )
        return not has_garment
    return False


def analyze_outfit_occlusion(outfit_text: str, outfit_wildcard_key: str = "") -> OutfitOcclusionReport:
    """
    Deterministically analyzes `outfit_text` (and optional `outfit_wildcard_key`) to determine
    which of the 9 anatomical zones are visible vs covered.
    """
    combined = f"{outfit_wildcard_key} {outfit_text}".strip()
    if not combined:
        allowed = {z: False for z in ANATOMY_ZONES}
        return OutfitOcclusionReport(
            outfit_text=outfit_text,
            is_nude=False,
            allowed_zones=allowed,
            blocked_zones=ANATOMY_ZONES,
            visible_zones=(),
            reason_summary="No outfit specified.",
        )
    if is_nude_outfit(combined):
        allowed = {z: True for z in ANATOMY_ZONES}
        return OutfitOcclusionReport(
            outfit_text=outfit_text,
            is_nude=True,
            allowed_zones=allowed,
            blocked_zones=(),
            visible_zones=ANATOMY_ZONES,
            reason_summary="Nude / unclothed: all anatomical zones visible.",
        )

    is_sheer_or_torn = bool(_SHEER_OR_TORN_RE.search(combined))
    has_pasties = bool(_PASTIES_ONLY_RE.search(combined))

    # 1. BREASTS_CHEST (breast shape, cleavage, chest/torso contour)
    heavy_chest = bool(_HEAVY_CHEST_COVER_RE.search(combined))
    chest_reveal = bool(_CHEST_REVEAL_RE.search(combined)) or is_sheer_or_torn or has_pasties
    allow_breasts_chest = (not heavy_chest) or chest_reveal

    # 2. NIPPLES_AREOLAS (explicit nipple/areola detail)
    has_upper = bool(_UPPER_GARMENT_RE.search(combined))
    nipple_exposed = bool(_NIPPLE_EXPOSED_RE.search(combined))
    if has_pasties and not is_sheer_or_torn:
        allow_nipples = False
    elif not has_upper:
        allow_nipples = True
    else:
        allow_nipples = nipple_exposed

    # 3. WAIST_MIDRIFF (waist, midriff, abs)
    midriff_covered = bool(_MIDRIFF_COVER_RE.search(combined))
    midriff_revealed = bool(_MIDRIFF_REVEAL_RE.search(combined)) or is_sheer_or_torn
    allow_waist_midriff = (not midriff_covered) or midriff_revealed

    # 4. BACK_SPINE (back, spine, shoulder blades)
    back_covered = bool(_BACK_COVER_RE.search(combined))
    back_revealed = bool(_BACK_REVEAL_RE.search(combined)) or is_sheer_or_torn
    allow_back_spine = (not back_covered) or back_revealed

    # 5. ARMS_SHOULDERS (arms, shoulders, biceps, deltoids)
    arms_covered = bool(_ARMS_COVER_RE.search(combined))
    arms_revealed = bool(_ARMS_REVEAL_RE.search(combined)) or is_sheer_or_torn
    allow_arms_shoulders = (not arms_covered) or arms_revealed

    # 6. BUTTOCKS_HIPS (hips, pelvis, glutes contour)
    glutes_covered = bool(_GLUTES_HEAVY_COVER_RE.search(combined))
    glutes_revealed = bool(_GLUTES_REVEAL_RE.search(combined)) or is_sheer_or_torn
    allow_buttocks_hips = (not glutes_covered) or glutes_revealed

    # 7. INTIMATE_GENITALS (vulva / penis)
    has_lower = bool(_LOWER_GARMENT_RE.search(combined))
    intimate_exposed = bool(_INTIMATE_EXPOSED_RE.search(combined))
    allow_intimate = (not has_lower and not has_upper) or intimate_exposed

    # 8. LEGS_THIGHS (thighs, knees, calves, legs)
    legs_covered = bool(_LEGS_COVER_RE.search(combined))
    legs_revealed = bool(_LEGS_REVEAL_RE.search(combined)) or is_sheer_or_torn
    allow_legs_thighs = (not legs_covered) or legs_revealed

    # 9. FEET_ANKLES (feet, ankles, toes, soles)
    feet_covered = bool(_FEET_COVER_RE.search(combined))
    feet_revealed = bool(_FEET_REVEAL_RE.search(combined))
    allow_feet_ankles = (not feet_covered) or feet_revealed

    allowed_map = {
        "BREASTS_CHEST": allow_breasts_chest,
        "NIPPLES_AREOLAS": allow_nipples,
        "WAIST_MIDRIFF": allow_waist_midriff,
        "BACK_SPINE": allow_back_spine,
        "ARMS_SHOULDERS": allow_arms_shoulders,
        "BUTTOCKS_HIPS": allow_buttocks_hips,
        "INTIMATE_GENITALS": allow_intimate,
        "LEGS_THIGHS": allow_legs_thighs,
        "FEET_ANKLES": allow_feet_ankles,
    }
    visible = tuple(z for z in ANATOMY_ZONES if allowed_map[z])
    blocked = tuple(z for z in ANATOMY_ZONES if not allowed_map[z])
    summary = (
        f"Visible: {', '.join(visible) or 'None (fully armored/covered)'} | "
        f"Blocked by outfit: {', '.join(blocked) or 'None'}"
    )
    return OutfitOcclusionReport(
        outfit_text=outfit_text,
        is_nude=False,
        allowed_zones=allowed_map,
        blocked_zones=blocked,
        visible_zones=visible,
        reason_summary=summary,
    )


_ZONE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("NIPPLES_AREOLAS", re.compile(r"\b(?:nipples?|areolas?|nipples-areolas)\b", re.I)),
    ("INTIMATE_GENITALS", re.compile(r"\b(?:vulva|pussies|pussy|penis|intimate|genitals?|labia|clitoris)\b", re.I)),
    ("BACK_SPINE", re.compile(r"\b(?:back-spine|dorsal-spines(?:-crests)?|spinal\s+furrow|lower\s+back|arched\s+back|toned\s+back|shoulder\s+blades?|scapulae|dimples\s+of\s+venus)\b", re.I)),
    ("FEET_ANKLES", re.compile(r"\b(?:feet-ankles|paws-talons(?:-claws)?|malleolus|foot\s+arch|dancer\s+feet|petite\s+feet|toenails|metatarsal|soles\s+and\s+heels|instep)\b", re.I)),
    ("ARMS_SHOULDERS", re.compile(r"\b(?:arms-shoulders|wings-appendages|extra-limbs|biceps|triceps|deltoids|forearms)\b", re.I)),
    ("BREASTS_CHEST", re.compile(r"\b(?:breasts-chest|breast-shape|jffbreast|chest-torso|torso-carapace|breasts?|cleavage|bosom|bustline|decollet\w*|pectorals?)\b", re.I)),
    ("WAIST_MIDRIFF", re.compile(r"\b(?:waist-midriff|hips-waist|abs-core|waist|midriff|navel|abdomen|abdominal|washboard|rectus|v-line|six-pack|obliques|hourglass)\b", re.I)),
    ("LEGS_THIGHS", re.compile(r"\b(?:legs-thighs|legs-paws-hooves|dancer\s+legs|toned\s+legs|curvy\s+thighs|rounded\s+thighs|quadriceps?|quads|hamstrings|calves|achilles|shins)\b", re.I)),
    ("BUTTOCKS_HIPS", re.compile(r"\b(?:buttocks|glutes|hips-pelvis|hips|pelvis|buttock|glutes-legs|tails-stingers|gluteal)\b", re.I)),
)


def classify_all_anatomy_zones(wildcard_key_or_text: str) -> list[str]:
    """
    Maps an anatomy wildcard key or anatomical text fragment to all matching occludable
    body zones (out of the 9 zones), preserving `_ZONE_PATTERNS` priority order.
    """
    text = wildcard_key_or_text or ""
    return [zone_name for zone_name, pat in _ZONE_PATTERNS if pat.search(text)]


def classify_anatomy_wildcard_zone(wildcard_key_or_text: str) -> str | None:
    """
    Maps an anatomy wildcard key or anatomical text fragment to one of the 9 occludable body zones,
    or None if it is a head/face/hair/skin/build/age trait not occluded by body apparel.
    """
    zones = classify_all_anatomy_zones(wildcard_key_or_text)
    return zones[0] if zones else None


# ---------------------------------------------------------------------------
# 2B. Head-to-Toe Anatomy Section Definitions & View Presets
# ---------------------------------------------------------------------------

VIEW_VISIBILITY_PRESETS: tuple[str, ...] = (
    "Full Body — Front / 3-Quarter View",
    "Back View / Seen From Behind (No Face / No Front Chest)",
    "Back Over-the-Shoulder (Back + Side Gaze)",
    "Upper Body / Waist-Up Portrait",
    "Close-Up Face & Hair Only",
    "Lower Body & Legs Focus",
    "Custom (Use Individual Section Settings)",
)

HEAD_TO_TOE_ANATOMY_SECTIONS: tuple[dict[str, Any], ...] = (
    # --- 1. Base Profile & Skin ---
    {
        "id": "age_group",
        "group": "profile",
        "Female": "Collection/Anatomy/Female/Age-Adult",
        "Male": "Collection/Anatomy/Male/Age-Adult",
        "Creature": None,
        "zone": None,
    },
    {
        "id": "build_silhouette",
        "group": "body",
        "Female": "Collection/Anatomy/Female/Build-Silhouette",
        "Male": "Collection/Anatomy/Male/Build-Musculature",
        "Creature": "Collection/Anatomy/Creature/Size-Stature",
        "zone": None,
    },
    {
        "id": "skin_complexion",
        "group": "profile",
        "Female": "Collection/Anatomy/Female/Skin-Complexion",
        "Male": "Collection/Anatomy/Male/Skin-Complexion",
        "Creature": "Collection/Anatomy/Creature/Skin-Fur-Scales",
        "zone": None,
    },
    {
        "id": "skin_texture_finish",
        "group": "profile",
        "Female": "Collection/Anatomy/Female/Skin-Texture-Finish",
        "Male": "Collection/Anatomy/Male/Skin-Texture-Finish",
        "Creature": "Collection/Anatomy/Creature/Aura-Elements",
        "zone": None,
    },
    {
        "id": "skin_marks",
        "group": "profile",
        "Female": "Collection/Anatomy/Female/Skin-Marks-Freckles",
        "Male": "Collection/Anatomy/Male/Skin-Marks-Scars",
        "Creature": None,
        "zone": None,
    },
    # --- 2. Hair & Head Appendages ---
    {
        "id": "hair_cut_style",
        "group": "head",
        "Female": "Collection/Anatomy/Female/Hair-Cut-Style",
        "Male": "Collection/Anatomy/Male/Hair-Cut-Style",
        "Creature": "Collection/Anatomy/Creature/Horns-Antlers",
        "zone": None,
    },
    {
        "id": "hair_color",
        "group": "head",
        "Female": "Collection/Anatomy/Female/Hair-Color",
        "Male": "Collection/Anatomy/Male/Hair-Color",
        "Creature": None,
        "zone": None,
    },
    {
        "id": "hair_texture",
        "group": "head",
        "Female": "Collection/Anatomy/Female/Hair-Texture",
        "Male": "Collection/Anatomy/Male/Hair-Texture",
        "Creature": "Collection/Anatomy/Creature/Facial-Sensory-Antennae",
        "zone": None,
    },
    {
        "id": "beard_facial_hair",
        "group": "face",
        "Female": None,
        "Male": "Collection/Anatomy/Male/Beard-FacialHair",
        "Creature": None,
        "zone": None,
    },
    # --- 3. Face & Gaze (Can all be [None], e.g. when character is seen from behind) ---
    {
        "id": "forehead_brow",
        "group": "face",
        "Female": "Collection/Anatomy/Female/Forehead-Brow",
        "Male": "Collection/Anatomy/Male/Forehead-Brow",
        "Creature": None,
        "zone": None,
    },
    {
        "id": "eyebrows_eyelashes",
        "group": "face",
        "Female": "Collection/Anatomy/Female/Eyebrows-Eyelashes",
        "Male": "Collection/Anatomy/Male/Eyebrows-Eyelashes",
        "Creature": None,
        "zone": None,
    },
    {
        "id": "eyes_shape",
        "group": "face",
        "Female": "Collection/Anatomy/Female/Eyes-Shape",
        "Male": "Collection/Anatomy/Male/Eyes-Shape",
        "Creature": "Collection/Anatomy/Creature/Creature-Eyes-Sensory",
        "zone": None,
    },
    {
        "id": "eyes_iris_color",
        "group": "face",
        "Female": "Collection/Anatomy/Female/Eyes-Iris-Color",
        "Male": "Collection/Anatomy/Male/Eyes-Iris-Color",
        "Creature": "Collection/Anatomy/Creature/Eyes-Sensory",
        "zone": None,
    },
    {
        "id": "ears",
        "group": "face",
        "Female": "Collection/Anatomy/Female/Ears",
        "Male": "Collection/Anatomy/Male/Ears",
        "Creature": None,
        "zone": None,
    },
    {
        "id": "nose",
        "group": "face",
        "Female": "Collection/Anatomy/Female/Nose",
        "Male": "Collection/Anatomy/Male/Nose",
        "Creature": None,
        "zone": None,
    },
    {
        "id": "cheeks_cheekbones",
        "group": "face",
        "Female": "Collection/Anatomy/Female/Cheeks-Cheekbones",
        "Male": "Collection/Anatomy/Male/Cheeks-Cheekbones",
        "Creature": None,
        "zone": None,
    },
    {
        "id": "mouth_lips",
        "group": "face",
        "Female": "Collection/Anatomy/Female/Mouth-Lips",
        "Male": "Collection/Anatomy/Male/Mouth-Lips",
        "Creature": "Collection/Anatomy/Creature/Jaws-Beaks-Mandibles",
        "zone": None,
    },
    {
        "id": "teeth_smile",
        "group": "face",
        "Female": "Collection/Anatomy/Female/Teeth-Smile",
        "Male": "Collection/Anatomy/Male/Teeth-Smile",
        "Creature": "Collection/Anatomy/Creature/Jaws-Fangs-Claws",
        "zone": None,
    },
    {
        "id": "chin_jawline",
        "group": "face",
        "Female": "Collection/Anatomy/Female/Chin-Jawline",
        "Male": "Collection/Anatomy/Male/Chin-Jawline",
        "Creature": None,
        "zone": None,
    },
    # --- 4. Neck, Shoulders, Arms & Hands ---
    {
        "id": "neck_collarbones",
        "group": "body",
        "Female": "Collection/Anatomy/Female/Neck-Collarbones",
        "Male": "Collection/Anatomy/Male/Neck-Throat",
        "Creature": "Collection/Anatomy/Creature/Neck-Throat",
        "zone": None,
    },
    {
        "id": "arms_shoulders",
        "group": "body",
        "Female": "Collection/Anatomy/Female/Arms-Shoulders",
        "Male": "Collection/Anatomy/Male/Arms-Shoulders",
        "Creature": "Collection/Anatomy/Creature/Wings-Appendages",
        "zone": "ARMS_SHOULDERS",
    },
    {
        "id": "hands_fingers",
        "group": "body",
        "Female": "Collection/Anatomy/Female/Hands-Fingers",
        "Male": "Collection/Anatomy/Male/Hands-Fingers",
        "Creature": "Collection/Anatomy/Creature/Paws-Talons-Claws",
        "zone": None,
    },
    # --- 5. Torso, Chest, Waist & Back ---
    {
        "id": "chest_breasts",
        "group": "body",
        "Female": "Collection/Anatomy/Female/Breasts-Chest",
        "Male": "Collection/Anatomy/Male/Chest-Torso",
        "Creature": "Collection/Anatomy/Creature/Torso-Carapace",
        "zone": "BREASTS_CHEST",
    },
    {
        "id": "nipples_areolas",
        "group": "body",
        "Female": "Collection/Anatomy/Female/Nipples-Areolas",
        "Male": None,
        "Creature": None,
        "zone": "NIPPLES_AREOLAS",
    },
    {
        "id": "waist_midriff",
        "group": "body",
        "Female": "Collection/Anatomy/Female/Waist-Midriff",
        "Male": "Collection/Anatomy/Male/Hips-Waist",
        "Creature": None,
        "zone": "WAIST_MIDRIFF",
    },
    {
        "id": "abs_core",
        "group": "body",
        "Female": "Collection/Anatomy/Female/Abs-Core",
        "Male": "Collection/Anatomy/Male/Abs-Core",
        "Creature": None,
        "zone": "WAIST_MIDRIFF",
    },
    {
        "id": "back_spine",
        "group": "body",
        "Female": "Collection/Anatomy/Female/Back-Spine",
        "Male": "Collection/Anatomy/Male/Back-Spine",
        "Creature": "Collection/Anatomy/Creature/Dorsal-Spines-Crests",
        "zone": "BACK_SPINE",
    },
    # --- 6. Pelvis, Glutes, Legs & Feet ---
    {
        "id": "hips_pelvis",
        "group": "body",
        "Female": "Collection/Anatomy/Female/Hips-Pelvis",
        "Male": None,
        "Creature": None,
        "zone": "BUTTOCKS_HIPS",
    },
    {
        "id": "buttocks_glutes",
        "group": "body",
        "Female": "Collection/Anatomy/Female/Buttocks-Glutes",
        "Male": None,
        "Creature": "Collection/Anatomy/Creature/Tails-Stingers",
        "zone": "BUTTOCKS_HIPS",
    },
    {
        "id": "intimate_anatomy",
        "group": "body",
        "Female": "Collection/Anatomy/Female/Vulva-Intimate",
        "Male": "Collection/Anatomy/Male/Penis-Intimate",
        "Creature": None,
        "zone": "INTIMATE_GENITALS",
    },
    {
        "id": "legs_thighs",
        "group": "body",
        "Female": "Collection/Anatomy/Female/Legs-Thighs",
        "Male": "Collection/Anatomy/Male/Glutes-Legs",
        "Creature": "Collection/Anatomy/Creature/Legs-Paws-Hooves",
        "zone": "LEGS_THIGHS",
    },
    {
        "id": "feet_ankles",
        "group": "body",
        "Female": "Collection/Anatomy/Female/Feet-Ankles",
        "Male": "Collection/Anatomy/Male/Feet-Ankles",
        "Creature": None,
        "zone": "FEET_ANKLES",
    },
)


def is_section_enabled_by_view_preset(section_id: str, view_preset: str) -> bool:
    """
    Determines whether a given anatomical section is enabled by default under `view_preset`
    when its widget is set to `[Auto (From View Preset)]`.
    (Note: `nipples_areolas` and `intimate_anatomy` default to False in `[Auto]` unless explicitly selected or Nude).
    """
    if section_id in ("nipples_areolas", "intimate_anatomy"):
        return False

    vp = view_preset.lower()
    if "back view" in vp or "seen from behind" in vp:
        # Seen from behind: hide face/eyes/nose/mouth/front chest/abs; enable hair, back, buttocks, legs, feet
        return section_id in {
            "age_group",
            "build_silhouette",
            "skin_complexion",
            "skin_texture_finish",
            "hair_cut_style",
            "hair_color",
            "hair_texture",
            "ears",
            "neck_collarbones",
            "arms_shoulders",
            "hands_fingers",
            "back_spine",
            "waist_midriff",
            "hips_pelvis",
            "buttocks_glutes",
            "legs_thighs",
            "feet_ankles",
        }
    if "over-the-shoulder" in vp:
        # Back over-the-shoulder: back + glutes + legs + side gaze (eyes, eyebrows, cheeks, lips, jawline)
        return section_id in {
            "age_group",
            "build_silhouette",
            "skin_complexion",
            "skin_texture_finish",
            "skin_marks",
            "hair_cut_style",
            "hair_color",
            "hair_texture",
            "eyebrows_eyelashes",
            "eyes_shape",
            "eyes_iris_color",
            "ears",
            "nose",
            "cheeks_cheekbones",
            "mouth_lips",
            "chin_jawline",
            "neck_collarbones",
            "arms_shoulders",
            "back_spine",
            "waist_midriff",
            "hips_pelvis",
            "buttocks_glutes",
            "legs_thighs",
        }
    if "upper body" in vp or "portrait" in vp:
        # Upper body / waist-up portrait: head, face, hair, neck, shoulders/arms/hands, chest, waist; no legs/feet/buttocks
        return section_id in {
            "age_group",
            "build_silhouette",
            "skin_complexion",
            "skin_texture_finish",
            "skin_marks",
            "hair_cut_style",
            "hair_color",
            "hair_texture",
            "beard_facial_hair",
            "forehead_brow",
            "eyebrows_eyelashes",
            "eyes_shape",
            "eyes_iris_color",
            "ears",
            "nose",
            "cheeks_cheekbones",
            "mouth_lips",
            "teeth_smile",
            "chin_jawline",
            "neck_collarbones",
            "arms_shoulders",
            "hands_fingers",
            "chest_breasts",
            "waist_midriff",
            "abs_core",
        }
    if "close-up face" in vp:
        # Extreme close-up face & hair only
        return section_id in {
            "age_group",
            "skin_complexion",
            "skin_texture_finish",
            "skin_marks",
            "hair_cut_style",
            "hair_color",
            "hair_texture",
            "beard_facial_hair",
            "forehead_brow",
            "eyebrows_eyelashes",
            "eyes_shape",
            "eyes_iris_color",
            "ears",
            "nose",
            "cheeks_cheekbones",
            "mouth_lips",
            "teeth_smile",
            "chin_jawline",
        }
    if "lower body" in vp:
        # Lower body & legs focus
        return section_id in {
            "build_silhouette",
            "skin_complexion",
            "skin_texture_finish",
            "waist_midriff",
            "abs_core",
            "hips_pelvis",
            "buttocks_glutes",
            "legs_thighs",
            "feet_ankles",
        }

    # Default: "Full Body — Front / 3-Quarter View" or "Custom"
    return section_id not in {"back_spine", "buttocks_glutes", "nipples_areolas", "intimate_anatomy"}


def _split_clauses_outside_parens(text: str) -> list[str]:
    """Splits `text` on commas or semicolons only when outside parentheses."""
    clauses: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in text:
        if ch in "([":
            depth += 1
            buf.append(ch)
        elif ch in ")]":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch in ",;" and depth == 0:
            part = "".join(buf).strip()
            if part:
                clauses.append(part)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        clauses.append(tail)
    return clauses


_MALE_DISALLOWED_ANATOMY_RE = re.compile(
    r"\b(?:vulva|labia|vagina|breasts?|c-cup|d-cup|b-cup|decolletage)\b",
    re.I,
)
_FEMALE_DISALLOWED_ANATOMY_RE = re.compile(
    r"\b(?:penis|testicles|scrotum|beard|mustache)\b",
    re.I,
)


def filter_anatomy_text_by_occlusion(
    anatomy_text: str,
    occlusion: OutfitOcclusionReport,
    gender: str = "Female",
) -> str:
    """
    Filters a resolved or multi-clause anatomy description against `occlusion.allowed_zones`
    and gender consistency so covered or mismatched body parts are automatically removed.
    """
    if not anatomy_text or not anatomy_text.strip():
        return ""

    clauses = _split_clauses_outside_parens(anatomy_text)
    kept: list[str] = []
    g_low = gender.lower()

    for clause in clauses:
        if g_low == "male" and _MALE_DISALLOWED_ANATOMY_RE.search(clause):
            continue
        if g_low == "female" and _FEMALE_DISALLOWED_ANATOMY_RE.search(clause):
            continue

        if not occlusion.is_nude:
            zones = classify_all_anatomy_zones(clause)
            if any(not occlusion.allowed_zones.get(z, True) for z in zones):
                continue
        kept.append(clause)

    return ", ".join(kept)


# ---------------------------------------------------------------------------
# 3. Character-Outfit Linker (Themes `Character-Outfits.json` & Universes `source.json`)
# ---------------------------------------------------------------------------

def clean_outfit_prefix(value: str) -> str:
    """Strips leading 'wearing ' so the assembler can format 'wearing <outfit>' cleanly."""
    cleaned = re.sub(r"^(?:she\s+is\s+wearing|he\s+is\s+wearing|wearing|dressed\s+in)\s+", "", value.strip(), flags=re.I)
    return cleaned.strip().rstrip(".")


def get_theme_outfit_choices(catalog: dict[str, Any], character: dict[str, Any], mode: str) -> list[str]:
    """Ported from Wildcard-GPT `recipe_service.outfit_choices`: returns outfits for canonical, compatible, or free mode."""
    if not isinstance(catalog, dict):
        catalog = {}
    if not isinstance(character, dict):
        character = {}
    mode_low = (mode or "").lower()
    canonical = character.get("canonical_outfits") or []
    all_outfits = catalog.get("outfits") or []
    if "canonical" in mode_low:
        values = list(canonical) if isinstance(canonical, list) else []
    elif "compatible" in mode_low:
        pools = catalog.get("outfit_pools") or {}
        if not isinstance(pools, dict):
            pools = {}
        gender = str(character.get("gender", "Female") or "Female").capitalize()
        g_pool = pools.get(f"{gender}-Outfit") or []
        m_pool = pools.get("Mixed-Outfit") or []
        values = (list(g_pool) if isinstance(g_pool, list) else []) + (list(m_pool) if isinstance(m_pool, list) else [])
        if not values:
            values = (list(canonical) if isinstance(canonical, list) else []) or (
                list(all_outfits) if isinstance(all_outfits, list) else []
            )
    else:
        values = list(all_outfits) if isinstance(all_outfits, list) else []
    return list(dict.fromkeys(clean_outfit_prefix(str(v)) for v in values if v is not None and str(v).strip()))


def load_theme_bundle(theme_dir: str | Path) -> dict[str, Any]:
    """Loads a Theme folder (`Character-Outfits.json` + `.txt` facet files) into a structured dictionary."""
    t_path = Path(theme_dir)
    bundle: dict[str, Any] = {
        "kind": "theme",
        "name": t_path.name,
        "path": str(t_path),
        "characters": [],
        "outfit_pools": {},
        "outfits": [],
        "styles": [],
        "environments": [],
        "poses": [],
        "creatures": [],
        "vehicles": [],
    }
    if not t_path.is_dir():
        return bundle

    def _read_lines(fname: str) -> list[str]:
        fp = t_path / fname
        if fp.is_file():
            try:
                return [
                    ln.strip()
                    for ln in fp.read_text(encoding="utf-8-sig", errors="replace").splitlines()
                    if ln.strip() and not ln.lstrip().startswith("#")
                ]
            except OSError:
                return []
        return []

    manifest = t_path / "Character-Outfits.json"
    if manifest.is_file():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8-sig", errors="replace"))
            if isinstance(data, dict):
                chars = data.get("characters")
                pools = data.get("outfit_pools")
                outfits = data.get("outfits")
                bundle["characters"] = list(chars) if isinstance(chars, list) else []
                bundle["outfit_pools"] = dict(pools) if isinstance(pools, dict) else {}
                bundle["outfits"] = list(outfits) if isinstance(outfits, list) else []
        except Exception:
            pass

    if not bundle["outfits"]:
        bundle["outfits"] = _read_lines("Outfit.txt")
    if not bundle["outfit_pools"]:
        bundle["outfit_pools"] = {
            "Female-Outfit": _read_lines("Female-Outfit.txt"),
            "Male-Outfit": _read_lines("Male-Outfit.txt"),
            "Mixed-Outfit": _read_lines("Mixed-Outfit.txt"),
        }

    if not bundle["characters"]:
        for g_label, fname in (("Female", "Female.txt"), ("Male", "Male.txt"), ("Any", "Character.txt")):
            for idx, desc in enumerate(_read_lines(fname)):
                bundle["characters"].append({
                    "id": f"txt_{g_label}_{idx}",
                    "description": desc,
                    "gender": g_label if g_label in ("Female", "Male", "Any") else "Any",
                    "canonical_outfits": [],
                })

    bundle["styles"] = _read_lines("Style.txt")
    bundle["environments"] = _read_lines("Environment.txt")
    bundle["poses"] = _read_lines("PoseAction.txt")
    bundle["creatures"] = _read_lines("Creature.txt")
    bundle["vehicles"] = _read_lines("Vehicle.txt")
    return bundle


def load_universe_bundle(universe_dir: str | Path) -> dict[str, Any]:
    """Loads a Universe folder (`source.json` and/or `.txt` files across branches) into the same unified bundle format."""
    u_path = Path(universe_dir)
    bundle: dict[str, Any] = {
        "kind": "universe",
        "name": u_path.name,
        "path": str(u_path),
        "characters": [],
        "outfit_pools": {"Female-Outfit": [], "Male-Outfit": [], "Mixed-Outfit": []},
        "outfits": [],
        "styles": [],
        "environments": [],
        "poses": [],
        "creatures": [],
        "vehicles": [],
    }
    if not u_path.is_dir():
        return bundle

    def _read_lines(fp: Path) -> list[str]:
        if fp.is_file():
            try:
                return [
                    ln.strip()
                    for ln in fp.read_text(encoding="utf-8-sig", errors="replace").splitlines()
                    if ln.strip() and not ln.lstrip().startswith("#")
                ]
            except OSError:
                return []
        return []

    seen_styles: set[str] = set()
    seen_envs: set[str] = set()
    seen_poses: set[str] = set()
    seen_outfits: set[str] = set()
    seen_creatures: set[str] = set()
    seen_vehicles: set[str] = set()
    seen_pools: dict[str, set[str]] = {
        "Female-Outfit": set(),
        "Male-Outfit": set(),
        "Mixed-Outfit": set(),
    }

    def _add_unique(target: list[str], seen: set[str], value: str) -> None:
        if value and value not in seen:
            seen.add(value)
            target.append(value)

    source_json = u_path / "source.json"
    if source_json.is_file():
        try:
            data = json.loads(source_json.read_text(encoding="utf-8-sig", errors="replace"))
            branches = data.get("branches", []) if isinstance(data, dict) else []
            for br in branches:
                if not isinstance(br, dict):
                    continue
                st = str(br.get("style", "")).strip()
                _add_unique(bundle["styles"], seen_styles, st)
                for env in br.get("environments", []) or []:
                    if env:
                        _add_unique(bundle["environments"], seen_envs, env)
                for pos in br.get("poses", []) or []:
                    if pos:
                        _add_unique(bundle["poses"], seen_poses, pos)
                for ch in br.get("characters", []) or []:
                    if not isinstance(ch, dict):
                        continue
                    # Skip minor characters if age is explicitly minor to keep adult anatomy safe
                    age_raw = ch.get("age", "adult")
                    age = str(age_raw or "adult").strip().lower()
                    is_minor = any(
                        tok in age
                        for tok in ("minor", "child", "kid", "teen", "infant", "toddler", "underage", "youth", "juvenile", "young girl", "young boy")
                    )
                    if not is_minor:
                        try:
                            if isinstance(age_raw, (int, float)) and float(age_raw) < 18:
                                is_minor = True
                            else:
                                num_m = re.match(r"^(\d+)(?:\s*(?:y|yo|yrs?|years?\s*old))?$", age)
                                if num_m and int(num_m.group(1)) < 18:
                                    is_minor = True
                        except Exception:
                            pass
                    if is_minor:
                        continue
                    name = str(ch.get("name", "")).strip()
                    traits = str(ch.get("traits", "")).strip()
                    variant = str(ch.get("variant", "")).strip()
                    gender = str(ch.get("gender", "Female")).capitalize()
                    outfit = clean_outfit_prefix(str(ch.get("outfit", "")))
                    desc = f"{name} ({variant}), {traits}" if variant and traits else (f"{name}, {traits}" if traits else name)
                    if desc:
                        bundle["characters"].append({
                            "id": f"{u_path.name}:{name}:{variant}",
                            "name": name,
                            "description": desc,
                            "gender": gender,
                            "age": age,
                            "canonical_outfits": [outfit] if outfit else [],
                        })
                    if outfit:
                        _add_unique(bundle["outfits"], seen_outfits, outfit)
                        pool_key = f"{gender}-Outfit" if gender in ("Female", "Male") else "Mixed-Outfit"
                        pool_list = bundle["outfit_pools"].setdefault(pool_key, [])
                        pool_seen = seen_pools.setdefault(pool_key, set())
                        _add_unique(pool_list, pool_seen, outfit)
        except Exception:
            pass

    # Two-pass scan across direct or branch .txt files so outfits load before characters
    txt_files: list[tuple[str, Path]] = []
    for root, _dirs, files in os.walk(u_path):
        for fname in sorted(files):
            low = fname.lower()
            if not low.endswith(".txt") or low in ("all.txt", "scene-canonical.txt"):
                continue
            txt_files.append((low, Path(root) / fname))

    dir_female_outfits: dict[Path, list[str]] = {}
    dir_male_outfits: dict[Path, list[str]] = {}

    # Pass 1: Styles, Environments, Poses, Creatures, Vehicles, and Outfit pools
    for low, fp in txt_files:
        lines = _read_lines(fp)
        if not lines:
            continue
        if "style" in low:
            for ln in lines:
                _add_unique(bundle["styles"], seen_styles, ln)
        elif "environment" in low:
            for ln in lines:
                _add_unique(bundle["environments"], seen_envs, ln)
        elif "pose" in low:
            for ln in lines:
                _add_unique(bundle["poses"], seen_poses, ln)
        elif "outfit-female" in low or "female-outfit" in low:
            dir_list = dir_female_outfits.setdefault(fp.parent, [])
            for ln in lines:
                c_ln = clean_outfit_prefix(ln)
                if c_ln:
                    dir_list.append(c_ln)
                    _add_unique(bundle["outfit_pools"]["Female-Outfit"], seen_pools["Female-Outfit"], c_ln)
                    _add_unique(bundle["outfits"], seen_outfits, c_ln)
        elif "outfit-male" in low or "male-outfit" in low:
            dir_list = dir_male_outfits.setdefault(fp.parent, [])
            for ln in lines:
                c_ln = clean_outfit_prefix(ln)
                if c_ln:
                    dir_list.append(c_ln)
                    _add_unique(bundle["outfit_pools"]["Male-Outfit"], seen_pools["Male-Outfit"], c_ln)
                    _add_unique(bundle["outfits"], seen_outfits, c_ln)
        elif "mixed-outfit" in low or "outfit-mixed" in low:
            for ln in lines:
                c_ln = clean_outfit_prefix(ln)
                if c_ln:
                    _add_unique(bundle["outfit_pools"]["Mixed-Outfit"], seen_pools["Mixed-Outfit"], c_ln)
                    _add_unique(bundle["outfits"], seen_outfits, c_ln)
        elif low in ("outfit.txt", "outfits.txt") or ("outfit" in low and "character" not in low):
            for ln in lines:
                c_ln = clean_outfit_prefix(ln)
                if c_ln:
                    _add_unique(bundle["outfits"], seen_outfits, c_ln)
        elif "creature" in low and "character" not in low:
            for ln in lines:
                _add_unique(bundle["creatures"], seen_creatures, ln)
        elif "vehicle" in low and "character" not in low:
            for ln in lines:
                _add_unique(bundle["vehicles"], seen_vehicles, ln)

    # Pass 2: Characters (paired with sibling outfit file in fp.parent, deduplicated by gender+description)
    seen_chars: set[tuple[str, str]] = {
        (str(c.get("gender", "")).lower(), str(c.get("description", "")).strip().lower())
        for c in bundle["characters"]
    }
    for low, fp in txt_files:
        lines = _read_lines(fp)
        if not lines:
            continue
        if "character-female" in low or low == "female.txt":
            f_outfits = dir_female_outfits.get(fp.parent, [])
            for idx, ln in enumerate(lines):
                key = ("female", ln.strip().lower())
                if key in seen_chars:
                    continue
                seen_chars.add(key)
                c_out = [f_outfits[idx]] if idx < len(f_outfits) else []
                bundle["characters"].append({
                    "id": f"{u_path.name}:{fp.parent.name}:F:{idx}",
                    "description": ln,
                    "gender": "Female",
                    "age": "adult",
                    "canonical_outfits": c_out,
                })
        elif "character-male" in low or low == "male.txt":
            m_outfits = dir_male_outfits.get(fp.parent, [])
            for idx, ln in enumerate(lines):
                key = ("male", ln.strip().lower())
                if key in seen_chars:
                    continue
                seen_chars.add(key)
                c_out = [m_outfits[idx]] if idx < len(m_outfits) else []
                bundle["characters"].append({
                    "id": f"{u_path.name}:{fp.parent.name}:M:{idx}",
                    "description": ln,
                    "gender": "Male",
                    "age": "adult",
                    "canonical_outfits": c_out,
                })

    return bundle


# ---------------------------------------------------------------------------
# 4. Duo / Multi-Character Interactions Bank (Ported from Wildcard-GPT combo_core.py)
# ---------------------------------------------------------------------------

DUO_INTERACTIONS_BANK: dict[str, list[str]] = {
    "Action / Combat (Back-to-Back)": [
        "fighting back to back against overwhelming odds in perfect sync",
        "unleashing a combined assault together with dynamic motion and energy",
        "leaping into action side by side in a high-stakes confrontation",
        "clashing in a dramatic mid-air duel with sparks and kinetic tension",
    ],
    "Heroic / Iconic Partners (Camaraderie)": [
        "sharing a confident side-by-side hero pose as iconic partners, warm camaraderie",
        "standing shoulder to shoulder with resolute expressions and commanding presence",
        "planning their next move together in a tense atmospheric moment",
    ],
    "Romantic / Sensual / Glamour": [
        "locked in a dramatic passionate embrace, intimate eye contact and soft tension",
        "sharing a playful glamorous boudoir pose with confident alluring smiles",
        "standing close together in an intimate sensual composition, subtle touch",
    ],
    "Human + Creature Companion": [
        "standing in calm mutual trust beside the majestic creature companion, an unbreakable bond",
        "unleashing a combined assault together, human courage and beast fury as one",
    ],
    "Human + Vehicle": [
        "posing proudly beside the iconic vehicle, rider and machine in perfect harmony",
        "racing at full throttle through dramatic scenery, dynamic speed and motion",
    ],
}


# ---------------------------------------------------------------------------
# 5. Deterministic Krea2 Compiler Helpers
# ---------------------------------------------------------------------------


def estimate_qwen_tokens(text: str) -> int:
    """Estimates Qwen3VL-4B token count for Krea2."""
    if not text or not text.strip():
        return 0
    parts = re.findall(r"\b\w+\b|[^\s\w]", text)
    count = 0
    for part in parts:
        if len(part) <= 8:
            count += 1
        else:
            count += (len(part) + 5) // 6
    return count


def get_headroom_status(char_count: int) -> str:
    if char_count < 500:
        return "short"
    if char_count <= KREA2_LONG_PROMPT_CHARS:
        return "optimal"
    if char_count <= KREA2_VERY_LONG_PROMPT_CHARS:
        return "warning"
    return "critical"


@dataclass(frozen=True)
class CharacterSlotData:
    """Structured representation of a single character unit (Primary or Secondary)."""
    slot_role: str = "Primary"  # "Primary" or "Secondary"
    gender: str = "Female"  # "Female", "Male", "Creature"
    character_desc: str = ""
    anatomy_desc: str = ""
    outfit_desc: str = ""
    individual_action: str = ""
    outfit_link_mode: str = "Canonical (1:1 Strict)"
    occlusion_report: OutfitOcclusionReport | None = None
    theme_or_universe: str = ""
    character_id: str = ""

    def format_character_block(self, encapsulate_subparts: bool = False) -> str:
        """Formats the character + filtered anatomy + outfit for Krea2."""
        parts: list[str] = []
        if self.character_desc.strip():
            parts.append(self.character_desc.strip().rstrip(".,"))
        if self.anatomy_desc.strip():
            parts.append(self.anatomy_desc.strip().rstrip(".,"))
        if self.outfit_desc.strip():
            clean_o = clean_outfit_prefix(self.outfit_desc)
            if clean_o:
                if is_nude_outfit(clean_o):
                    parts.append(clean_o)
                else:
                    parts.append(f"wearing {clean_o}")
        if not parts:
            return ""
        if encapsulate_subparts:
            return " ".join(f"({p})" for p in parts)
        return ", ".join(parts)


@dataclass(frozen=True)
class SceneStageData:
    """Structured representation of the scene stage (Style, Action/Interaction, Environment, Lighting, Camera)."""
    style_desc: str = ""
    action_desc: str = ""
    environment_desc: str = ""
    lighting_desc: str = ""
    camera_desc: str = ""
    theme_or_universe: str = ""


def _deduplicate_comma_clauses(text: str) -> str:
    """Removes duplicate comma-separated clauses case-insensitively while preserving order."""
    if not text:
        return ""
    clauses = _split_clauses_outside_parens(text)
    seen: set[str] = set()
    kept: list[str] = []
    for cl in clauses:
        key = cl.lower().strip(". ")
        if key and key not in seen:
            seen.add(key)
            kept.append(cl)
    return ", ".join(kept)


ENSEMBLE_SPATIAL_LAYOUT_PRESETS: dict[str, dict[str, Any]] = {
    "Left / Right Split (Duo)": {
        "hint": "composed with the primary subject on the left and the secondary subject on the right",
        "regions": [
            {"x1": 0.02, "y1": 0.05, "x2": 0.52, "y2": 0.96, "weight": 1.0, "label": "Character 1 (Left)"},
            {"x1": 0.48, "y1": 0.05, "x2": 0.98, "y2": 0.96, "weight": 1.0, "label": "Character 2 (Right)"},
        ],
    },
    "Left / Center / Right (Trio)": {
        "hint": "three-subject composition with the first subject on the left, the second in the center, and the third on the right",
        "regions": [
            {"x1": 0.02, "y1": 0.08, "x2": 0.36, "y2": 0.96, "weight": 1.0, "label": "Character 1 (Left)"},
            {"x1": 0.32, "y1": 0.04, "x2": 0.68, "y2": 0.98, "weight": 1.0, "label": "Character 2 (Center)"},
            {"x1": 0.64, "y1": 0.08, "x2": 0.98, "y2": 0.96, "weight": 1.0, "label": "Character 3 (Right)"},
        ],
    },
    "Center Hero / Flanking Duo": {
        "hint": "heroic composition with the lead character centered in the foreground flanked by two companions on the left and right",
        "regions": [
            {"x1": 0.28, "y1": 0.03, "x2": 0.72, "y2": 0.98, "weight": 1.1, "label": "Character 1 (Center Hero)"},
            {"x1": 0.02, "y1": 0.14, "x2": 0.34, "y2": 0.94, "weight": 0.95, "label": "Character 2 (Left Flank)"},
            {"x1": 0.66, "y1": 0.14, "x2": 0.98, "y2": 0.94, "weight": 0.95, "label": "Character 3 (Right Flank)"},
        ],
    },
    "Foreground / Midground / Background": {
        "hint": "layered depth composition with the first subject in the foreground, the second in the midground, and the third in the background",
        "regions": [
            {"x1": 0.06, "y1": 0.20, "x2": 0.56, "y2": 0.98, "weight": 1.05, "label": "Character 1 (Foreground)"},
            {"x1": 0.42, "y1": 0.12, "x2": 0.90, "y2": 0.88, "weight": 1.0, "label": "Character 2 (Midground)"},
            {"x1": 0.18, "y1": 0.03, "x2": 0.82, "y2": 0.55, "weight": 0.9, "label": "Character 3 (Background)"},
        ],
    },
    "Triangle Combat Stance": {
        "hint": "dynamic triangular combat formation with three distinct figures in coordinated action",
        "regions": [
            {"x1": 0.25, "y1": 0.04, "x2": 0.75, "y2": 0.68, "weight": 1.0, "label": "Character 1 (Apex)"},
            {"x1": 0.03, "y1": 0.25, "x2": 0.48, "y2": 0.98, "weight": 1.0, "label": "Character 2 (Left Base)"},
            {"x1": 0.52, "y1": 0.25, "x2": 0.97, "y2": 0.98, "weight": 1.0, "label": "Character 3 (Right Base)"},
        ],
    },
    "Back-to-Back Trio": {
        "hint": "three allies standing back to back in a defensive circle facing outward",
        "regions": [
            {"x1": 0.30, "y1": 0.05, "x2": 0.70, "y2": 0.97, "weight": 1.0, "label": "Character 1 (Center Vanguard)"},
            {"x1": 0.04, "y1": 0.10, "x2": 0.42, "y2": 0.95, "weight": 1.0, "label": "Character 2 (Left Guard)"},
            {"x1": 0.58, "y1": 0.10, "x2": 0.96, "y2": 0.95, "weight": 1.0, "label": "Character 3 (Right Guard)"},
        ],
    },
    "Duo + Boss Threat": {
        "hint": "two foreground heroes confronting a towering threat looming in the upper background",
        "regions": [
            {"x1": 0.04, "y1": 0.32, "x2": 0.46, "y2": 0.98, "weight": 1.0, "label": "Character 1 (Left Hero)"},
            {"x1": 0.54, "y1": 0.32, "x2": 0.96, "y2": 0.98, "weight": 1.0, "label": "Character 2 (Right Hero)"},
            {"x1": 0.15, "y1": 0.02, "x2": 0.85, "y2": 0.65, "weight": 1.1, "label": "Character 3 (Looming Boss)"},
        ],
    },
    "Top / Bottom Split": {
        "hint": "vertical split composition with the first subject in the upper half and the second in the lower half",
        "regions": [
            {"x1": 0.05, "y1": 0.03, "x2": 0.95, "y2": 0.52, "weight": 1.0, "label": "Region 1 (Top)"},
            {"x1": 0.05, "y1": 0.48, "x2": 0.95, "y2": 0.97, "weight": 1.0, "label": "Region 2 (Bottom)"},
        ],
    },
    "Four Quadrants": {
        "hint": "four-quadrant spatial composition",
        "regions": [
            {"x1": 0.03, "y1": 0.03, "x2": 0.51, "y2": 0.51, "weight": 1.0, "label": "Region 1 (Top-Left)"},
            {"x1": 0.49, "y1": 0.03, "x2": 0.97, "y2": 0.51, "weight": 1.0, "label": "Region 2 (Top-Right)"},
            {"x1": 0.03, "y1": 0.49, "x2": 0.51, "y2": 0.97, "weight": 1.0, "label": "Region 3 (Bottom-Left)"},
            {"x1": 0.49, "y1": 0.49, "x2": 0.97, "y2": 0.97, "weight": 1.0, "label": "Region 4 (Bottom-Right)"},
        ],
    },
}


def _compute_instance_anchor(
    char1: CharacterSlotData | None,
    char2: CharacterSlotData | None,
    char3: CharacterSlotData | None = None,
) -> str:
    """Computes the top-level subject count anchor outside parentheses for Qwen3VL-4B."""
    active_slots = [
        c
        for c in (char1, char2, char3)
        if c and (c.character_desc.strip() or c.outfit_desc.strip() or c.anatomy_desc.strip())
    ]

    def _gender_noun(g: str) -> str:
        gl = g.lower()
        if gl == "female":
            return "1 woman"
        if gl == "male":
            return "1 man"
        if gl == "creature":
            return "1 creature"
        return "1 character"

    if len(active_slots) == 3:
        genders = [c.gender.lower() for c in active_slots]
        f_count = sum(1 for g in genders if g == "female")
        m_count = sum(1 for g in genders if g == "male")
        if f_count == 3:
            return "3 women"
        if m_count == 3:
            return "3 men"
        if f_count == 2 and m_count == 1:
            return "3 characters, 2 women and 1 man"
        if f_count == 1 and m_count == 2:
            return "3 characters, 1 woman and 2 men"
        return "3 characters"

    if len(active_slots) == 2:
        g1 = active_slots[0].gender.lower()
        g2 = active_slots[1].gender.lower()
        if g1 == "female" and g2 == "female":
            return "2 women"
        if g1 == "male" and g2 == "male":
            return "2 men"
        if (g1 == "female" and g2 == "male") or (g1 == "male" and g2 == "female"):
            return "2 characters, a woman and a man"
        return "2 characters"

    if len(active_slots) == 1:
        return _gender_noun(active_slots[0].gender)
    return ""


def _wrap_parens(text: str) -> str:
    """Wraps `text` in a single outer pair of parentheses without double-wrapping existing matching parens."""
    s = text.strip()
    if not s:
        return ""
    if s.startswith("(") and s.endswith(")"):
        depth = 0
        enclosed_whole = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    enclosed_whole = False
                    break
        if enclosed_whole and depth == 0:
            return s
    return f"({s})"


def assemble_krea2_structured_prompt(
    *,
    char1: CharacterSlotData | None,
    char2: CharacterSlotData | None = None,
    char3: CharacterSlotData | None = None,
    companion_or_prop: str = "",
    spatial_layout_hint: str = "",
    stage: SceneStageData | None = None,
    policy: str = "scoped (Parentheses Blocks + Count Anchor)",
    separate_parentheses_per_facet: bool = True,
    include_count_anchor: bool = True,
    custom_prefix: str = "",
    custom_suffix: str = "",
) -> tuple[str, dict[str, Any]]:
    """
    Assembles the final Krea2 (Qwen3VL-4B) prompt according to the user's exact specification
    and the selected Krea2CompilerV2 policy:

    Structure when `separate_parentheses_per_facet=True` (User's exact structure):
      Solo:
        [count_anchor], (style), (character_1), [(character_1_anatomy)], (wearing character_1_outfit),
        (character_1_action), (in environment), (lighting), (camera).
      Duo / Trio:
        [count_anchor], (style), (character_1), [(character_1_anatomy)], (wearing character_1_outfit),
        (character_2), [(character_2_anatomy)], (wearing character_2_outfit),
        [(character_3), (character_3_anatomy), (wearing character_3_outfit)],
        [(companion_or_prop)], (shared_action), (in environment), (lighting), (camera).

    Structure when `policy` is `balanced`, `compact`, or `rich`:
      Uses Krea2CompilerV2 linear semantic ordering with deduplication.
    """
    pol_low = policy.lower()
    is_scoped = "scoped" in pol_low
    is_compact = "compact" in pol_low
    is_rich = "rich" in pol_low

    def _has_slot(slot: CharacterSlotData | None) -> bool:
        return bool(slot and (slot.character_desc.strip() or slot.outfit_desc.strip() or slot.anatomy_desc.strip()))

    has_c1 = _has_slot(char1)
    has_c2 = _has_slot(char2)
    has_c3 = _has_slot(char3)
    active_chars = [c for c in (char1, char2, char3) if _has_slot(c)]
    multi_char = len(active_chars) >= 2
    prop_str = companion_or_prop.strip().rstrip(".,")
    layout_str = spatial_layout_hint.strip().rstrip(".,")

    style_str = (stage.style_desc.strip().rstrip(".") if stage and stage.style_desc else "")
    env_str = (stage.environment_desc.strip().rstrip(".") if stage and stage.environment_desc else "")
    light_str = (stage.lighting_desc.strip().rstrip(".") if stage and stage.lighting_desc else "")
    cam_str = (stage.camera_desc.strip().rstrip(".") if stage and stage.camera_desc else "")
    stage_action = (stage.action_desc.strip().rstrip(".") if stage and stage.action_desc else "")

    # Determine action string for Solo vs Duo/Trio
    if multi_char:
        if stage_action:
            action_str = stage_action
        else:
            acts = [
                a.strip().rstrip(".")
                for a in (
                    char1.individual_action if has_c1 and char1 else "",
                    char2.individual_action if has_c2 and char2 else "",
                    char3.individual_action if has_c3 and char3 else "",
                )
                if a and a.strip()
            ]
            action_str = ", ".join(acts)
    else:
        only_c = active_chars[0] if active_chars else None
        solo_act = only_c.individual_action.strip().rstrip(".") if only_c and only_c.individual_action else ""
        action_str = solo_act or stage_action

    if is_compact and env_str:
        env_clauses = _split_clauses_outside_parens(env_str)
        if env_clauses:
            env_str = env_clauses[0].strip()

    if env_str and not re.match(r"^(?:in|inside|at|on|amidst|within|under|across|beneath|outside|above|along|through|around|beside)\b", env_str, flags=re.I):
        env_formatted = f"in {env_str}"
    else:
        env_formatted = env_str

    anchor = _compute_instance_anchor(char1, char2, char3) if include_count_anchor else ""

    def _append_char_chunks(target_chunks: list[str], slot: CharacterSlotData | None) -> None:
        if not _has_slot(slot) or slot is None:
            return
        if separate_parentheses_per_facet:
            if slot.character_desc.strip():
                target_chunks.append(_wrap_parens(slot.character_desc.strip().rstrip(".,")))
            if slot.anatomy_desc.strip():
                target_chunks.append(_wrap_parens(slot.anatomy_desc.strip().rstrip(".,")))
            if slot.outfit_desc.strip():
                c_out = clean_outfit_prefix(slot.outfit_desc)
                if c_out:
                    prefix_w = "" if is_nude_outfit(c_out) else "wearing "
                    target_chunks.append(_wrap_parens(f"{prefix_w}{c_out}"))
        else:
            c_block = slot.format_character_block(encapsulate_subparts=False)
            if c_block:
                target_chunks.append(_wrap_parens(c_block))

    if is_scoped:
        chunks: list[str] = []
        if custom_prefix.strip():
            chunks.append(_wrap_parens(custom_prefix.strip().rstrip(".")))

        # 1. (style)
        if style_str:
            if not re.match(r"^render\s+style\s*:", style_str, flags=re.I):
                chunks.append(_wrap_parens(f"Render Style: {style_str}"))
            else:
                chunks.append(_wrap_parens(style_str))

        # 2. Character blocks
        if len(active_chars) <= 1:
            if active_chars:
                _append_char_chunks(chunks, active_chars[0])
            if prop_str:
                chunks.append(_wrap_parens(f"accompanied by {prop_str}"))
            if action_str:
                chunks.append(_wrap_parens(action_str))
        else:
            for c_slot in active_chars:
                _append_char_chunks(chunks, c_slot)
            if prop_str:
                chunks.append(_wrap_parens(f"accompanied by {prop_str}"))
            if layout_str:
                chunks.append(_wrap_parens(layout_str))
            if action_str:
                chunks.append(_wrap_parens(action_str))

        # 4. (environment)
        if env_formatted:
            chunks.append(_wrap_parens(env_formatted))

        # 5. (lighting)
        if light_str:
            chunks.append(_wrap_parens(light_str))

        # 6. (camera)
        if cam_str:
            chunks.append(_wrap_parens(cam_str))

        if custom_suffix.strip():
            chunks.append(_wrap_parens(custom_suffix.strip().rstrip(".")))

        body = " ".join(chunks)
        final_prompt = f"{anchor}, {body}" if (anchor and body) else (body or anchor)
    else:
        # Linear Krea2CompilerV2 ordering (balanced, compact, rich)
        # Deduplicate stage clauses separately so shared traits across distinct characters are preserved.
        linear_parts: list[str] = []
        if custom_prefix.strip():
            linear_parts.append(custom_prefix.strip().rstrip(".,"))
        if anchor:
            linear_parts.append(anchor)
        for idx, c_slot in enumerate(active_chars):
            c_block = _deduplicate_comma_clauses(c_slot.format_character_block(encapsulate_subparts=False))
            if not c_block:
                continue
            if idx == 0:
                linear_parts.append(c_block)
            elif idx == 1:
                linear_parts.append(f"accompanied by {c_block}")
            else:
                linear_parts.append(f"and {c_block}")

        stage_parts: list[str] = []
        if prop_str:
            stage_parts.append(f"with {prop_str}")
        if layout_str:
            stage_parts.append(layout_str)
        if action_str:
            stage_parts.append(action_str)
        if cam_str:
            stage_parts.append(cam_str)
        if env_formatted:
            stage_parts.append(env_formatted)
        if style_str:
            stage_parts.append(style_str)
        if light_str:
            stage_parts.append(light_str)
        if is_rich:
            stage_parts.append("masterpiece, ultra-detailed, sharp focus, high dynamic range")
        if custom_suffix.strip():
            stage_parts.append(custom_suffix.strip().rstrip(".,"))

        dedup_stage = _deduplicate_comma_clauses(", ".join(p for p in stage_parts if p))
        if dedup_stage:
            linear_parts.append(dedup_stage)
        final_prompt = ", ".join(p for p in linear_parts if p)

    # Normalize spacing and terminating punctuation (match Krea2CompilerV2: append period if not ending in . ! ? ")
    final_prompt = _SPACE_RE.sub(" ", unicodedata.normalize("NFC", final_prompt)).strip()
    final_prompt = _BEFORE_PUNCTUATION_RE.sub(r"\1", final_prompt)
    final_prompt = _REPEATED_COMMA_RE.sub(",", final_prompt)
    final_prompt = _REPEATED_DOT_RE.sub(".", final_prompt)
    if final_prompt and not final_prompt.endswith((".", "!", "?", '"')):
        final_prompt += "."

    tokens_est = estimate_qwen_tokens(final_prompt)
    n_active = len(active_chars)
    mode_label = "Trio / Ensemble" if n_active >= 3 else ("Duo / Interaction" if n_active == 2 else "Solo")
    stats = {
        "compiler_version": KREA2_COMPILER_VERSION,
        "policy": policy,
        "mode": mode_label,
        "chars": len(final_prompt),
        "words": len(final_prompt.split()),
        "qwen3vl_tokens_estimated": tokens_est,
        "headroom_status": get_headroom_status(len(final_prompt)),
        "char_1_occlusion": char1.occlusion_report.reason_summary if (char1 and char1.occlusion_report) else "N/A",
        "char_2_occlusion": char2.occlusion_report.reason_summary if (char2 and char2.occlusion_report) else "N/A",
        "char_3_occlusion": char3.occlusion_report.reason_summary if (char3 and char3.occlusion_report) else "N/A",
    }
    return final_prompt, stats
