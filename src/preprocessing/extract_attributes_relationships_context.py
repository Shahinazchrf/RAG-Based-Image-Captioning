"""Enrich each split's metadata.json with attributes, relationships, and context."""

from __future__ import annotations

import json
import re
from pathlib import Path

DATA_DIR = Path("data/processed")
SPLITS = ["knowledge_base", "validation", "test"]

# ---------------------------------------------------------------------------
# Vocabulary (compiled once)
# ---------------------------------------------------------------------------

ADJECTIVES = [
    "light brown", "dark brown", "bright red", "dark blue", "light blue",
    "black", "white", "red", "blue", "green", "yellow", "brown", "orange",
    "pink", "purple", "gray", "grey", "golden", "silver", "wooden", "metal",
    "plastic", "glass", "old", "young", "small", "large", "big", "little",
    "tall", "short", "long", "wet", "dry", "clean", "dirty", "empty", "full",
    "open", "closed", "broken", "shiny", "striped", "spotted", "plain",
    "round", "square", "thin", "thick", "fat", "fluffy", "furry",
    "calm", "busy", "crowded", "quiet", "colorful",
]
# Pre-compiled: adjective as a word
ADJ_WORD_RE = {a: re.compile(rf"\b{re.escape(a)}\b") for a in ADJECTIVES}

SCENE_KEYWORDS = [
    ("beach", ["beach", "sand", "ocean", "sea", "shore", "wave"]),
    ("street", ["street", "road", "sidewalk", "highway", "crosswalk", "intersection"]),
    ("kitchen", ["kitchen", "counter", "stove", "oven", "microwave"]),
    ("bathroom", ["bathroom", "toilet", "shower", "sink", "bathtub"]),
    ("bedroom", ["bedroom", "bed", "pillow", "blanket"]),
    ("restaurant", ["restaurant", "cafe", "menu"]),
    ("field", ["field", "grass", "meadow", "pasture"]),
    ("forest", ["forest", "tree", "woods", "jungle"]),
    ("mountain", ["mountain", "hill", "cliff", "peak"]),
    ("water", ["river", "lake", "water", "pond", "boat", "dock"]),
    ("city", ["city", "building", "skyscraper", "downtown"]),
    ("park", ["park", "playground", "bench"]),
    ("airport", ["airport", "airplane", "runway"]),
    ("snow", ["snow", "ski", "ice", "winter"]),
    ("farm", ["farm", "barn", "cow", "sheep", "horse"]),
]

INDOOR_OBJECTS = {
    "bed", "couch", "tv", "toilet", "sink", "oven", "microwave",
    "refrigerator", "dining table", "book", "laptop", "keyboard",
    "remote", "cell phone", "toothbrush", "vase", "clock",
}
OUTDOOR_OBJECTS = {
    "car", "bus", "truck", "train", "airplane", "boat", "motorcycle",
    "bicycle", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench",
}

# Compiled semantic patterns
_SEM_PATTERNS = [
    (re.compile(r"\b(riding|rides|rode)\b"), "riding"),
    (re.compile(r"\b(holding|holds|held)\b"), "holding"),
    (re.compile(r"\b(sitting|sits)\s+(?:on|in|at)\b"), "sitting_on"),
    (re.compile(r"\b(standing|stands)\s+(?:on|in|next to|near)\b"), "standing_on"),
    (re.compile(r"\b(eating|eats)\b"), "eating"),
    (re.compile(r"\b(drinking|drinks)\b"), "drinking"),
    (re.compile(r"\b(looking|looks)\b"), "looking_at"),
    (re.compile(r"\b(next to|beside|near)\b"), "next_to"),
    (re.compile(r"\b(behind)\b"), "behind"),
    (re.compile(r"\b(in front of)\b"), "in_front_of"),
    (re.compile(r"\b(above|over)\b"), "above"),
    (re.compile(r"\b(below|under|underneath)\b"), "below"),
    (re.compile(r"\b(inside|in)\b"), "inside"),
    (re.compile(r"\b(on top of|on)\b"), "on"),
]

_NIGHT_RE = re.compile(r"\b(night|dark|midnight)\b")
_SUNSET_RE = re.compile(r"\b(sunset|sunrise|dusk|dawn)\b")
_DAY_RE = re.compile(r"\b(morning|afternoon|daytime|day|sunny|clear)\b")
_WS_RE = re.compile(r"\s+")


def _clean(text: str) -> str:
    return _WS_RE.sub(" ", str(text).lower()).strip()


def _object_word_re(name: str) -> re.Pattern:
    return re.compile(rf"\b{re.escape(name)}\b")


def _extract_attributes(objects: list[dict], captions: list[str]) -> dict:
    text = _clean(" ".join(captions))
    if not text:
        return {}
    attributes: dict[str, list[str]] = {}
    for obj in objects:
        name = (obj.get("name") or "").lower().strip()
        if not name:
            continue
        name_re = _object_word_re(name)
        if not name_re.search(text):
            continue
        found: list[str] = []
        # direct "adj name"
        for adj in ADJECTIVES:
            if re.search(rf"\b{re.escape(adj)}\s+{re.escape(name)}", text):
                found.append(adj)
        if not found:
            # fallback: adj within ±40 chars of a name mention
            name_starts = [m.start() for m in name_re.finditer(text)]
            for adj, adj_re in ADJ_WORD_RE.items():
                for pos in name_starts:
                    window = text[max(0, pos - 40): pos + len(name) + 40]
                    if adj_re.search(window):
                        found.append(adj)
                        break
        if found:
            seen = set()
            attributes[name] = [a for a in found if not (a in seen or seen.add(a))]
    return attributes


def _bbox_center(bbox: list[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def _spatial_relations(objects: list[dict], image_w: int, image_h: int) -> list[dict]:
    rels: list[dict] = []
    boxes = [
        (o.get("name", "").lower(), o["bbox"])
        for o in objects
        if o.get("bbox") and len(o["bbox"]) == 4
    ]
    for i, (name_a, bb_a) in enumerate(boxes):
        ax1, ay1, ax2, ay2 = bb_a
        acx, acy = _bbox_center(bb_a)
        for j, (name_b, bb_b) in enumerate(boxes):
            if i == j or name_a == name_b:
                continue
            bx1, by1, bx2, by2 = bb_b
            bcx, bcy = _bbox_center(bb_b)
            ix1, iy1 = max(ax1, bx1), max(ay1, by1)
            ix2, iy2 = min(ax2, bx2), min(ay2, by2)
            overlap = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
            if overlap / area_a > 0.5:
                rels.append({"subject": name_a, "relation": "inside", "object": name_b, "source": "spatial"})
                continue
            dx = (bcx - acx) / max(1, image_w)
            dy = (bcy - acy) / max(1, image_h)
            if abs(dx) > abs(dy):
                if dx > 0.10:
                    rels.append({"subject": name_a, "relation": "left_of", "object": name_b, "source": "spatial"})
                elif dx < -0.10:
                    rels.append({"subject": name_a, "relation": "right_of", "object": name_b, "source": "spatial"})
            else:
                if dy > 0.10:
                    rels.append({"subject": name_a, "relation": "above", "object": name_b, "source": "spatial"})
                elif dy < -0.10:
                    rels.append({"subject": name_a, "relation": "below", "object": name_b, "source": "spatial"})
            if abs(dx) < 0.10 and abs(dy) < 0.10:
                rels.append({"subject": name_a, "relation": "near", "object": name_b, "source": "spatial"})
    return rels


def _semantic_relations(captions: list[str], objects: list[dict]) -> list[dict]:
    text = _clean(" ".join(captions))
    if not text:
        return []
    names = sorted({(o.get("name") or "").lower() for o in objects if o.get("name")})
    if not names:
        return []
    name_res = {n: _object_word_re(n) for n in names}

    rels: list[dict] = []
    for pattern, relation in _SEM_PATTERNS:
        for match in pattern.finditer(text):
            start = max(0, match.start() - 40)
            end = min(len(text), match.end() + 40)
            window = text[start:end]
            found = [n for n in names if name_res[n].search(window)]
            if len(found) >= 2:
                rels.append({"subject": found[0], "relation": relation, "object": found[1], "source": "caption"})
            elif len(found) == 1:
                rels.append({"subject": found[0], "relation": relation, "object": None, "source": "caption"})

    seen = set()
    out = []
    for r in rels:
        key = (r["subject"], r["relation"], r["object"], r["source"])
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def _context(captions: list[str], objects: list[dict]) -> dict:
    text = _clean(" ".join(captions))
    names = {(o.get("name") or "").lower() for o in objects if o.get("name")}

    indoor_score = len(names & INDOOR_OBJECTS)
    outdoor_score = len(names & OUTDOOR_OBJECTS)
    if indoor_score > outdoor_score:
        indoor_outdoor = "indoor"
    elif outdoor_score > indoor_score:
        indoor_outdoor = "outdoor"
    else:
        indoor_outdoor = "unknown"

    scene_type = None
    for label, keywords in SCENE_KEYWORDS:
        if any(k in text for k in keywords):
            scene_type = label
            break

    if _NIGHT_RE.search(text):
        time_of_day = "night"
    elif _SUNSET_RE.search(text):
        time_of_day = "sunset"
    elif _DAY_RE.search(text):
        time_of_day = "day"
    else:
        time_of_day = "unknown"

    return {
        "indoor_outdoor": indoor_outdoor,
        "scene_type": scene_type,
        "time_of_day": time_of_day,
    }


def enrich_split(split: str) -> dict:
    metadata_path = DATA_DIR / split / "metadata.json"
    with open(metadata_path, "r") as f:
        records = json.load(f)

    enriched = total_rel = total_attr = with_ctx = 0

    for rec in records:
        objects = rec.get("objects", []) or []
        captions = rec.get("captions", []) or []
        w = int(rec.get("width", 1) or 1)
        h = int(rec.get("height", 1) or 1)

        attributes = _extract_attributes(objects, captions)
        relations = _semantic_relations(captions, objects) + _spatial_relations(objects, w, h)
        context = _context(captions, objects)

        rec["attributes"] = attributes
        rec["relationships"] = relations
        rec["context"] = context

        enriched += 1
        if attributes:
            total_attr += 1
        if relations:
            total_rel += 1
        if context["scene_type"] or context["indoor_outdoor"] != "unknown":
            with_ctx += 1

    with open(metadata_path, "w") as f:
        json.dump(records, f, indent=2)

    print(f"\n[{split}]")
    print(f"  records enriched   : {enriched}")
    print(f"  with attributes    : {total_attr}")
    print(f"  with relationships : {total_rel}")
    print(f"  with context       : {with_ctx}")
    print(f"  saved -> {metadata_path}")

    return {"split": split, "records": enriched,
            "with_attributes": total_attr,
            "with_relationships": total_rel,
            "with_context": with_ctx}


if __name__ == "__main__":
    summary = [enrich_split(s) for s in SPLITS]
    print("\nDone.")
    print(json.dumps(summary, indent=2))