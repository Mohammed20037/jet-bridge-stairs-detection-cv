import base64
import json
import re
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from groq import Groq, APIConnectionError, APIStatusError, RateLimitError
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
)

import config
from logging_setup import get_logger

log = get_logger(__name__)

MODEL = config.GROQ_MODEL

PROMPT = """You are an expert aviation analyst reviewing GROUND-LEVEL airport gate footage.
The camera is at tarmac or gate level — you are looking AT the aircraft from the front, side, or slight angle. NOT from above.

You will receive 1-3 images: the full frame, a close-up of the aircraft, and/or a crop of the door/gate area.

CRITICAL FIRST CHECK: If the image does NOT contain an aircraft (airplane), set "aircraft_detected": false and use UNKNOWN/UNCLEAR for all other fields. Do NOT hallucinate an aircraft that is not present.

══ TASK 1 — AIRCRAFT BODY TYPE ══
From ground level, judge by:

WIDE-BODY (Boeing 747/767/777/787, Airbus A330/A340/A350/A380):
  • Very tall fuselage — dwarfs ground vehicles and people
  • Large multi-wheel main landing gear (4-wheel or 6-wheel bogies)
  • Huge engine diameter (nearly the height of a person)
  • Aircraft sits very high off the ground
  • Multiple door pairs along the fuselage

NARROW-BODY (Boeing 737/757, Airbus A319/A320/A321, Embraer E-jets):
  • More compact, lower profile fuselage
  • Smaller landing gear, smaller engines
  • Aircraft sits closer to ground
  • Fewer, smaller doors

══ TASK 2 — JET BRIDGE / BOARDING BRIDGE CONNECTION ══
CRITICAL: A jet bridge can appear in MANY ways from ground level:

  From the FRONT of aircraft:
    • Black accordion/bellows fabric hood around the forward door area
    • A gray or white metal arm/structure extending from the terminal to the door
    • The door area may look "capped" or covered by a dark flexible seal

  From the SIDE of aircraft:
    • An enclosed walkway with windows going from terminal building to aircraft door
    • The bridge attaches at the door — you'll see a connecting collar or sleeve
    • The door is not open to open air — it leads into the enclosed bridge

  Other clues it IS connected:
    • Service cables (red/orange/yellow hoses) running from terminal equipment near door
    • Ground crew standing near the door connection point
    • The door area appears blocked or funneled rather than open to sky

Answer YES if ANY of these signs are visible.
Answer NO ONLY when you can clearly SEE the aircraft door area AND there is no bridge structure attached to it.
Answer UNCLEAR if the door area is NOT visible in the frame at all — for example, if the image is an extreme close-up of the nose / engine / fuselage and the forward passenger door is cropped out of view. In that case you have no evidence either way, so UNCLEAR is the only correct answer. Do NOT default to NO just because you do not see a bridge — only answer NO when you can see the door and confirm no bridge.

══ TASK 3 — PASSENGER BOARDING STAIRS CONNECTION ══
Passenger boarding stairs (airstairs / mobile stairways) are portable staircases rolled up to
the aircraft door when no jet bridge is available. They are an ALTERNATIVE boarding method.

Signs stairs ARE CONNECTED:
  • A visible staircase physically touching or attached to the aircraft door sill
  • Passengers walking up/down portable metal steps to/from the aircraft
  • A mobile stair unit (commonly red, yellow, white, or orange) flush against the fuselage door
  • Steps leading directly from ground level up to an open aircraft door

Signs stairs are NOT CONNECTED:
  • No stair unit visible near any door
  • A jet bridge is connected instead (answer NO for stairs in that case)
  • Aircraft door is closed with no stair unit touching it

Answer YES only if boarding stairs physically touch or attach to an aircraft door.
Answer NO ONLY when you can clearly SEE the aircraft door area AND there are no stairs attached (or a jet bridge is used instead — in that case, NO for stairs).
Answer UNCLEAR if the door area is NOT visible in the frame (e.g., extreme close-up of nose / engine / fuselage with the door cropped out). Do NOT default to NO when the door is simply out of view.

Respond ONLY with valid JSON — no markdown, no extra text:
{
    "aircraft_detected": true | false,
    "aircraft_type": "WIDE-BODY" | "NARROW-BODY" | "UNKNOWN",
    "aircraft_type_confidence": <0.0-1.0>,
    "aircraft_model_guess": "<e.g., Boeing 737, Airbus A320, Embraer E175, or UNKNOWN>",
    "jet_bridge_connected": "YES" | "NO" | "UNCLEAR",
    "jet_bridge_confidence": <0.0-1.0>,
    "stairs_connected": "YES" | "NO" | "UNCLEAR",
    "stairs_confidence": <0.0-1.0>,
    "key_visual_clues": "<list what you saw: accordion seal, metal arm, stair unit, open door, engine size, gear size, fuselage height, etc.>",
    "reasoning": "<2-sentence conclusion explaining your evidence>"
}"""


# Exceptions worth retrying — transient network / rate-limit / 5xx errors.
# A 4xx other than 429 is a client mistake; don't retry that.
_RETRYABLE = (APIConnectionError, RateLimitError, TimeoutError)


def _is_retryable_status(exc: BaseException) -> bool:
    if isinstance(exc, _RETRYABLE):
        return True
    if isinstance(exc, APIStatusError):
        # Retry 5xx and 429; do not retry other 4xx
        status = getattr(exc, "status_code", None)
        return status is not None and (status >= 500 or status == 429)
    return False


class GroqAnalyzer:
    def __init__(self, api_key: str):
        self.client = Groq(api_key=api_key, timeout=config.GROQ_TIMEOUT_S)
        log.info("GroqAnalyzer init (key_prefix=%s, model=%s)", api_key[:8], MODEL)

    def _encode(self, frame: np.ndarray, max_side: int = config.IMAGE_MAX_SIDE) -> str:
        # No sharpening filter: the previous 3x3 sharpen kernel produced
        # ringing artifacts on edges and dimmed distant structures, which
        # hurt jet-bridge recall on wide gate shots. Vision LLMs work best
        # on clean, natural JPEGs.
        h, w = frame.shape[:2]
        if max(h, w) > max_side:
            scale = max_side / max(h, w)
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, config.JPEG_QUALITY])
        return base64.b64encode(buf).decode("utf-8")

    def _door_region_crop(self, frame: np.ndarray) -> Optional[np.ndarray]:
        h, w = frame.shape[:2]
        crop = frame[0:h, int(w * 0.3):w]
        return crop if crop.size > 0 else None

    def _aircraft_crop(self, frame: np.ndarray,
                       bbox: Optional[List[int]]) -> Optional[np.ndarray]:
        if bbox is None:
            return None
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        pad = 20
        x1 = max(0, x1 - pad); y1 = max(0, y1 - pad)
        x2 = min(w, x2 + pad); y2 = min(h, y2 + pad)
        crop = frame[y1:y2, x1:x2]
        return crop if crop.size > 0 else None

    def _call_groq(self, content: list) -> str:
        """Single Groq call wrapped with exponential-backoff retry.

        Retries on transient network / rate-limit / 5xx errors only.
        4xx (other than 429) bubble up immediately so we don't waste budget
        on a request the server will keep refusing.
        """

        @retry(
            reraise=True,
            stop=stop_after_attempt(config.GROQ_MAX_ATTEMPTS),
            wait=wait_exponential(
                multiplier=config.GROQ_RETRY_INITIAL_WAIT_S,
                max=config.GROQ_RETRY_MAX_WAIT_S,
            ),
            retry=retry_if_exception(_is_retryable_status),
            before_sleep=before_sleep_log(log, 30),  # log.WARNING == 30
        )
        def _do() -> str:
            resp = self.client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": content}],
                max_tokens=config.GROQ_MAX_TOKENS,
                temperature=config.GROQ_TEMPERATURE,
            )
            return resp.choices[0].message.content or ""

        return _do()

    def analyze_frame(self, frame: np.ndarray,
                      aircraft_bbox: Optional[List[int]] = None,
                      masked_aircraft: Optional[np.ndarray] = None,
                      door_region: Optional[np.ndarray] = None) -> Dict:
        content = []

        # Image 1: full frame (context)
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{self._encode(frame)}"}
        })

        # Image 2: segmented aircraft (background blurred) — best for body type
        if masked_aircraft is not None and masked_aircraft.size > 0:
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{self._encode(masked_aircraft)}"}
            })
        else:
            ac = self._aircraft_crop(frame, aircraft_bbox)
            if ac is not None and ac.shape[0] > 40 and ac.shape[1] > 40:
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{self._encode(ac)}"}
                })

        # Image 3: door region crop — best for jet bridge detection
        if door_region is not None and door_region.size > 0:
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{self._encode(door_region)}"}
            })
        else:
            dr = self._door_region_crop(frame)
            if dr is not None:
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{self._encode(dr)}"}
                })

        content.append({"type": "text", "text": PROMPT})

        raw = ""
        try:
            raw = self._call_groq(content)
            n_imgs = len([c for c in content if c["type"] == "image_url"])
            log.debug("Groq raw (n_imgs=%d): %s", n_imgs, raw[:400])
            parsed = self._parse_json(raw)
            if parsed is not None:
                log.info(
                    "Frame analysed: type=%s bridge=%s stairs=%s",
                    parsed.get("aircraft_type"),
                    parsed.get("jet_bridge_connected"),
                    parsed.get("stairs_connected"),
                )
                return parsed
        except Exception as exc:
            log.exception("Groq call failed after retries: %s", exc)
            return self._fallback(str(exc))

        log.warning("Groq returned no parseable JSON: %s", raw[:200])
        return self._fallback("No JSON in response")

    def _parse_json(self, raw: str) -> Optional[Dict]:
        """Extract the first useful JSON object from Groq's response.

        Tries (in order):
          1. Direct json.loads on the whole string.
          2. Greedy then non-greedy regex from the first '{'.
          3. Every '{' start position: walk to each later '}' and try.
          4. JSON array anywhere in the text.

        Returns None when nothing meaningful is found. An empty `{}` is
        treated as "nothing meaningful" so the analyzer's fallback can
        kick in instead of returning a dict with no aircraft fields.
        """

        def _useful(obj) -> bool:
            return isinstance(obj, dict) and len(obj) > 0

        # 1) Whole-string parse
        try:
            obj = json.loads(raw.strip())
            if isinstance(obj, list) and obj:
                first = obj[0]
                if _useful(first):
                    return first
            if _useful(obj):
                return obj
        except Exception:
            pass

        # 2) Greedy then non-greedy regex from the first '{'
        for pattern in (r"\{[\s\S]*\}", r"\{[\s\S]*?\}"):
            m = re.search(pattern, raw)
            if not m:
                continue
            try:
                obj = json.loads(m.group())
                if _useful(obj):
                    return obj
            except Exception:
                continue

        # 3) Try every '{' start position, paired with every later '}'.
        #    Largest candidates first so we prefer the most complete object.
        open_positions = [i for i, ch in enumerate(raw) if ch == "{"]
        close_positions = [i for i, ch in enumerate(raw) if ch == "}"]
        for start in open_positions:
            for end in reversed(close_positions):
                if end <= start:
                    continue
                candidate = raw[start:end + 1]
                try:
                    obj = json.loads(candidate)
                except Exception:
                    continue
                if _useful(obj):
                    return obj

        # 4) JSON array anywhere
        arr_m = re.search(r"\[[\s\S]*\]", raw)
        if arr_m:
            try:
                arr = json.loads(arr_m.group())
                if isinstance(arr, list) and arr and _useful(arr[0]):
                    return arr[0]
            except Exception:
                pass
        return None

    def _fallback(self, reason: str) -> Dict:
        return {
            "aircraft_detected": False,
            "aircraft_type": "UNKNOWN",
            "aircraft_type_confidence": 0.0,
            "aircraft_model_guess": "UNKNOWN",
            "jet_bridge_connected": "UNCLEAR",
            "jet_bridge_confidence": 0.0,
            "stairs_connected": "UNCLEAR",
            "stairs_confidence": 0.0,
            "key_visual_clues": "",
            "reasoning": f"Analysis error: {reason}",
        }

    @staticmethod
    def _resolve_connection(votes: Dict[str, int],
                            conf_sums: Dict[str, float],
                            pool_size: int) -> Tuple[str, float]:
        """Apply the three-rule weighted policy for a YES/NO/UNCLEAR question.

        Args:
            votes: count per label, e.g. {"YES": 2, "NO": 1, "UNCLEAR": 1}.
            conf_sums: SUM of confidences per label (not average — we divide here).
            pool_size: total frames the votes were drawn from.

        Returns:
            (winning_label, average_confidence_of_winner)
        """
        yes_c = votes.get("YES", 0)
        no_c = votes.get("NO", 0)
        avg_yes = conf_sums.get("YES", 0.0) / max(yes_c, 1)
        avg_no = conf_sums.get("NO", 0.0) / max(no_c, 1)
        yes_r = yes_c / pool_size if pool_size else 0.0
        no_r = no_c / pool_size if pool_size else 0.0

        # Rule 1 — overwhelming NO, AND those NOs are themselves confident.
        # The confidence gate exists because close-up frames where the door
        # area is not visible tend to vote NO at low confidence — those
        # "blind NOs" must not override a confident YES from a wide-shot
        # frame that actually sees the jet bridge.
        if (no_r >= config.VOTE_NO_DOMINANT_RATIO
                and yes_r < config.VOTE_NO_DOMINANT_MAX_YES_RATIO
                and avg_no >= config.VOTE_NO_DOMINANT_MIN_CONF):
            return "NO", avg_no

        # Rule 2 — high-confidence YES minority
        if yes_r >= config.VOTE_YES_MIN_RATIO and avg_yes >= config.VOTE_YES_MIN_AVG_CONF:
            return "YES", avg_yes

        # Rule 3 — isolated high-confidence YES with no NO votes
        if yes_c >= 1 and no_c == 0 and avg_yes >= config.VOTE_ISOLATED_YES_MIN_CONF:
            return "YES", avg_yes

        # Rule 4 — very confident YES beats a weaker NO majority.
        # If at least one frame clearly sees a jet bridge / stairs at high
        # confidence, and that confidence is well above the NO confidence,
        # trust the seeing frame over the blind ones.
        if (yes_c >= 1
                and avg_yes >= config.VOTE_HIGH_CONF_YES_OVERRIDE
                and avg_yes >= avg_no + config.VOTE_HIGH_CONF_YES_MARGIN):
            return "YES", avg_yes

        # Fallback — majority vote
        best = max(votes, key=votes.get)
        return best, conf_sums.get(best, 0.0) / max(votes.get(best, 1), 1)

    def aggregate(self, results: List[Dict]) -> Dict:
        if not results:
            return {
                "aircraft_present": False,
                "aircraft_present_ratio": 0.0,
                "aircraft_type": "UNKNOWN",
                "aircraft_type_confidence": 0.0,
                "aircraft_type_votes": {},
                "aircraft_type_consistency": 0,
                "jet_bridge_connected": "UNCLEAR",
                "jet_bridge_confidence": 0.0,
                "jet_bridge_votes": {},
                "jet_bridge_consistency": 0,
                "stairs_connected": "UNCLEAR",
                "stairs_confidence": 0.0,
                "stairs_votes": {},
                "stairs_consistency": 0,
                "aircraft_model_guess": "UNKNOWN",
                "frames_analyzed": 0,
                "key_visual_clues": "",
                "frame_results": [],
            }

        detected = [r for r in results if r.get("aircraft_detected")]
        aircraft_ratio = len(detected) / len(results)
        aircraft_present = aircraft_ratio >= config.AIRCRAFT_PRESENCE_THRESHOLD

        pool = detected if len(detected) >= 2 else results

        type_votes: Dict[str, int] = {}
        bridge_votes: Dict[str, int] = {}
        stairs_votes: Dict[str, int] = {}
        type_conf: Dict[str, float] = {}
        bridge_conf: Dict[str, float] = {}
        stairs_conf: Dict[str, float] = {}
        model_guesses: List[str] = []
        clues: List[str] = []

        def _safe_conf(value) -> float:
            """Coerce LLM-supplied confidence to a float in [0, 1].

            LLMs occasionally return strings, None, or out-of-range numbers
            despite the prompt's schema. Clamp instead of crashing.
            """
            try:
                v = float(value)
            except (TypeError, ValueError):
                return 0.0
            if v != v:  # NaN
                return 0.0
            return max(0.0, min(1.0, v))

        for r in pool:
            at = r.get("aircraft_type", "UNKNOWN") or "UNKNOWN"
            jb = r.get("jet_bridge_connected", "UNCLEAR") or "UNCLEAR"
            sc_lbl = r.get("stairs_connected", "UNCLEAR") or "UNCLEAR"
            type_votes[at] = type_votes.get(at, 0) + 1
            bridge_votes[jb] = bridge_votes.get(jb, 0) + 1
            stairs_votes[sc_lbl] = stairs_votes.get(sc_lbl, 0) + 1
            type_conf[at] = type_conf.get(at, 0.0) + _safe_conf(r.get("aircraft_type_confidence"))
            bridge_conf[jb] = bridge_conf.get(jb, 0.0) + _safe_conf(r.get("jet_bridge_confidence"))
            stairs_conf[sc_lbl] = stairs_conf.get(sc_lbl, 0.0) + _safe_conf(r.get("stairs_confidence"))
            g = r.get("aircraft_model_guess", "UNKNOWN")
            if g and g != "UNKNOWN" and isinstance(g, str):
                model_guesses.append(g)
            c = r.get("key_visual_clues", "")
            if isinstance(c, list):
                c = ", ".join(str(x) for x in c)
            if c:
                clues.append(str(c))

        best_type = max(type_votes, key=type_votes.get)
        n_type = type_votes[best_type]
        type_consistency = n_type / len(pool) if pool else 0
        if type_consistency < config.TYPE_CONSISTENCY_THRESHOLD:
            best_type = "UNKNOWN"

        n = len(pool)
        best_bridge, bridge_confidence = self._resolve_connection(bridge_votes, bridge_conf, n)
        best_stairs, stairs_confidence = self._resolve_connection(stairs_votes, stairs_conf, n)

        bridge_consistency = bridge_votes.get(best_bridge, 0) / n if n else 0
        stairs_consistency = stairs_votes.get(best_stairs, 0) / n if n else 0

        return {
            "aircraft_present":              aircraft_present,
            "aircraft_present_ratio":        round(aircraft_ratio, 2),
            "aircraft_type":                 best_type,
            "aircraft_type_confidence":      round(type_conf.get(best_type, 0) / max(n_type, 1), 2),
            "aircraft_type_votes":           type_votes,
            "aircraft_type_consistency":     round(type_consistency * 100),
            "jet_bridge_connected":          best_bridge,
            "jet_bridge_confidence":         round(bridge_confidence, 2),
            "jet_bridge_votes":              bridge_votes,
            "jet_bridge_consistency":        round(bridge_consistency * 100),
            "stairs_connected":              best_stairs,
            "stairs_confidence":             round(stairs_confidence, 2),
            "stairs_votes":                  stairs_votes,
            "stairs_consistency":            round(stairs_consistency * 100),
            "aircraft_model_guess":          (
                max(set(model_guesses), key=model_guesses.count)
                if model_guesses else "UNKNOWN"
            ),
            "frames_analyzed":               len(pool),
            "key_visual_clues":              " | ".join(str(c) for c in clues[:3]),
            "frame_results":                 results,
        }
