"""
NutriGuard Global - HMI Hackathon 2026
Lightweight WhatsApp/SMS nutrition coach with NutriBench CoT + RAG
Architecture: FastAPI → Redis → Ollama (llama3.2-vision + phi3.5) → ChromaDB
"""

import json
import re
import base64
import os
import logging
from typing import Dict, Any, List, Optional, Tuple

import requests
import redis
import ollama
from fastapi import FastAPI, Form, Request, HTTPException
from fastapi.responses import PlainTextResponse
from twilio.twiml.messaging_response import MessagingResponse
from chromadb import Client, Settings
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper()),
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("nutriguard")

app = FastAPI(title="NutriGuard Global", version="1.0.0")

# ─── Config ──────────────────────────────────────────────────────────────────

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
REDIS_TTL = int(os.getenv("REDIS_TTL_SECONDS", 7200))
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
VISION_MODEL = os.getenv("VISION_MODEL", "qwen3-vl:2b")
TEXT_MODEL = os.getenv("TEXT_MODEL", "qwen3-vl:2b")

TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID", "")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN", "")

# ─── Global Clients ───────────────────────────────────────────────────────────

r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)

chroma_client = Client(Settings(anonymized_telemetry=False))
rag_collection = chroma_client.get_or_create_collection(
    "nutriguard",
    metadata={"hnsw:space": "cosine"},
)
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# ─── Static Data ─────────────────────────────────────────────────────────────

_DATA_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(_DATA_DIR, "foods.json")) as f:
    FOODS: Dict[str, Dict[str, Dict[str, float]]] = json.load(f)

with open(os.path.join(_DATA_DIR, "conditions.json")) as f:
    _conditions_raw = json.load(f)
    CONDITIONS: Dict[str, Dict[str, float]] = {
        k: {nk: nv for nk, nv in v.items() if not nk.startswith("_")}
        for k, v in _conditions_raw.items()
        if not k.startswith("_")
    }
    SWAPS_LIBRARY: Dict[str, List[str]] = _conditions_raw.get("_swaps_library", {})
    SCORING_RULES = _conditions_raw.get("_scoring_rules", {})

# NutriBench chain-of-thought few-shot examples injected into every parse call
NUTRI_COT_EXAMPLES = """
=== NutriBench Chain-of-Thought Portion Estimation ===
Example 1: "2 slices bread"
  Step 1: 1 slice bread ≈ 25g carbs, 70 cal
  Step 2: 2 slices → 50g carbs, 140 cal
  Result: {"foods":[{"name":"bread","portion":"medium","carbs":50,"cal":140}]}

Example 2: "handful of ugali"
  Step 1: handful ≈ 100g cooked ugali → ~20g carbs, 88 cal
  Result: {"foods":[{"name":"ugali","portion":"small","carbs":20,"cal":88}]}

Example 3: "plate nshima with beans"
  Step 1: plate nshima ≈ 200g → 40g carbs, 180 cal
  Step 2: side of beans ≈ 100g → 10g carbs, 115 cal, 7g protein
  Result: {"foods":[{"name":"nshima","portion":"large","carbs":40,"cal":180},{"name":"beans","portion":"medium","carbs":10,"cal":115,"protein":7}]}

Example 4: "Fanta na chips"
  Step 1: 330ml Fanta → 39g sugar, 145 cal
  Step 2: chips/fries 150g → 35g carbs, 350 cal, 15g fat, 400mg sodium
  Result: {"foods":[{"name":"fanta","portion":"medium","carbs":39,"sugar":39,"cal":145},{"name":"chips","portion":"medium","carbs":35,"cal":350,"fat":15,"sodium":400}]}
"""

ONBOARDING_OPTIONS = {
    "1": ("zambia", "diabetes"),
    "2": ("zambia", "hypertension"),
    "3": ("kenya", "diabetes"),
    "4": ("kenya", "hypertension"),
    "5": ("kenya", "ckd"),
    "6": ("nigeria", "diabetes"),
    "7": ("ethiopia", "healthy"),
    "8": ("usa", "ckd"),
    "9": ("usa", "heart_disease"),
}

ONBOARDING_MSG = (
    "🌍 *NutriGuard Global* - Your AI nutrition coach!\n\n"
    "Choose your profile:\n"
    "1 → 🇿🇲 Zambia + Diabetes\n"
    "2 → 🇿🇲 Zambia + Hypertension\n"
    "3 → 🇰🇪 Kenya + Diabetes\n"
    "4 → 🇰🇪 Kenya + Hypertension\n"
    "5 → 🇰🇪 Kenya + CKD\n"
    "6 → 🇳🇬 Nigeria + Diabetes\n"
    "7 → 🇪🇹 Ethiopia + Healthy\n"
    "8 → 🇺🇸 USA + CKD\n"
    "9 → 🇺🇸 USA + Heart Disease\n\n"
    "Reply with a number (1-9)"
)

PORTION_FACTORS: Dict[str, float] = {
    "tiny": 0.4,
    "small": 0.65,
    "handful": 0.5,
    "half": 0.5,
    "medium": 1.0,
    "plate": 1.0,
    "large": 1.4,
    "big": 1.4,
    "full": 1.3,
    "two": 2.0,
    "double": 2.0,
}

# ─── RAG Setup ────────────────────────────────────────────────────────────────

def setup_rag() -> None:
    """
    Populate ChromaDB with NutriBench samples + local foods knowledge.
    Runs at startup; skips if collection already has documents.
    """
    if rag_collection.count() > 0:
        log.info("RAG collection already populated (%d docs), skipping.", rag_collection.count())
        return

    docs: List[str] = []
    ids: List[str] = []

    # Load NutriBench from HuggingFace (100 samples to stay lightweight)
    try:
        from datasets import load_dataset
        log.info("Loading NutriBench dataset from HuggingFace…")
        nutribench = load_dataset("dongx1997/NutriBench", split="train[:150]")
        for i, sample in enumerate(nutribench):
            desc = sample.get("description", sample.get("meal", ""))
            carbs = sample.get("carbs", sample.get("carbohydrates", 0))
            cals = sample.get("calories", sample.get("energy", 0))
            protein = sample.get("protein", 0)
            fat = sample.get("fat", sample.get("total_fat", 0))
            doc = (
                f"Meal: {desc} | "
                f"carbs: {carbs}g, calories: {cals}kcal, "
                f"protein: {protein}g, fat: {fat}g"
            )
            docs.append(doc)
            ids.append(f"nb_{i}")
        log.info("Loaded %d NutriBench samples.", len(docs))
    except Exception as exc:
        log.warning("NutriBench load failed (%s); using fallback data.", exc)
        fallback = [
            "Meal: plate of rice with beans | carbs: 70g, calories: 420kcal, protein: 18g, fat: 3g",
            "Meal: 2 chapati with egg | carbs: 55g, calories: 380kcal, protein: 14g, fat: 12g",
            "Meal: nshima and kapenta | carbs: 80g, calories: 560kcal, protein: 50g, fat: 5g",
            "Meal: jollof rice portion | carbs: 76g, calories: 380kcal, protein: 8g, fat: 6g",
            "Meal: injera with misir wat | carbs: 55g, calories: 330kcal, protein: 16g, fat: 5g",
        ]
        docs.extend(fallback)
        ids.extend([f"fb_{i}" for i in range(len(fallback))])

    # Add local foods knowledge
    for country, food_data in FOODS.items():
        for food_name, nutrients in food_data.items():
            if food_name.startswith("_"):
                continue
            nut_str = ", ".join(f"{k}: {v}" for k, v in nutrients.items())
            docs.append(f"{food_name} ({country}): {nut_str}")
            ids.append(f"local_{country}_{food_name}")

    # Batch embed & insert
    log.info("Embedding %d documents into ChromaDB…", len(docs))
    embeddings = embedder.encode(docs, show_progress_bar=False)
    rag_collection.add(
        documents=docs,
        embeddings=embeddings.tolist(),
        ids=ids,
    )
    log.info("RAG setup complete. Collection size: %d", rag_collection.count())


# ─── Nutrition Helpers ────────────────────────────────────────────────────────

def parse_rag_nutrients(doc: str) -> Dict[str, float]:
    """
    Extract numeric nutrient values from a RAG document string.
    Handles both 'key: Xg' and 'key: X' patterns.
    """
    nutrients: Dict[str, float] = {}
    patterns = [
        r"(calories|cal|energy)[:\s]+([0-9.]+)",
        r"(carbs|carbohydrates)[:\s]+([0-9.]+)",
        r"(protein)[:\s]+([0-9.]+)",
        r"(fat|total_fat)[:\s]+([0-9.]+)",
        r"(sodium)[:\s]+([0-9.]+)",
        r"(sugar)[:\s]+([0-9.]+)",
        r"(fiber)[:\s]+([0-9.]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, doc, re.IGNORECASE)
        if match:
            key = match.group(1).lower()
            # Normalise aliases
            key = {"calories": "cal", "energy": "cal", "carbohydrates": "carbs", "total_fat": "fat"}.get(key, key)
            try:
                nutrients[key] = float(match.group(2))
            except ValueError:
                pass
    return nutrients


def lookup_food_nutrients(food_name: str, country: str, portion: str) -> Dict[str, float]:
    """
    Exact static lookup → fuzzy fallback → RAG fallback.
    Returns nutrients scaled by portion factor.
    """
    factor = PORTION_FACTORS.get(portion.lower(), 1.0)
    name_lower = food_name.lower().replace(" ", "_")

    # 1. Exact country match
    base = FOODS.get(country, {}).get(name_lower)

    # 2. Try other countries
    if not base:
        for c_foods in FOODS.values():
            base = c_foods.get(name_lower)
            if base:
                break

    # 3. Partial match in country
    if not base:
        country_foods = FOODS.get(country, {})
        for key, val in country_foods.items():
            if name_lower in key or key in name_lower:
                base = val
                break

    if base:
        return {k: round(v * factor, 1) for k, v in base.items() if not k.startswith("_")}

    # 4. RAG fallback
    try:
        query = f"{food_name} {country} nutrients"
        results = rag_collection.query(query_texts=[query], n_results=1)
        if results["documents"] and results["documents"][0]:
            rag_nuts = parse_rag_nutrients(results["documents"][0][0])
            if rag_nuts:
                return {k: round(v * factor, 1) for k, v in rag_nuts.items()}
    except Exception as exc:
        log.debug("RAG lookup failed for %s: %s", food_name, exc)

    # 5. Generic unknown food estimate
    log.debug("No data found for '%s' (%s), using generic estimate.", food_name, country)
    return {"cal": round(200 * factor, 1), "carbs": round(25 * factor, 1), "protein": round(8 * factor, 1), "fat": round(5 * factor, 1)}


def aggregate_nutrients(foods: List[Dict[str, Any]], country: str) -> Dict[str, float]:
    """
    Aggregate nutrients across all foods in a meal.
    Blends static lookup (80%) with RAG boost (20%) when available.
    """
    totals: Dict[str, float] = {}

    for item in foods:
        name = item.get("name", "unknown")
        portion = item.get("portion", "medium")

        # Static / RAG lookup
        static_nuts = lookup_food_nutrients(name, country, portion)

        # Override with LLM-estimated values if they look reasonable
        for key in ("cal", "carbs", "protein", "fat", "sodium", "sugar", "fiber"):
            llm_val = item.get(key)
            if llm_val and isinstance(llm_val, (int, float)) and llm_val > 0:
                # Blend: 60% LLM estimate, 40% static lookup for better accuracy
                static_val = static_nuts.get(key, llm_val)
                blended = round(0.6 * llm_val + 0.4 * static_val, 1)
            else:
                blended = static_nuts.get(key, 0)
            totals[key] = round(totals.get(key, 0) + blended, 1)

    return totals


def score_meal(nutrients: Dict[str, float], condition: str) -> Tuple[str, List[str]]:
    """
    Returns (traffic_light_emoji, list_of_exceeded_nutrients).
    🟢 = all good, 🟡 = borderline, 🔴 = concerning.
    """
    limits = CONDITIONS.get(condition, CONDITIONS.get("healthy", {}))
    exceeded: List[str] = []

    for nutrient, limit in limits.items():
        val = nutrients.get(nutrient, 0)
        if val > limit:
            exceeded.append(f"{nutrient}={val} (limit {limit})")

    if not exceeded:
        return "🟢", exceeded
    if len(exceeded) <= 1 or nutrients.get("cal", 0) < 700:
        return "🟡", exceeded
    return "🔴", exceeded


def select_swaps(nutrients: Dict[str, float], condition: str, country: str) -> List[str]:
    """
    Choose the 2 most relevant swap suggestions based on which nutrients
    are most over-limit and the user's country context.
    """
    limits = CONDITIONS.get(condition, {})
    overages: List[Tuple[float, str]] = []

    for nutrient, limit in limits.items():
        val = nutrients.get(nutrient, 0)
        if val > limit and limit > 0:
            overages.append((val / limit, nutrient))

    overages.sort(reverse=True)
    swap_keys_map = {
        "carbs": "high_carb",
        "sugar": "high_sugar",
        "sodium": "high_sodium",
        "fat": "high_fat",
        "protein": "high_protein_ckd",
    }

    swaps: List[str] = []
    seen_keys: set = set()
    for _, nutrient in overages:
        swap_key = swap_keys_map.get(nutrient)
        if swap_key and swap_key not in seen_keys:
            candidates = SWAPS_LIBRARY.get(swap_key, [])
            if candidates:
                swaps.append(candidates[0])
                seen_keys.add(swap_key)
        if len(swaps) >= 2:
            break

    # Fill with generic healthy swap if we don't have 2 yet
    if len(swaps) < 2:
        swaps.append("Add a handful of leafy greens (sukuma wiki/rape leaves) for extra nutrients")

    return swaps[:2]


# ─── LLM Helpers ─────────────────────────────────────────────────────────────

def clean_llm_json(raw: str) -> str:
    """
    Sanitise raw LLM output before JSON parsing.
    Handles:
      - <think>...</think> blocks emitted by qwen3 thinking mode
      - Markdown ```json ... ``` fences
      - Leading/trailing whitespace
    """
    # Strip thinking blocks (qwen3-vl and other reasoning models)
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    cleaned = cleaned.strip()
    # Strip markdown fences
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()

def parse_meal_from_text(body: str, country: str) -> List[Dict[str, Any]]:
    """
    Use phi3.5-mini with NutriBench CoT prompting to parse meal text.
    Returns list of food dicts with name, portion, and optional nutrient estimates.
    """
    prompt = f"""{NUTRI_COT_EXAMPLES}
=== Your Task ===
Country context: {country}
User said: "{body}"

Apply NutriBench chain-of-thought reasoning step by step.
List each distinct food/drink, estimate portion size and nutrients.

Respond ONLY with valid JSON (no markdown, no explanation outside JSON):
{{
  "foods": [
    {{"name": "food_name", "portion": "small|medium|large|handful|plate", "cal": 0, "carbs": 0, "protein": 0, "fat": 0, "sodium": 0, "sugar": 0}}
  ],
  "reasoning": "brief CoT summary"
}}"""

    try:
        resp = ollama.chat(
            model=TEXT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.1, "num_predict": 400},
        )
        content = clean_llm_json(resp["message"]["content"])
        parsed = json.loads(content)
        foods = parsed.get("foods", [])
        if foods:
            log.debug("Parsed %d foods from text: %s", len(foods), parsed.get("reasoning", ""))
            return foods
    except json.JSONDecodeError as exc:
        log.warning("JSON parse failed for text meal: %s. Raw: %.200s", exc, content if "content" in dir() else "")
    except Exception as exc:
        log.warning("Text meal parse error: %s", exc)

    # Fallback: treat entire input as one unknown food
    return [{"name": body[:40], "portion": "medium"}]


def parse_meal_from_image(b64_image: str, country: str) -> List[Dict[str, Any]]:
    """
    Use llama3.2-vision to identify foods and portions from a base64 image.
    """
    prompt = (
        f"This is a meal photo from {country}. "
        "Identify all foods and drinks visible. Estimate portions (small/medium/large/plate/handful). "
        "Use NutriBench reasoning: estimate carbs, calories, protein, fat, sodium for each item. "
        "Reply ONLY with JSON, no markdown:\n"
        '{"foods":[{"name":"food","portion":"medium","cal":0,"carbs":0,"protein":0,"fat":0,"sodium":0}]}'
    )
    try:
        resp = ollama.chat(
            model=VISION_MODEL,
            messages=[{"role": "user", "content": prompt, "images": [b64_image]}],
            options={"temperature": 0.1, "num_predict": 500},
        )
        content = clean_llm_json(resp["message"]["content"])
        parsed = json.loads(content)
        foods = parsed.get("foods", [])
        if foods:
            return foods
    except json.JSONDecodeError as exc:
        log.warning("JSON parse failed for image meal: %s. Raw: %.200s", exc, content if "content" in dir() else "")
    except Exception as exc:
        log.warning("Image meal parse error: %s", exc)

    return [{"name": "mixed plate", "portion": "plate"}]


def generate_coach_reply(
    foods: List[Dict[str, Any]],
    nutrients: Dict[str, float],
    color: str,
    exceeded: List[str],
    swaps: List[str],
    history: List[str],
    country: str,
    condition: str,
) -> str:
    """
    Generate a friendly, concise coaching response using phi3.5-mini.
    Falls back to a templated reply if LLM is unavailable.
    """
    history_text = "\n".join(history[-2:]) if history else "This is the first meal logged."
    exceeded_text = (
        ", ".join(exceeded) if exceeded else "none — great meal!"
    )
    swaps_text = "\n".join(f"- {s}" for s in swaps)
    food_names = ", ".join(f["name"] for f in foods)

    # Use Swahili greetings/phrases for Kenya/Tanzania context, English otherwise
    lang_hint = (
        "Mix simple English with brief Swahili phrases (e.g. 'Pole sana', 'Vizuri sana', 'Hongera')"
        if country in ("kenya", "ethiopia")
        else "Use simple clear English"
    )

    prompt = f"""You are NutriGuard, a friendly nutrition coach for {country.title()} with {condition}.
{lang_hint}. Keep under 120 words total. No bullet formatting, use short sentences.

Meal: {food_names}
Nutrition score: {color}
Issues: {exceeded_text}
Meal history context: {history_text}

Reply structure (do NOT use headers):
1. One sentence naming the traffic light score and why (mention the food)
2. Up to 2 practical local food swaps:
{swaps_text}
3. One encouraging sentence
4. End with: "AI estimate only - see your doctor for medical advice."
"""

    try:
        resp = ollama.chat(
            model=TEXT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.7, "num_predict": 200},
        )
        reply = resp["message"]["content"].strip()
        if reply:
            return reply
    except Exception as exc:
        log.warning("Coach reply LLM error: %s", exc)

    # Templated fallback
    swap_lines = " | ".join(swaps)
    return (
        f"{color} Your meal ({food_names}) scored {color}. "
        f"{'Issues: ' + exceeded_text if exceeded else 'Looks good!'} "
        f"Swaps to try: {swap_lines}. "
        f"Keep it up! AI estimate only - see your doctor for medical advice."
    )


# ─── Session Helpers ──────────────────────────────────────────────────────────

def get_session(session_id: str) -> Dict[str, str]:
    try:
        return r.hgetall(session_id) or {}
    except Exception as exc:
        log.error("Redis read error: %s", exc)
        return {}


def save_session(session_id: str, data: Dict[str, str]) -> None:
    try:
        r.hset(session_id, mapping=data)
        r.expire(session_id, REDIS_TTL)
    except Exception as exc:
        log.error("Redis write error: %s", exc)


def push_history(session_id: str, entry: str) -> None:
    key = f"{session_id}:history"
    try:
        r.lpush(key, entry)
        r.ltrim(key, 0, 9)  # Keep last 10 meals
        r.expire(key, REDIS_TTL)
    except Exception as exc:
        log.error("Redis history error: %s", exc)


def get_history(session_id: str) -> List[str]:
    key = f"{session_id}:history"
    try:
        return r.lrange(key, 0, 4) or []
    except Exception as exc:
        log.error("Redis history read error: %s", exc)
        return []


def download_media(url: str) -> Optional[bytes]:
    """Download Twilio media with optional auth."""
    try:
        auth = None
        if TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN:
            auth = (TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
        resp = requests.get(url, auth=auth, timeout=15)
        resp.raise_for_status()
        return resp.content
    except Exception as exc:
        log.warning("Media download failed: %s", exc)
        return None


# ─── Webhook Handlers ─────────────────────────────────────────────────────────

def build_twiml(text: str) -> PlainTextResponse:
    resp = MessagingResponse()
    resp.message(text)
    return PlainTextResponse(str(resp), media_type="application/xml")


@app.post("/whatsapp")
async def whatsapp_webhook(
    Body: str = Form(""),
    From: str = Form(""),
    NumMedia: str = Form("0"),
    MediaUrl0: str = Form(""),
):
    session_id = From.replace("whatsapp:", "").replace("+", "").strip()
    body = Body.strip()
    num_media = int(NumMedia or 0)

    log.info("Incoming [%s]: media=%d body='%.60s'", session_id, num_media, body)

    # ── Onboarding state machine ────────────────────────────────────────────
    context = get_session(session_id)
    step = context.get("step", "")

    # Reset commands
    if body.lower() in ("reset", "restart", "start", "hi", "hello", "hey"):
        save_session(session_id, {"step": "onboard"})
        return build_twiml(ONBOARDING_MSG)

    # Profile not yet set → show or process onboarding
    if not step or step == "onboard":
        if body in ONBOARDING_OPTIONS:
            country, condition = ONBOARDING_OPTIONS[body]
            save_session(session_id, {"step": "active", "country": country, "condition": condition})
            return build_twiml(
                f"✅ Profile set: {country.title()} + {condition.replace('_', ' ').title()}\n\n"
                f"Now send me a meal description or photo!\n"
                f"Example: 'Nshima na kapenta na beans'\n\n"
                f"Type 'reset' anytime to change profile."
            )
        else:
            save_session(session_id, {"step": "onboard"})
            return build_twiml(ONBOARDING_MSG)

    country = context.get("country", "zambia")
    condition = context.get("condition", "diabetes")

    # ── Meal Analysis ────────────────────────────────────────────────────────

    # Step 1: Parse foods from image or text
    if num_media > 0 and MediaUrl0:
        img_bytes = download_media(MediaUrl0)
        if img_bytes:
            b64_img = base64.b64encode(img_bytes).decode()
            log.info("Analysing image for [%s]…", session_id)
            foods = parse_meal_from_image(b64_img, country)
        else:
            return build_twiml("Sorry, I couldn't download your photo. Please try again or describe your meal in text.")
    else:
        if not body:
            return build_twiml("Please describe your meal or send a photo! Example: 'Ugali na sukuma wiki'")
        log.info("Parsing text meal for [%s]: '%s'", session_id, body)
        foods = parse_meal_from_text(body, country)

    # Step 2: Aggregate nutrients
    nutrients = aggregate_nutrients(foods, country)
    log.info("Nutrients for [%s]: %s", session_id, nutrients)

    # Step 3: Score meal
    color, exceeded = score_meal(nutrients, condition)

    # Step 4: Select swaps
    swaps = select_swaps(nutrients, condition, country)

    # Step 5: Get conversation history for context
    history = get_history(session_id)

    # Step 6: Generate personalised coach reply
    reply = generate_coach_reply(
        foods=foods,
        nutrients=nutrients,
        color=color,
        exceeded=exceeded,
        swaps=swaps,
        history=history,
        country=country,
        condition=condition,
    )

    # Step 7: Persist session + history
    food_summary = ", ".join(f["name"] for f in foods)
    push_history(session_id, f"{food_summary} → {color}")
    save_session(session_id, {"step": "active", "country": country, "condition": condition})

    log.info("Reply for [%s] (%s): %.80s…", session_id, color, reply)
    return build_twiml(reply)


@app.post("/sms")
async def sms_webhook(
    Body: str = Form(""),
    From: str = Form(""),
):
    """SMS fallback - same logic as WhatsApp but via plain SMS."""
    return await whatsapp_webhook(Body=Body, From=From, NumMedia="0", MediaUrl0="")


# ─── Health & Debug Endpoints ─────────────────────────────────────────────────

@app.get("/health")
async def health():
    """Quick health check for demo readiness."""
    checks = {}

    # Redis
    try:
        r.ping()
        checks["redis"] = "ok"
    except Exception as e:
        checks["redis"] = f"error: {e}"

    # Ollama
    try:
        models = ollama.list()
        model_names = [m["name"] for m in models.get("models", [])]
        checks["ollama_models"] = model_names
        checks["vision_model"] = VISION_MODEL in " ".join(model_names) or any(VISION_MODEL.split(":")[0] in m for m in model_names)
        checks["text_model"] = TEXT_MODEL in " ".join(model_names) or any(TEXT_MODEL.split(":")[0] in m for m in model_names)
    except Exception as e:
        checks["ollama"] = f"error: {e}"

    # ChromaDB
    checks["rag_docs"] = rag_collection.count()

    # Foods data
    total_foods = sum(len(v) for v in FOODS.items() if isinstance(v, dict))
    checks["foods_loaded"] = len(FOODS)
    checks["conditions_loaded"] = len(CONDITIONS)

    return {"status": "ok", "checks": checks}


@app.get("/demo")
async def demo_info():
    """Returns demo script and example payloads for the hackathon demo."""
    return {
        "demo_script": [
            {"step": 1, "action": "Send 'Hi'", "expected": "Onboarding menu"},
            {"step": 2, "action": "Send '1'", "expected": "Profile set to Zambia + Diabetes"},
            {"step": 3, "action": "Send 'Nshima na Fanta'", "expected": "🔴/🟡 high carbs + sugar, swap Fanta → baobab juice"},
            {"step": 4, "action": "Send 'Nshima na kapenta na beans'", "expected": "🟢 good protein, modest carbs"},
            {"step": 5, "action": "Photo of plate", "expected": "Vision analysis with traffic light"},
            {"step": 6, "action": "Send 'Nshima na Fanta' again", "expected": "Personalised reminder referencing past meal"},
        ],
        "example_curl": (
            "curl -X POST http://localhost:8000/whatsapp "
            "-d 'From=whatsapp%3A%2B260971234567&Body=Nshima+na+kapenta&NumMedia=0'"
        ),
        "models": {"vision": VISION_MODEL, "text": TEXT_MODEL},
        "rag_size": rag_collection.count(),
    }


@app.get("/")
async def root():
    return {
        "name": "NutriGuard Global",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "demo": "/demo",
    }


# ─── Startup ──────────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup_event():
    log.info("NutriGuard Global starting up…")
    log.info("Setting up RAG collection…")
    try:
        setup_rag()
    except Exception as exc:
        log.error("RAG setup failed: %s", exc)
    log.info("Startup complete. Webhook at POST /whatsapp")


if __name__ == "__main__":
    import uvicorn
    print("🚀 NutriGuard Global starting on http://localhost:8000")
    print("   Docs: http://localhost:8000/docs")
    print("   Health: http://localhost:8000/health")
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", 8000)),
        reload=os.getenv("ENVIRONMENT", "development") == "development",
        log_level=os.getenv("LOG_LEVEL", "info").lower(),
    )
