import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BASE_DIR.parent
load_dotenv(BASE_DIR / ".env")

UPLOAD_DIR = BASE_DIR / "uploads"
DATA_DIR = BASE_DIR / "local_data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
LOW_CONFIDENCE_THRESHOLD = 0.60
OTHER_CROPS_SURE = 0.70  # the two older models: from here up, 78% of field test photos were right; below it, ask for an expert
# Krishi Sakhi v4. Chosen on 422 field photos kept out of training (70% answered, 94% right). On 215 other new field
# photos: 68% answered, 87% right. See docs/V4_PLANT_ACCURACY_REPORT.md.
V4_SURE = 0.95
V4_NEVER_SURE = ("potato",)   # on new photos about 4 in 10 were right at almost any limit, so an expert must look

# Capture-quality gate. A photo that fails any of these is refused before the model
# ever sees it, because the model is only trustworthy on close-up crop photos.
# Thresholds were fitted on the 30 field photos in web_paddy_samples/: at these values
# the gate turns away 8 photos, all 8 of which the model got wrong, and turns away none
# that it got right. See docs/CAPTURE_GATE.md for the measurement.
MIN_IMAGE_SIDE_PX = int(os.getenv("MIN_IMAGE_SIDE_PX", "160"))
# Deliberately conservative, and the one bound here that the 30 photos do NOT confirm:
# every blurry photo in that set was also off-target, so the foliage bound already caught
# it and this check earned nothing measurable. It is kept as a safety net for a photo that
# is green and close but genuinely out of focus, set about 3x below the least sharp photo
# the model got right (486), so it should not turn away a real one. Raise it only against
# new measurements, not by eye.
MIN_IMAGE_SHARPNESS = float(os.getenv("MIN_IMAGE_SHARPNESS", "150"))
MIN_FOLIAGE_RATIO = float(os.getenv("MIN_FOLIAGE_RATIO", "0.80"))
# Is it a crop leaf at all? At 0.5, 1,046 of 1,047 test leaf photos passed, and 12 of 2,871 of other things.
LEAF_LIMIT = float(os.getenv("LEAF_LIMIT", "0.5"))

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest").strip()

# No defaults: a password written here ends up on GitHub.
SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip()
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "").strip()
SUPABASE_DB_URL = os.getenv("SUPABASE_DB_URL", "").strip()
# Only these phone numbers can mark a scan as verified. Add a number only after that expert has an account:
# sign-up does not check who owns a phone.
# Accounts that may open the buyer page. A buyer still sees only farmers who agreed.
BUYER_USER_IDS = {i.strip() for i in os.getenv("BUYER_USER_IDS", "").split(",") if i.strip()}
EXPERT_USER_IDS = {i.strip() for i in os.getenv("EXPERT_USER_IDS", "").split(",") if i.strip()}

SUPPORTED_LANGUAGES = {
    "en": "English",
    "te": "Telugu",
    "hi": "Hindi",
    "ta": "Tamil",
    "kn": "Kannada",
}

SUPPORTED_CROP_MODES = {
    "paddy": "Paddy / Rice Specialist (Rice UCI Model)",
    "general": "Other Crops (Krishi Sakhi v4)",
    "field": "Field Photographs (PlantDoc 28-Class Model)",
}
