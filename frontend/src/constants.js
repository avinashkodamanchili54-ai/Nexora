export const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";

// Only the map's starting view. It is never a farm's location.
export const INDIA_CENTER = { lat: 20.5937, lon: 78.9629 };

// Older versions saved the map's starting view as the farm location, so treat it as "not set".
export function farmCenter(lat, lon) {
  const missing = [lat, lon].some((v) => v === null || v === undefined || v === "");
  if (missing || (Number(lat) === INDIA_CENTER.lat && Number(lon) === INDIA_CENTER.lon)) {
    return { center_lat: null, center_lon: null };
  }
  return { center_lat: Number(lat), center_lon: Number(lon) };
}

export const LANGUAGES = [
  { code: "en", label: "English", speechLang: "en-IN" },
  { code: "te", label: "తెలుగు (Telugu)", speechLang: "te-IN" },
  { code: "hi", label: "हिन्दी (Hindi)", speechLang: "hi-IN" },
  { code: "ta", label: "தமிழ் (Tamil)", speechLang: "ta-IN" },
  { code: "kn", label: "ಕನ್ನಡ (Kannada)", speechLang: "kn-IN" },
];

export const UI_STRINGS = {
  en: {
    tagline: "Predict the risk. Investigate the cause. Explain the evidence. Guide the farmer.",
    scanCta: "Check the leaf",
    saveFarm: "Save Farm & Update Risk Radar",
    farmPage: {
      title: "Farm & Satellite Field Boundary",
      subtitle: "Locate your field via GPS or search, draw your field polygon on high-resolution satellite imagery, and track crop stage.",
      useGps: "Use My Live GPS Location",
      searchPlaceholder: "Search city, village or Mandal (e.g. Guntur, Andhra Pradesh)",
      drawPrompt: "Draw your field on the satellite map using the polygon tool",
      farmerDetails: "Farmer & Crop Details",
      name: "Farmer Name",
      phone: "Mobile Number",
      crop: "Target Crop",
      variety: "Variety",
      sowingDate: "Sowing Date",
      sowingDateNeeded: "Without this we cannot tell the crop's stage, so we will not guess one.",
      stageUnknown: "Sowing date not given",
      acreage: "Field Acreage (Acres)",
      growthStage: "Current Growth Stage",
      saved: "Farm field boundary and location successfully saved!",
    },
    scannerPage: {
      title: "Check a leaf",
      subtitle: "Take or choose 1 to 3 clear photos of the sick leaf.",
      takePhoto: "Take Photo with Camera",
      uploadFile: "Upload Leaf Photos",
      retake: "Retake / Choose New Photos",
      tapPrompt: "Tap to Capture with Camera or Browse Files",
    },
  },
  te: {
    tagline: "ముప్పును అంచనా వేయండి. కారణాన్ని పరిశోధించండి. రైతుకు సరళంగా మార్గనిర్దేశం చేయండి.",
    scanCta: "ఆకును పరీక్షించండి",
    saveFarm: "పొలం సేవ్ చేయండి & రాడార్ అప్‌డేట్ చేయండి",
    farmPage: {
      title: "పొలం & శాటిలైట్ సరిహద్దు",
      subtitle: "GPS ద్వారా లేదా శోధన ద్వారా మీ పొలాన్ని గుర్తించండి, శాటిలైట్ మ్యాప్‌పై సరిహద్దును గీయండి.",
      useGps: "నా ప్రస్తుత GPS స్థానాన్ని ఉపయోగించండి",
      searchPlaceholder: "గ్రామం, మండలం లేదా నగరాన్ని శోధించండి (ఉదా. గుంటూరు, ఆంధ్రప్రదేశ్)",
      drawPrompt: "శాటిలైట్ మ్యాప్‌లో పాలీగాన్ టూల్ ద్వారా మీ పొలం సరిహద్దు గీయండి",
      farmerDetails: "రైతు & పంట వివరాలు",
      name: "రైతు పేరు",
      phone: "మొబైల్ నంబర్",
      crop: "పంట రకం",
      variety: "వంగడం / వెరైటీ",
      sowingDate: "విత్తిన తేదీ",
      sowingDateNeeded: "ఇది లేకుండా పంట ఏ దశలో ఉందో మేము చెప్పలేము, అందుకే ఊహించి చెప్పము.",
      stageUnknown: "విత్తిన తేదీ ఇవ్వలేదు",
      acreage: "విస్తీర్ణం (ఎకరాలు)",
      growthStage: "ప్రస్తుత పంట దశ",
      saved: "పొలం సరిహద్దు మరియు వివరాలు విజయవంతంగా భద్రపరచబడ్డాయి!",
    },
    scannerPage: {
      title: "ఆకు పరీక్ష",
      subtitle: "జబ్బు ఉన్న ఆకును 1 నుండి 3 స్పష్టమైన ఫోటోలు తీయండి లేదా ఎంచుకోండి.",
      takePhoto: "కెమెరాతో ఫోటో తీయండి",
      uploadFile: "ఆకు ఫోటోలు అప్‌లోడ్ చేయండి",
      retake: "మళ్లీ ఫోటో తీయండి / మార్చండి",
      tapPrompt: "కెమెరాతో ఫోటో తీయడానికి లేదా ఫైల్స్ ఎంచుకోవడానికి ఇక్కడ నొక్కండి",
    },
  },
  hi: {
    tagline: "जोखिम का अनुमान लगाएं। कारण की जांच करें। किसान का मार्गदर्शन करें।",
    scanCta: "पत्ती की जाँच करें",
    saveFarm: "खेत सहेजें और जोखिम रडार अपडेट करें",
    farmPage: {
      title: "खेत और सैटेलाइट सीमा",
      subtitle: "GPS या खोज द्वारा अपने खेत का पता लगाएं, सैटेलाइट नक्शे पर खेत की सीमा रेखांकित करें।",
      useGps: "मेरे वर्तमान GPS स्थान का उपयोग करें",
      searchPlaceholder: "गांव, शहर या जिला खोजें (उदा. गुंटूर, आंध्र प्रदेश)",
      drawPrompt: "सैटेलाइट मैप पर पॉलीगॉन टूल का उपयोग करके अपने खेत की सीमा बनाएं",
      farmerDetails: "किसान और फसल विवरण",
      name: "किसान का नाम",
      phone: "मोबाइल नंबर",
      crop: "फसल",
      variety: "किस्म",
      sowingDate: "बुवाई की तारीख",
      sowingDateNeeded: "इसके बिना हम फसल की अवस्था नहीं बता सकते, इसलिए हम अंदाज़ा नहीं लगाएंगे।",
      stageUnknown: "बुवाई की तारीख नहीं दी गई",
      acreage: "खेत का क्षेत्रफल (एकड़)",
      growthStage: "फसल की वर्तमान अवस्था",
      saved: "खेत की सीमा और स्थान सफलतापूर्वक सहेजा गया!",
    },
    scannerPage: {
      title: "पत्ती की जाँच",
      subtitle: "बीमार पत्ती की 1 से 3 साफ फोटो लें या चुनें।",
      takePhoto: "कैमरे से फोटो खींचें",
      uploadFile: "पत्ती की फोटो अपलोड करें",
      retake: "फिर से फोटो लें / बदलें",
      tapPrompt: "कैमरे से फोटो लेने या फाइल चुनने के लिए यहां टैप करें",
    },
  },
  ta: {
    tagline: "ஆபத்தை கணிக்கவும். காரணத்தை ஆராயவும். விவசாயிக்கு வழிகாட்டவும்.",
    scanCta: "இலையைச் சோதிக்கவும்",
    saveFarm: "பண்ணையை சேமித்து ரேடாரை புதுப்பிக்கவும்",
    farmPage: {
      title: "பண்ணை மற்றும் செயற்கைக்கோள் எல்லை",
      subtitle: "GPS அல்லது தேடல் மூலம் உங்கள் வயலைக் கண்டறிந்து, செயற்கைக்கோள் வரைபடத்தில் எல்லையைக் குறிக்கவும்.",
      useGps: "என் நேரடி GPS இருப்பிடத்தைப் பயன்படுத்து",
      searchPlaceholder: "ஊர், நகரம் அல்லது மாவட்டத்தைத் தேடுங்கள்",
      drawPrompt: "செயற்கைக்கோள் வரைபடத்தில் பலகோணக் கருவி மூலம் உங்கள் பண்ணை எல்லையை வரையவும்",
      farmerDetails: "விவசாயி மற்றும் பயிர் விவரங்கள்",
      name: "விவசாயி பெயர்",
      phone: "கைபேசி எண்",
      crop: "பயிர்",
      variety: "ரகம்",
      sowingDate: "விதைத்த தேதி",
      sowingDateNeeded: "இது இல்லாமல் பயிர் எந்த நிலையில் உள்ளது என்று சொல்ல முடியாது, அதனால் ஊகிக்க மாட்டோம்.",
      stageUnknown: "விதைத்த தேதி தரப்படவில்லை",
      acreage: "விஸ்தீரணம் (ஏக்கர்)",
      growthStage: "தற்போதைய பயிர் நிலை",
      saved: "பண்ணை எல்லை வெற்றிகரமாக சேமிக்கப்பட்டது!",
    },
    scannerPage: {
      title: "இலைச் சோதனை",
      subtitle: "பாதிக்கப்பட்ட இலையின் 1 முதல் 3 தெளிவான புகைப்படங்களை எடுக்கவும் அல்லது தேர்வு செய்யவும்.",
      takePhoto: "கேமரா மூலம் படம் எடுக்கவும்",
      uploadFile: "இலை புகைப்படங்களை பதிவேற்றவும்",
      retake: "மீண்டும் படம் எடுக்க / மாற்ற",
      tapPrompt: "கேமரா மூலம் படம் எடுக்க அல்லது பதிவேற்ற தட்டவும்",
    },
  },
  kn: {
    tagline: "ಅಪಾಯವನ್ನು ಊಹಿಸಿ. ಕಾರಣವನ್ನು ತನಿಖೆ ಮಾಡಿ. ರೈತರಿಗೆ ಮಾರ್ಗದರ್ಶನ ನೀಡಿ.",
    scanCta: "ಎಲೆಯನ್ನು ಪರೀಕ್ಷಿಸಿ",
    saveFarm: "ಜಮೀನು ಉಳಿಸಿ & ರಾಡಾರ್ ನವೀಕರಿಸಿ",
    farmPage: {
      title: "ಜಮೀನು ಮತ್ತು ಉಪಗ್ರಹ ಗಡಿ",
      subtitle: "GPS ಅಥವಾ ಹುಡುಕಾಟದ ಮೂಲಕ ನಿಮ್ಮ ಜಮೀನನ್ನು ಪತ್ತೆಹಚ್ಚಿ, ಉಪಗ್ರಹ ನಕ್ಷೆಯಲ್ಲಿ ಗಡಿ ಗುರುತಿಸಿ.",
      useGps: "ನನ್ನ ಪ್ರಸ್ತುತ GPS ಸ್ಥಳವನ್ನು ಬಳಸಿ",
      searchPlaceholder: "ಗ್ರಾಮ, ತಾಲೂಕು ಅಥವಾ ಜಿಲ್ಲೆಯನ್ನು ಹುಡುಕಿ",
      drawPrompt: "ಉಪಗ್ರಹ ನಕ್ಷೆಯಲ್ಲಿ ಪಾಲಿಗಾನ್ ಟೂಲ್ ಬಳಸಿ ನಿಮ್ಮ ಜಮೀನಿನ ಗಡಿಯನ್ನು ಗುರುತಿಸಿ",
      farmerDetails: "ರೈತ ಮತ್ತು ಬೆಳೆ ವಿವರಗಳು",
      name: "ರೈತರ ಹೆಸರು",
      phone: "ಮೊಬೈಲ್ ಸಂಖ್ಯೆ",
      crop: "ಬೆಳೆ",
      variety: "ತಳಿ",
      sowingDate: "ಬಿತ್ತನೆ ದಿನಾಂಕ",
      sowingDateNeeded: "ಇದು ಇಲ್ಲದೆ ಬೆಳೆ ಯಾವ ಹಂತದಲ್ಲಿದೆ ಎಂದು ಹೇಳಲಾಗದು, ಆದ್ದರಿಂದ ಊಹಿಸುವುದಿಲ್ಲ.",
      stageUnknown: "ಬಿತ್ತನೆ ದಿನಾಂಕ ನೀಡಿಲ್ಲ",
      acreage: "ವಿಸ್ತೀರ್ಣ (ಎಕರೆ)",
      growthStage: "ಪ್ರಸ್ತುತ ಬೆಳೆ ಹಂತ",
      saved: "ಜಮೀನಿನ ಗಡಿ ಮತ್ತು ಸ್ಥಳ ಯಶಸ್ವಿಯಾಗಿ ಉಳಿಸಲಾಗಿದೆ!",
    },
    scannerPage: {
      title: "ಎಲೆ ಪರೀಕ್ಷೆ",
      subtitle: "ರೋಗ ಬಂದ ಎಲೆಯ 1 ರಿಂದ 3 ಸ್ಪಷ್ಟ ಫೋಟೋಗಳನ್ನು ತೆಗೆಯಿರಿ ಅಥವಾ ಆರಿಸಿ.",
      takePhoto: "ಕ್ಯಾಮೆರಾದಿಂದ ಫೋಟೋ ತೆಗೆಯಿರಿ",
      uploadFile: "ಎಲೆ ಫೋಟೋಗಳನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ",
      retake: "ಮತ್ತೆ ಫೋಟೋ ತೆಗೆಯಿರಿ / ಬದಲಿಸಿ",
      tapPrompt: "ಕ್ಯಾಮೆರಾದಿಂದ ಫೋಟೋ ತೆಗೆಯಲು ಅಥವಾ ಫೈಲ್ ಆರಿಸಲು ಇಲ್ಲಿ ಟ್ಯಾಪ್ ಮಾಡಿ",
    },
  },
};

export const CROP_PRESETS = [
  { value: "Paddy (Rice)", label: "Paddy (Rice)", badge: "RI", mode: "paddy", icon: "🌾" },
  { value: "Tomato", label: "Tomato", badge: "TM", mode: "general", icon: "🍅" },
  { value: "Potato", label: "Potato", badge: "PT", mode: "general", icon: "🥔" },
  { value: "Corn (Maize)", label: "Corn / Maize", badge: "MZ", mode: "general", icon: "🌽" },
  { value: "Pepper", label: "Chilli / Bell Pepper", badge: "CH", mode: "general", icon: "🫑" },
  { value: "Apple", label: "Apple", badge: "AP", mode: "general", icon: "🍎" },
  { value: "Grape", label: "Grape", badge: "GR", mode: "general", icon: "🍇" },
  { value: "Orange", label: "Orange (Citrus)", badge: "OR", mode: "general", icon: "🍊" },
  { value: "Peach", label: "Peach", badge: "PE", mode: "general", icon: "🍑" },
  { value: "Strawberry", label: "Strawberry", badge: "SB", mode: "general", icon: "🍓" },
  { value: "Cherry", label: "Cherry (incl. Sour)", badge: "CR", mode: "general", icon: "🍒" },
  { value: "Blueberry", label: "Blueberry", badge: "BB", mode: "general", icon: "🫐" },
  { value: "Soybean", label: "Soybean", badge: "SY", mode: "general", icon: "🌱" },
  { value: "Squash", label: "Squash", badge: "SQ", mode: "general", icon: "🎃" },
  { value: "Raspberry", label: "Raspberry", badge: "RB", mode: "general", icon: "🍇" },
];

export const INDIAN_STATES = [
  "Andaman and Nicobar", "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chandigarh", "Chhattisgarh",
  "Dadra and Nagar Haveli and Daman and Diu", "Goa", "Gujarat", "Haryana", "Himachal Pradesh", "Jammu and Kashmir",
  "Jharkhand", "Karnataka", "Kerala", "Ladakh", "Lakshadweep", "Madhya Pradesh", "Maharashtra", "Manipur", "Meghalaya",
  "Mizoram", "Nagaland", "National Capital Territory of Delhi", "Odisha", "Puducherry", "Punjab", "Rajasthan", "Sikkim",
  "Tamil Nadu", "Telangana", "Tripura", "Uttar Pradesh", "Uttarakhand", "West Bengal",
];

export const DISTRICT_PRESETS = [
  { name: "Tekkali, Andhra Pradesh", lat: 18.6057, lon: 84.2355 },
  { name: "Guntur, Andhra Pradesh", lat: 16.3067, lon: 80.4365 },
  { name: "Warangal, Telangana", lat: 17.9689, lon: 79.5941 },
  { name: "Thanjavur, Tamil Nadu", lat: 10.787, lon: 79.1378 },
  { name: "Mandya, Karnataka", lat: 12.5218, lon: 76.8951 },
];

export const CROP_MODES = [
  {
    code: "general",
    label: "All crops",
    subtitle: "Fruits, vegetables and field crops",
  },
  {
    code: "paddy",
    label: "Paddy (rice)",
    subtitle: "Paddy leaves only",
  },
];

export const TABS = [{ id: "home" }, { id: "assistant" }, { id: "farm" }, { id: "radar" }, { id: "mycases" }];
export const MORE_TABS = [{ id: "sprays" }, { id: "waste" }, { id: "scanner" }, { id: "history" }, { id: "library" }, { id: "call" }];
