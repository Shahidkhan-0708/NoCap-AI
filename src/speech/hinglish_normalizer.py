"""Deterministic Hinglish transcript normalizer (zero API, stdlib only).

Raw ASR (Whisper included) makes predictable errors on code-switched
Hindi-English: aspirated consonants lose the "h" (udhaar -> udaar,
kharcha -> karcha), long vowels shorten (paanch -> panch), v/b and
ph/f swap (Vikram -> Bikram), spoken amounts fuse (paanch sau ->
panchso), and Indian names/English loanwords get phonetic spellings
(scholarship -> scholership, library -> libery).

Whisper with a Hindi language hint often returns Devanagari script
instead of Roman Hinglish, so pass 0 transliterates Devanagari to
Roman (common-word dictionary first, akshara-by-akshara fallback with
Hindi schwa deletion) before anything else runs.

This module fixes those locally and deterministically, in four passes:

1. Multiword corrections: fused/known phrases first
   ("panchso" -> "paanch sau", "panch so" -> "paanch sau").
2. Lexicon correction: each token is matched against a domain lexicon
   (ledger + campus vocabulary, Indian names, number words). Exact
   known misspellings map directly; otherwise a phonetic fold
   (aa->a, ee->i, oo->u, ph->f, v->b, z->j, doubled letters collapsed)
   plus bounded Levenshtein edit distance finds the closest lexicon
   word. A correction is applied only when the best match is within
   the distance budget AND unambiguous (strictly better than the
   runner-up) -- guessing between two equally close words is how a
   normalizer creates errors instead of fixing them.
3. Number handling: spoken Indian amounts are parsed to values
   ("paanch sau" -> 500, "dedh hazaar" -> 1500, "ek lakh" -> 100000)
   for slot filling. The transcript itself keeps canonical word form
   by default, because WER against a spoken reference penalises
   digit forms; ``amounts_to_digits=True`` rewrites them when a
   downstream consumer wants digits.

Every correction is reported with its method, so the before/after
eval can show exactly what changed. No network, no model, ~microseconds
per token: this is the local fast path, and the intent parser decides
when a transcript is still too uncertain and needs an LLM fallback.
"""
import re
import time
import unicodedata
from dataclasses import dataclass, field

# ---------------------------------------------------------------- lexicon
# Canonical domain vocabulary. Deliberately scoped to what the product
# hears: ledger words, campus/RAG words, number words, common Indian
# names, and the Hinglish function words around them. A bigger generic
# dictionary would increase false corrections, not accuracy.
LEXICON = {
    # ledger domain
    "udhaar", "kharcha", "rupaye", "paise", "paisa", "salary",
    "account", "balance",
    "bill", "bijli", "kirana", "petrol", "chai", "nashta", "loan",
    "freelance", "project", "total", "mahine", "aaj", "kal", "abhi",
    "wapas", "lauta", "lautaye", "diye", "diya", "liye", "liya",
    "lene", "mile", "mila", "aaye", "bhar", "lag", "gaye", "hua",
    "hai", "hain", "tha", "batao", "kitna", "kitne", "mera", "mere",
    "apne", "uske", "liye", "bhai", "aunty", "sir", "maam", "madam",
    # campus / RAG domain
    "hostel", "fees", "refund", "policy", "library", "subah", "baje",
    "khulti", "mess", "monthly", "charge", "admission", "documents",
    "chahiye", "placement", "cell", "office", "kahan", "class",
    "exam", "form", "last", "date", "bus", "pass", "lagenge",
    "attendance", "kam", "hoga", "scholarship", "bharna", "canteen",
    "thali", "rate", "wifi", "password", "milega", "semester",
    "zyada", "milne", "time", "leave", "application", "principal",
    "bhejun", "kaise", "kaun", "kya", "ke", "ki", "ka", "ko", "se",
    "me", "mein", "pe", "par", "ne", "aur", "ya", "to", "bhi",
    # number words (canonical spellings)
    "ek", "do", "teen", "chaar", "paanch", "chhe", "saat", "aath",
    "nau", "das", "gyarah", "barah", "terah", "chaudah", "pandrah",
    "solah", "satrah", "atharah", "unnees", "bees", "pachchees",
    "tees", "chaalees", "pachaas", "saath", "sattar", "assi",
    "nabbe", "sau", "hazaar", "lakh", "crore", "dedh", "dhai",
    "aadha", "pauna",
    # common Indian names (person slot vocabulary)
    "ramesh", "priya", "amit", "sunita", "vikram", "kavita", "rahul",
    "deepak", "sharma", "ananya", "gupta", "arjun", "pooja", "sneha",
    "rohit", "kiran", "manoj", "seema", "ajay", "vijay", "sanjay",
    "rajesh", "suresh", "mahesh", "nisha", "divya", "karan", "nikhil",
    "isha", "varun", "meera", "kabir", "zoya", "farhan", "imran",
    "aisha", "yusuf", "lakshmi", "venkat", "anil", "sunil", "rekha",
    "geeta", "mohan", "sohan", "ravi", "ashok", "vinod", "pradeep",
    # dictation / meeting / tech vocabulary (often Devanagari loanwords)
    "sorry", "meeting", "lecture", "notes", "action", "items",
    "summarize", "architecture", "benchmark", "latency", "complete",
    "clear", "website", "product", "price", "offer", "discount",
    "delivery", "order", "payment", "online", "service", "company",
    "customer", "jama", "khate", "bhaiya", "rakhni", "nikal", "tak",
    "rag", "raag", "nocap", "ai", "p95", "hamari", "hamara", "hamare",
    "likh", "hue",
    "bazaar", "sarkar", "din", "madad", "ghar", "kitaab", "samjha",
    "main", "aapko", "nahi", "dena",
}

# Known ASR misspellings -> canonical. Checked before fuzzy matching.
KNOWN_MISSPELLINGS = {
    "udaar": "udhaar", "udhar": "udhaar", "udhaar": "udhaar",
    "karcha": "kharcha", "kharch": "kharcha",
    "rupay": "rupaye", "rupya": "rupaye", "rupees": "rupaye",
    "rupe": "rupaye", "udhaa": "udhaar", "artitekt": "architecture",
    "aakshan": "action",
    "rupiye": "rupaye", "rs": "rupaye",
    "hazar": "hazaar", "hajaar": "hazaar",
    "lac": "lakh", "laakh": "lakh",
    "karod": "crore",
    "panch": "paanch", "tin": "teen", "char": "chaar", "bis": "bees",
    "pachas": "pachaas", "chalis": "chaalees",
    "acount": "account", "balence": "balance", "salry": "salary",
    "libery": "library", "documants": "documents",
    "scholership": "scholarship", "attendence": "attendance",
    "prinsipal": "principal", "aplikation": "application",
    "wify": "wifi", "pasword": "password", "semister": "semester",
    "plasment": "placement", "admision": "admission",
    "hostal": "hostel", "rifund": "refund", "polisy": "policy",
    "frilance": "freelance", "projet": "project", "totel": "total",
    "kaha": "kahan", "kaunsi": "kaun",
    "bikram": "vikram", "kabita": "kavita", "dipak": "deepak",
    "rames": "ramesh", "pria": "priya", "sarma": "sharma",
    "anania": "ananya",
}

# Fused phrases ASR produces for spoken amounts / common pairs.
MULTIWORD_CORRECTIONS = {
    "panchso": "paanch sau", "paanchso": "paanch sau",
    "panch so": "paanch sau", "paanch so": "paanch sau",
    "aathso": "aath sau", "aath so": "aath sau",
    "pachashazar": "pachaas hazaar", "pachas hazar": "pachaas hazaar",
    "eklakh": "ek lakh", "ek lac": "ek lakh",
    "beeshazar": "bees hazaar", "bees hazar": "bees hazaar",
    "paanchhazar": "paanch hazaar", "paanch hazar": "paanch hazaar",
    "teenhazar": "teen hazaar", "teen hazar": "teen hazaar",
    # Real-audio Whisper failures (22 Dec 2026 clips): fused verb,
    # product name heard as a phone brand, "abhi tak" fused.
    "likhto": "likh do", "abita": "abhi tak",
    "nokia pi icon": "nocap ai", "nokia pi": "nocap ai",
}

NUMBER_WORDS = {
    "ek": 1, "do": 2, "teen": 3, "chaar": 4, "paanch": 5, "chhe": 6,
    "saat": 7, "aath": 8, "nau": 9, "das": 10, "gyarah": 11,
    "barah": 12, "terah": 13, "chaudah": 14, "pandrah": 15,
    "solah": 16, "satrah": 17, "atharah": 18, "unnees": 19,
    "bees": 20, "pachchees": 25, "tees": 30, "chaalees": 40,
    "pachaas": 50, "saath": 60, "sattar": 70, "assi": 80, "nabbe": 90,
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50,
}
MULTIPLIERS = {
    "sau": 100, "hundred": 100, "hazaar": 1000, "thousand": 1000,
    "lakh": 100000, "crore": 10000000,
}
FRACTION_WORDS = {"dedh": 1.5, "dhai": 2.5, "aadha": 0.5, "pauna": 0.75}


# ------------------------------------------------- Devanagari -> Roman
# Whisper (language="hi") returns Devanagari for Hinglish speech.
# Common words map through a dictionary (हमारी -> hamari, वेबसाइट ->
# website) because pure akshara transliteration gives hamaaree /
# vebasaait; everything else falls back to akshara transliteration
# with Hindi schwa deletion (राम -> raam, किताब -> kitaab,
# समझा -> samjhaa). Stdlib mapping tables only, no model.
DEVANAGARI_WORDS = {
    # function words / pronouns / common verbs
    "में": "mein", "हैं": "hain", "है": "hai", "नहीं": "nahi",
    "क्या": "kya", "क्यों": "kyun", "कैसे": "kaise", "कहाँ": "kahan",
    "कहां": "kahan", "कब": "kab", "कौन": "kaun", "कितना": "kitna",
    "कितने": "kitne", "कितनी": "kitni", "और": "aur", "या": "ya",
    "भी": "bhi", "तो": "to", "ही": "hi", "ये": "ye", "यह": "ye",
    "वो": "woh", "वह": "woh", "इस": "is", "उस": "us",
    "मुझे": "mujhe", "तुम्हें": "tumhe", "हमें": "hamein",
    "आपको": "aapko", "मेरा": "mera", "मेरी": "meri", "मेरे": "mere",
    "हमारा": "hamara", "हमारी": "hamari", "हमारे": "hamare",
    "तुम्हारा": "tumhara", "आपका": "aapka", "उसका": "uska",
    "उसकी": "uski", "उनके": "unke", "करना": "karna", "कर": "kar",
    "करके": "karke", "दिया": "diya", "दिए": "diye", "लिया": "liya",
    "लिए": "liye", "गया": "gaya", "गए": "gaye", "गई": "gayi",
    "हुआ": "hua", "हुई": "hui", "हुए": "hue", "होगा": "hoga",
    "होगी": "hogi", "चाहिए": "chahiye", "सकता": "sakta",
    "रही": "rahi", "रहा": "raha", "रहे": "rahe", "लिख": "likh",
    "दो": "do", "देना": "dena", "रखनी": "rakhni", "रखना": "rakhna",
    "निकाल": "nikal", "तक": "tak", "साथ": "saath", "बाद": "baad",
    "पहले": "pehle", "फिर": "phir", "जब": "jab", "तब": "tab",
    "अगर": "agar", "लेकिन": "lekin", "क्योंकि": "kyunki",
    "इसलिए": "isliye", "मतलब": "matlab", "यानी": "yani",
    "जैसे": "jaise", "वैसे": "vaise", "बहुत": "bahut",
    "ज़्यादा": "zyada", "ज्यादा": "zyada", "कम": "kam", "नया": "naya",
    "नई": "nayi", "सबसे": "sabse", "अच्छा": "achha", "ठीक": "theek",
    "नमस्ते": "namaste", "धन्यवाद": "dhanyavaad", "कृपया": "kripya",
    "बताइए": "bataiye", "जानकारी": "jankari", "लड़का": "ladka",
    "लड़की": "ladki",
    # fillers / self-correction
    "उम्म": "umm", "उम": "um", "अरे": "arre", "यार": "yaar",
    "सॉरी": "sorry", "गलती": "galti", "हो": "ho",
    # numbers
    "एक": "ek", "तीन": "teen", "चार": "chaar", "पाँच": "paanch",
    "पांच": "paanch", "छह": "chhe", "छः": "chhe", "सात": "saat",
    "आठ": "aath", "नौ": "nau", "दस": "das", "ग्यारह": "gyarah",
    "बारह": "barah", "तेरह": "terah", "चौदह": "chaudah",
    "पंद्रह": "pandrah", "सोलह": "solah", "सत्रह": "satrah",
    "अठारह": "atharah", "उन्नीस": "unnees", "बीस": "bees",
    "पच्चीस": "pachchees", "तीस": "tees", "चालीस": "chaalees",
    "पचास": "pachaas", "साठ": "saath", "सत्तर": "sattar",
    "अस्सी": "assi", "नब्बे": "nabbe", "सौ": "sau",
    "हज़ार": "hazaar", "हजार": "hazaar", "लाख": "lakh",
    "करोड़": "crore", "डेढ़": "dedh", "ढाई": "dhai",
    "आधा": "aadha", "पौना": "pauna",
    # ledger / campus domain
    "रुपये": "rupaye", "रुपए": "rupaye", "रुपया": "rupaya",
    "उधार": "udhaar", "खाता": "khata", "खाते": "khate",
    "जमा": "jama", "खर्चा": "kharcha", "खर्च": "kharcha",
    "बाकी": "baaki", "हिसाब": "hisaab", "भाई": "bhai",
    "भैया": "bhaiya", "आंटी": "aunty", "सर": "sir", "मैम": "maam",
    "मैडम": "madam", "सुबह": "subah", "बजे": "baje", "कल": "kal",
    "आज": "aaj", "अभी": "abhi", "परसों": "parso", "शाम": "shaam",
    "रात": "raat", "दोपहर": "dopahar", "किराना": "kirana",
    "नाश्ता": "nashta", "चाय": "chai",
    # English loanwords Whisper writes in Devanagari
    "वेबसाइट": "website", "मीटिंग": "meeting", "लेक्चर": "lecture",
    "नोट्स": "notes", "एक्शन": "action", "आइटम्स": "items",
    "आइटम": "item", "समराइज़": "summarize", "समराइज": "summarize",
    "मेन": "main",
    "आर्किटेक्चर": "architecture", "बेंचमार्क": "benchmark",
    "लेटेंसी": "latency", "कम्प्लीट": "complete", "कंप्लीट": "complete",
    "क्लियर": "clear", "रैग": "rag", "नोकैप": "nocap", "एआई": "ai",
    "अकाउंट": "account", "बैलेंस": "balance", "लाइब्रेरी": "library",
    "हॉस्टल": "hostel", "फीस": "fees", "रिफंड": "refund",
    "पॉलिसी": "policy", "स्कॉलरशिप": "scholarship",
    "प्लेसमेंट": "placement", "एडमिशन": "admission",
    "डॉक्यूमेंट्स": "documents", "पासवर्ड": "password",
    "वाईफाई": "wifi", "सेमेस्टर": "semester", "सैलरी": "salary",
    "लोन": "loan", "बिल": "bill", "पेट्रोल": "petrol",
    "ऑफिस": "office", "क्लास": "class", "एग्जाम": "exam",
    "फॉर्म": "form", "बस": "bus", "पास": "pass",
    "अटेंडेंस": "attendance", "कैंटीन": "canteen", "थाली": "thali",
    "रेट": "rate", "चार्ज": "charge", "मेस": "mess",
    "मंथली": "monthly", "प्रिंसिपल": "principal",
    "एप्लीकेशन": "application", "फ्रीलांस": "freelance",
    "टोटल": "total", "सेल": "cell", "स्कूल": "school",
    "स्टेशन": "station", "ट्रेन": "train", "मोबाइल": "mobile",
    "कंप्यूटर": "computer", "इंटरनेट": "internet", "ऐप": "app",
    "स्मार्टफोन": "smartphone", "प्रोडक्ट": "product",
    "प्राइस": "price", "ऑफर": "offer", "डिस्काउंट": "discount",
    "डिलीवरी": "delivery", "ऑर्डर": "order", "पेमेंट": "payment",
    "ऑनलाइन": "online", "सर्विस": "service", "कंपनी": "company",
    "कस्टमर": "customer", "फ्री": "free",
    # common Indian names
    "रमेश": "ramesh", "सुरेश": "suresh", "प्रिया": "priya",
    "अमित": "amit", "सुनीता": "sunita", "विक्रम": "vikram",
    "कविता": "kavita", "राहुल": "rahul", "दीपक": "deepak",
    "शर्मा": "sharma", "अनन्या": "ananya", "गुप्ता": "gupta",
    "अर्जुन": "arjun", "पूजा": "pooja", "स्नेहा": "sneha",
    "रोहित": "rohit", "किरण": "kiran", "मनोज": "manoj",
    "सीमा": "seema", "अजय": "ajay", "विजय": "vijay",
    "संजय": "sanjay", "राजेश": "rajesh", "महेश": "mahesh",
    "निशा": "nisha", "दिव्या": "divya", "करण": "karan",
    "निखिल": "nikhil", "ईशा": "isha", "वरुण": "varun",
    "मीरा": "meera", "कबीर": "kabir", "ज़ोया": "zoya",
    "फरहान": "farhan", "इमरान": "imran", "आयशा": "aisha",
    "यूसुफ": "yusuf", "लक्ष्मी": "lakshmi", "अनिल": "anil",
    "सुनील": "sunil", "रेखा": "rekha", "गीता": "geeta",
    "मोहन": "mohan", "रवि": "ravi", "अशोक": "ashok",
    "विनोद": "vinod", "प्रदीप": "pradeep",
}

_DEV_VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
    "ऑ": "o", "ऍ": "e", "ॲ": "a", "ॐ": "om",
}
_DEV_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
    "ष": "sh", "स": "s", "ह": "h",
}
# Nukta consonants, keyed by base consonant (क + ़ = क़).
_DEV_NUKTA = {"क": "q", "ख": "kh", "ग": "gh", "ज": "z",
              "ड": "d", "ढ": "dh", "फ": "f"}
_DEV_MATRAS = {
    "ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo",
    "ृ": "ri", "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
    "ॉ": "o", "ॅ": "e",
}
_DEV_VIRAMA = "्"
_DEV_NUKTA_SIGN = "़"
_DEV_DIGITS = {chr(0x966 + i): str(i) for i in range(10)}
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]+")


def _transliterate_word(word):
    """One Devanagari word -> Roman Hinglish (dictionary, else akshara)."""
    if word in DEVANAGARI_WORDS:
        return DEVANAGARI_WORDS[word]
    units = []  # {text, inherent, explicit_vowel, cluster}
    i = 0
    while i < len(word):
        char = word[i]
        if char in _DEV_DIGITS:
            units.append({"text": _DEV_DIGITS[char], "inherent": False,
                          "explicit": True, "cluster": False})
            i += 1
        elif char in _DEV_VOWELS:
            units.append({"text": _DEV_VOWELS[char], "inherent": False,
                          "explicit": True, "cluster": False})
            i += 1
        elif char in _DEV_CONSONANTS:
            parts = []
            while True:
                base = word[i]
                i += 1
                if i < len(word) and word[i] == _DEV_NUKTA_SIGN:
                    parts.append(_DEV_NUKTA.get(base, _DEV_CONSONANTS[base]))
                    i += 1
                else:
                    parts.append(_DEV_CONSONANTS[base])
                if i < len(word) and word[i] == _DEV_VIRAMA:
                    i += 1
                    if i < len(word) and word[i] in _DEV_CONSONANTS:
                        continue  # conjunct cluster continues
                    # Word-final halant: no inherent vowel.
                    units.append({"text": "".join(parts),
                                  "inherent": False, "explicit": False,
                                  "cluster": len(parts) > 1})
                    parts = None
                break
            if parts is None:
                continue
            cluster = "".join(parts)
            if i < len(word) and word[i] in _DEV_MATRAS:
                units.append({"text": cluster + _DEV_MATRAS[word[i]],
                              "inherent": False, "explicit": True,
                              "cluster": len(parts) > 1})
                i += 1
            else:
                units.append({"text": cluster + "a", "inherent": True,
                              "explicit": False,
                              "cluster": len(parts) > 1})
        elif char in ("ं", "ँ"):  # anusvara / chandrabindu
            if units:
                units[-1]["text"] += "n"
            else:
                units.append({"text": "n", "inherent": False,
                              "explicit": False, "cluster": False})
            i += 1
        elif char == "ः":  # visarga
            if units:
                units[-1]["text"] += "h"
            i += 1
        else:
            i += 1  # unknown Devanagari sign: drop, never crash
    # Hindi schwa deletion, conservative: medial inherent "a" drops
    # before a single (non-cluster) akshara with an explicit vowel
    # (समझा -> samjhaa, लड़का -> ladkaa); final inherent "a" drops
    # in multi-akshara words (राम -> raam, किताब -> kitaab). Cluster
    # following aksharas keep it (नमस्ते -> namaste, not namste).
    for idx in range(1, len(units) - 1):
        unit, nxt = units[idx], units[idx + 1]
        if unit["inherent"] and nxt["explicit"] and not nxt["cluster"]:
            unit["text"] = unit["text"][:-1]
            unit["inherent"] = False
    if len(units) >= 2 and units[-1]["inherent"]:
        units[-1]["text"] = units[-1]["text"][:-1]
    return "".join(u["text"] for u in units)


def transliterate_devanagari(text):
    """Devanagari spans -> Roman Hinglish; Roman text passes through."""
    if not text:
        return text or ""
    text = text.replace("।", ". ").replace("॥", ". ")
    return _DEVANAGARI_RE.sub(
        lambda m: _transliterate_word(m.group()), text)


@dataclass
class Correction:
    original: str
    replacement: str
    method: str  # "transliterate" | "multiword" | "known" | "phonetic" | "edit" | "digits"

    def as_dict(self):
        return {"original": self.original,
                "replacement": self.replacement, "method": self.method}


@dataclass
class NormalizationResult:
    text: str
    corrections: list = field(default_factory=list)
    amounts: list = field(default_factory=list)
    latency_ms: float = 0.0

    def as_dict(self):
        return {"text": self.text,
                "corrections": [c.as_dict() for c in self.corrections],
                "amounts": self.amounts,
                "latency_ms": round(self.latency_ms, 3)}


def _clean(text):
    text = transliterate_devanagari(text or "")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower().replace(",", "").replace("₹", " rupaye ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def phonetic_fold(word):
    """Fold predictable Hinglish ASR confusions to a comparison key."""
    w = word
    w = w.replace("ph", "f").replace("v", "b").replace("z", "j")
    w = re.sub(r"aa+", "a", w)
    w = re.sub(r"ee+", "i", w)
    w = re.sub(r"oo+", "u", w)
    # Aspirates: kh/gh/ch/jh/th/dh/bh -> base consonant (ASR drops the h).
    w = re.sub(r"([kgcjtdpb])h", r"\1", w)
    # Collapse doubled letters (guptta -> gupta, bill -> bil both sides).
    w = re.sub(r"(.)\1+", r"\1", w)
    return w


def edit_distance(a, b, cap=3):
    """Levenshtein distance, early-exiting above ``cap``."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        row_min = i
        for j, cb in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (ca != cb)))
            row_min = min(row_min, current[-1])
        if row_min > cap:
            return cap + 1
        previous = current
    return previous[len(b)]


# Precomputed fold -> lexicon words, for phonetic lookup.
_FOLD_INDEX = {}
for _word in LEXICON:
    _FOLD_INDEX.setdefault(phonetic_fold(_word), []).append(_word)


def _correct_token(token):
    """Return (replacement, method) or (token, None) if no safe fix."""
    if token.isdigit() or token in LEXICON:
        return token, None
    if token in KNOWN_MISSPELLINGS:
        return KNOWN_MISSPELLINGS[token], "known"
    if len(token) < 3:
        return token, None
    folded = phonetic_fold(token)
    candidates = _FOLD_INDEX.get(folded, [])
    if len(candidates) == 1 and candidates[0] != token:
        return candidates[0], "phonetic"
    # Bounded edit distance on folded forms; require a unique winner.
    budget = 1 if len(token) <= 5 else 2
    scored = []
    for word in LEXICON:
        if abs(len(word) - len(token)) > budget + 1:
            continue
        dist = edit_distance(folded, phonetic_fold(word), cap=budget)
        if dist <= budget:
            scored.append((dist, word))
    if not scored:
        return token, None
    scored.sort()
    if len(scored) > 1 and scored[0][0] == scored[1][0]:
        return token, None  # ambiguous: do not guess
    return scored[0][1], "edit"


def extract_amounts(text):
    """Rupee amounts from digits or spoken Hinglish number words.

    "paanch sau" -> 500, "pachaas hazaar" -> 50000, "ek lakh" -> 100000,
    "dedh hazaar" -> 1500, "ek hazaar paanch sau" -> 1500, "1,250" -> 1250.
    """
    tokens = _clean(text).split()
    amounts = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token.isdigit():
            amounts.append(int(token))
            i += 1
            continue
        value = FRACTION_WORDS.get(token, NUMBER_WORDS.get(token))
        if value is None:
            if token in MULTIPLIERS:
                amounts.append(MULTIPLIERS[token])
            i += 1
            continue
        total = value
        j = i + 1
        if j < len(tokens) and tokens[j] in MULTIPLIERS:
            total = value * MULTIPLIERS[tokens[j]]
            j += 1
            while j < len(tokens) and tokens[j] in NUMBER_WORDS:
                part = NUMBER_WORDS[tokens[j]]
                if j + 1 < len(tokens) and tokens[j + 1] in MULTIPLIERS:
                    part *= MULTIPLIERS[tokens[j + 1]]
                    j += 1
                total += part
                j += 1
        amounts.append(int(round(total)))
        i = j
    return amounts


# Contextual corrections: fixes that are only safe with neighbouring
# evidence, learned from real Whisper transcripts (22 Dec 2026).
# "sure" is an English word until "se ... jama" makes it Suresh;
# "kavita" is a name until "complete" makes it "abhi tak"; "pe 95"
# is a percentile only before latency/benchmark. Each rule records
# a "context" correction so the eval can audit what changed.
_DIGIT_WORDS = {"1": "ek", "2": "do", "3": "teen", "4": "chaar",
                "5": "paanch", "6": "chhe", "7": "saat", "8": "aath",
                "9": "nau", "10": "das"}


def _sub_context(pattern, repl, text, corrections, label):
    text, count = re.subn(pattern, repl, text)
    if count:
        corrections.append(Correction(
            label, repl if isinstance(repl, str) and "\\" not in repl
            else label, "context"))
    return text


def _contextual_corrections(text, corrections):
    # RAG heard as the Hindi word for a musical mode, only when the
    # architecture context is present.
    text = _sub_context(
        r"\braag\b(?=.*\b(?:architecture|artitekt)\b)", "rag",
        text, corrections, "raag (architecture context)")
    # "lecture not" is lecture notes, not negation.
    text = _sub_context(r"\blecture not\b", "lecture notes",
                        text, corrections, "lecture not")
    # "3 maaee aakshan taaips" -> "teen main action items".
    text = _sub_context(
        r"\b(?:maaee|mai|my)\b(?=\s+(?:action|aakshan)\b)", "main",
        text, corrections, "maaee (action context)")
    text = _sub_context(
        r"\b(action|aakshan) (?:types|taaips|taips|type)\b",
        r"\1 items", text, corrections, "action types")
    text = _sub_context(
        r"\b(\d{1,2})\b(?=\s+main\s+(?:action|aakshan)\b)",
        lambda m: _DIGIT_WORDS.get(m.group(1), m.group(1)),
        text, corrections, "digit count (main action context)")
    # "hamaras/hamara kar do" is summarize, only in action-items
    # context; elsewhere hamara is the possessive and stays.
    if re.search(r"\b(?:action|aakshan)\b", text):
        text = _sub_context(r"\bhamaras?\b(?=\s+kar\b)", "summarize",
                            text, corrections,
                            "hamaras (action items context)")
    # "sure se ... jama" is Suresh depositing, not the English word.
    text = _sub_context(r"\bsure\b(?=\s+se\b.*\bjama\w*)", "suresh",
                        text, corrections, "sure (se+jama context)")
    # Percentile heard as pre/pe/p + 95, only before latency words.
    text = _sub_context(
        r"\b(?:pre|pe|p) ?95\b(?=\s+(?:latency|benchmark)\b)", "p95",
        text, corrections, "pre/pe 95 (latency context)")
    # "kavita complete" is "abhi tak complete"; Kavita the person
    # keeps her name in every other context.
    text = _sub_context(r"\bkavita\b(?=\s+complete\b)", "abhi tak",
                        text, corrections, "kavita (complete context)")
    text = _sub_context(r"\bmy\b(?=\s+nocap\b)", "mera",
                        text, corrections, "my (nocap context)")
    return text


def normalize(text, amounts_to_digits=False):
    """Normalize a raw ASR transcript. See module docstring for passes."""
    start = time.perf_counter()
    corrections = []
    # Pass 0: Devanagari (Whisper language="hi") -> Roman Hinglish.
    if text and _DEVANAGARI_RE.search(text):
        for word in _DEVANAGARI_RE.findall(
                text.replace("।", " ").replace("॥", " ")):
            corrections.append(Correction(
                word, _transliterate_word(word), "transliterate"))
        text = transliterate_devanagari(text)
    cleaned = _clean(text)

    # Pass 1: multiword / fused phrases (longest keys first).
    for wrong in sorted(MULTIWORD_CORRECTIONS, key=len, reverse=True):
        if re.search(rf"\b{re.escape(wrong)}\b", cleaned):
            cleaned = re.sub(rf"\b{re.escape(wrong)}\b",
                             MULTIWORD_CORRECTIONS[wrong], cleaned)
            corrections.append(Correction(
                wrong, MULTIWORD_CORRECTIONS[wrong], "multiword"))

    # Pass 1b: contextual corrections (neighbour-evidence fixes).
    cleaned = _contextual_corrections(cleaned, corrections)

    # Pass 2: per-token lexicon correction.
    out_tokens = []
    for token in cleaned.split():
        replacement, method = _correct_token(token)
        if method:
            corrections.append(Correction(token, replacement, method))
        out_tokens.append(replacement)
    normalized = " ".join(out_tokens)

    amounts = extract_amounts(normalized)

    # Pass 3 (optional): spoken amounts -> digits for slot consumers.
    if amounts_to_digits:
        normalized = _amounts_to_digits(normalized, corrections)

    return NormalizationResult(
        text=normalized, corrections=corrections, amounts=amounts,
        latency_ms=(time.perf_counter() - start) * 1000)


def _amounts_to_digits(text, corrections):
    tokens = text.split()
    out = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        value = FRACTION_WORDS.get(token, NUMBER_WORDS.get(token))
        if value is not None and i + 1 < len(tokens) \
                and tokens[i + 1] in MULTIPLIERS:
            total = value * MULTIPLIERS[tokens[i + 1]]
            j = i + 2
            while j < len(tokens) and tokens[j] in NUMBER_WORDS:
                part = NUMBER_WORDS[tokens[j]]
                if j + 1 < len(tokens) and tokens[j + 1] in MULTIPLIERS:
                    part *= MULTIPLIERS[tokens[j + 1]]
                    j += 1
                total += part
                j += 1
            phrase = " ".join(tokens[i:j])
            digits = str(int(round(total)))
            corrections.append(Correction(phrase, digits, "digits"))
            out.append(digits)
            i = j
        else:
            out.append(token)
            i += 1
    return " ".join(out)
