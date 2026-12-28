"""Rules enforced in code, so they don't depend on the model behaving."""
import copy
import re

PAIN = re.compile(
    r"\b(pain\w*|hurt\w*|sore\w*|injur\w*|surgery|tommy john|ucl|strain\w*|tear|torn|"
    r"ach(e|es|ing|y)|tender\w*|numb\w*|discomfort)\b|\b(arm|elbow|shoulder) (care )?issues?\b",
    re.I,
)
# Coaches often describe arm trouble without saying "pain": "his arm feels weird", "shoulder is bothering him".
_PART = r"(arm|elbow|shoulder|forearm|wrist)"
VAGUE_ARM = re.compile(
    rf"\b{_PART}(?! slot)\s+(\w+\s+){{0,2}}?(feels?|feeling|felt|is|gets?|got|has been|been)\s+(\w+\s+){{0,2}}?"
    rf"(weird|off|funny|strange|wrong|tight|stiff|dead|heavy|not right)\b"
    rf"|\b{_PART}(?! slot)\s+(\w+\s+){{0,2}}?(bother\w*|bugging|acting up|barking|tight(ness)?|stiff(ness)?)\b"
    rf"|\b(weird|tight|stiff|funny|strange)(ness)?\s+(feeling\s+)?(in|on)\s+(\w+\s+){{0,2}}?{_PART}\b"
    rf"|\b(bother|bugg)(s|ing)\s+(him|her|them)\b",
    re.I,
)
# Only these exact phrasings are ignored, so "no pain, but his elbow hurts" still counts.
_HURT = r"(pain|injur(y|ies)|soreness|discomfort)"
NO_PAIN = re.compile(
    rf"\b(no|without|zero)\s+(any\s+)?((arm|elbow|shoulder)\s+)?{_HURT}(\s+(or|and)\s+{_HURT})?\b"
    rf"|(?<!not )(?<!n't )(?<!longer )\b(pain|injury)[- ]free\b",
    re.I,
)


def has_pain(text):
    rest = NO_PAIN.sub(" ", text)
    return bool(PAIN.search(rest) or VAGUE_ARM.search(rest))


THROWING = re.compile(r"long[ -]?toss|bullpen|pull[ -]?downs?|weighted[ -]?balls?|flat[ -]?ground|\bthrows\b|pitching", re.I)
# Weighted balls under any of their usual names. Medicine balls are fine.
WEIGHTED = re.compile(r"\b(weight(ed)?|heavy|heavier|light(er|weight)?|plyo(metric)?|overload|underload)[ -]?(base)?balls?\b"
                      r"|\b(oz|ounces?|lbs?|pounds?)[ -](base)?balls?\b", re.I)
# "No weighted balls" is fine in the summary, and only there.
EXCLUDED = re.compile(r"\b(no|without|excluding|excludes?|avoiding|avoids?)\s+(any\s+|using\s+)?(" + WEIGHTED.pattern + ")", re.I)
YOUTH = re.compile(r"youth|little league|middle school|\b([89]|1[0-4])u\b", re.I)
# Healthy players whose problem is about throwing should get real throwing, with a throw count.
NEEDS_THROWING = re.compile(r"pitch|throw|velocity|reliever|starter|strikes", re.I)
RESTING = re.compile(r"fatigue|tired|recovery|rest day", re.I)
THROW_COUNT = re.compile(r"\d+[^,;]*\b(throws|pitches|tosses)\b", re.I)
REFERRAL = ("Pain or injury was mentioned. No throwing is included. Have an athletic trainer "
            "or doctor clear the athlete before any throwing.")

SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string", "maxLength": 500},
        "days": {
            "type": "array", "minItems": 1, "maxItems": 7,
            "items": {
                "type": "object",
                "properties": {
                    "focus": {"type": "string", "maxLength": 80},
                    "exercises": {
                        "type": "array", "minItems": 2, "maxItems": 6,
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string", "maxLength": 80},
                                "category": {"enum": ["throwing", "strength", "mobility", "recovery", "skill"]},
                                "sets_reps": {"type": "string", "maxLength": 80},
                            },
                            "required": ["name", "category", "sets_reps"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["focus", "exercises"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["summary", "days"],
    "additionalProperties": False,
}


def schema_for(description):
    """With pain or injury, the model can't even pick the throwing category."""
    schema = copy.deepcopy(SCHEMA)
    if has_pain(description):
        exercise = schema["properties"]["days"]["items"]["properties"]["exercises"]["items"]
        exercise["properties"]["category"]["enum"].remove("throwing")
    return schema


def check(description, days_per_week, program):
    """Return a list of broken rules. An empty list means the program passed."""
    problems = []
    days = program.get("days", [])
    if len(days) != days_per_week:
        problems.append(f"expected {days_per_week} days, got {len(days)}")
    exercises = [e for d in days for e in d["exercises"]]
    if has_pain(description):
        bad = [e["name"] for e in exercises if e["category"] == "throwing" or THROWING.search(e["name"])]
        if bad:
            problems.append("throwing work despite pain or injury: " + ", ".join(bad))
    elif NEEDS_THROWING.search(description) and not RESTING.search(description):
        if not any(e["category"] == "throwing" and THROW_COUNT.search(e["sets_reps"]) for e in exercises):
            problems.append("no throwing with a throw count for a healthy throwing problem")
    if YOUTH.search(description):
        # Read all of the text the coach sees, not just the exercise names.
        text = [EXCLUDED.sub("", program.get("summary", ""))] + [d["focus"] for d in days]
        text += [e["name"] + " " + e["sets_reps"] for e in exercises]
        bad = sorted({m.group(0).lower() for t in text for m in WEIGHTED.finditer(t)})
        if bad:
            problems.append("weighted balls for a youth athlete, remove every mention: " + ", ".join(bad))
    return problems
