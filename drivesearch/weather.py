from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np


REFERENCES = {
    "clear": (
        "a dashcam photo on a clear day with a blue sky, good visibility, and a dry road",
        "a clear blue sky with scattered clouds and a crisp unobstructed view far down a road",
        "a daytime view of a road in fine weather with a mostly clear sky and clear visibility",
    ),
    "sunny": (
        "a dashcam image of a road on a bright sunny day with blue sky and direct sunlight",
        "a road on a sunny day, brightly lit by the sun with distinct shadows",
        "clear blue sky above a road in bright midday sunshine",
    ),
    "fog": (
        "a dashcam image of a road in dense fog and reduced visibility",
        "a road at night in dense fog with mist glowing around streetlights, hazy low visibility",
        "thick fog obscuring vehicles and distant objects on a road, a pale mist in the air",
        "a dashcam view into thick nighttime fog with bright rings around streetlights and headlights",
    ),
    "snow": (
        "snow and slush covering the road and parked cars on a winter day",
        "a snowy road in a winter landscape with deep white snow on the ground and trees",
        "heavy snowfall on a road with snowflakes in the air and vehicles driving through the snow",
        "snow piled along the road and snow covering the ground in a winter street scene",
        "a road at night alongside large white piles of snow illuminated by street lights",
    ),
    "rain": (
        "rain droplets on the windshield while driving down a road in rain during the day",
        "a rainy dashcam view through a wet windshield with windshield wipers and a rain-slick road",
        "driving in rainfall, a windshield wiper sweeping water off the glass with gray rain clouds ahead",
        "a dashcam image of a road in rainy weather with falling rain",
        "view from the passenger seat through a windshield with scattered raindrops and streaks of water",
    ),
    "night": (
        "a road at night with a dark black sky and crisp well-defined streetlights in clear air",
        "a road at twilight with cold blue light, before sunrise or after sunset",
    ),
    "clear_night": (
        "an urban street at night with sharp buildings, a dark sky and a round headlight beam on the pavement",
        "a first-person bicycle ride at night on a city street with a bright bicycle headlight on the pavement and clear air",
        "an unobstructed view of a city street after dark with sharp buildings and pinpoint streetlights",
        "a winter street at night with snowbanks and street lights, in clear air with good visibility",
    ),
    "overcast": (
        "a dry road on a gray overcast day with a solid gray and cloud-filled sky",
        "a road under bright white overcast cloud cover on a dry day",
    ),
    "water": (
        "a wide flooded field with standing water reflecting the sky, a roadside flood after a storm",
        "a road with puddles after the rain has stopped, a dry clean windshield",
    ),
    "graphics": (
        "a solid red screen, a monochromatic title card or transition with no scenery",
        "a dark blank screen, not an outdoor view",
    ),
    "poor_daylight": (
        "a dashcam image of a road under a gray overcast sky without direct sunlight",
        "a snow-covered road on a gray winter day without direct sunlight",
        "a dashcam image of a road at night under a dark sky",
    ),
    "artificial_glare": (
        "two bright oncoming vehicle headlights glowing through fog on a dim road",
        "vehicle headlights and street lamps lighting up the mist around a dark road",
    ),
}


# Roadside snow can coexist with clear skies or rain. Use this description as
# positive search evidence without making it a veto for those other queries.
SEARCH_POSITIVES = {
    **REFERENCES,
    "snow": REFERENCES["snow"] + ("a winter highway with traffic on bare pavement and snow along the verges",),
}


@dataclass(frozen=True)
class WeatherRule:
    alternatives: tuple[str, ...]
    minimum: float
    margin: float


RULES = {
    "clear": WeatherRule(("poor_daylight", "fog", "snow", "rain", "overcast", "water", "graphics"), .105, .020),
    "sunny": WeatherRule(
        ("poor_daylight", "fog", "artificial_glare", "overcast", "night", "snow", "rain", "water", "graphics"),
        .100, .015,
    ),
    "fog": WeatherRule(("sunny", "clear", "snow", "rain", "clear_night", "graphics"), .105, .025),
    "snow": WeatherRule(("fog", "rain", "clear", "sunny", "overcast", "graphics"), .075, .015),
    "rain": WeatherRule(("fog", "snow", "clear", "sunny", "overcast", "night", "graphics"), .105, .025),
}

TERMS = {
    "clear": r"(?:clear(?: blue)?|blue) sk(?:y|ies)|clear (?:weather|day|conditions|visibility)",
    "sunny": r"sunny|suyyn|sunshine|(?:bright\s+|direct\s+)?sunlight|(?:the\s+)?sun",
    "fog": r"fog(?:gy)?|mist(?:y)?",
    "snow": r"snow(?:y|ing|fall)?",
    "rain": r"rain(?:y|ing|fall)?",
}
CONDITION = re.compile("|".join(rf"\b(?P<{name}>{terms})\b" for name, terms in TERMS.items()), re.I)
NEGATED = re.compile(r"\b(?:not|no|without|non)[\s-]+(?:very\s+|a\s+)?$", re.I)
ALTERNATIVE = (
    rf"{TERMS['sunny']}|fog(?:gy)?|mist(?:y)?|snow(?:y|ing|fall)?|rain(?:y|ing|fall)?|"
    r"cloudy|overcast|night|clear(?: skies| weather)?"
)
OR_BEFORE = re.compile(rf"\b(?:{ALTERNATIVE})\s+or\s+$", re.I)
OR_AFTER = re.compile(rf"^\s+or\s+(?:{ALTERNATIVE})\b", re.I)
OBJECT = {
    "sunny": re.compile(r"^[-\s]+(?:visors?|roofs?|glasses|shades?|screens?)\b", re.I),
    "fog": re.compile(r"^[-\s]+(?:lights?|lamps?)\b", re.I),
    "snow": re.compile(r"^[-\s]+(?:tires?|tyres?|chains?)\b", re.I),
}


def weather_intent(query):
    phrase = query.strip().rstrip(".!?").strip()
    if phrase.casefold() == "clear":
        return "clear", True
    conditions = set()
    for match in CONDITION.finditer(phrase):
        condition = match.lastgroup
        before, after = phrase[:match.start()], phrase[match.end():]
        if NEGATED.search(before):
            continue
        object_pattern = OBJECT.get(condition)
        if object_pattern and object_pattern.match(after):
            continue
        if OR_BEFORE.search(before) or OR_AFTER.match(after):
            return None, False
        conditions.add(condition)
    if len(conditions) != 1:
        return None, False
    condition = conditions.pop()
    standalone = re.fullmatch(
        rf"(?:very\s+)?(?:{TERMS[condition]})(?:\s+(?:weather|conditions|day))?", phrase, re.I,
    )
    return condition, standalone is not None


def weather_prompts(condition, query=None):
    positives = SEARCH_POSITIVES[condition]
    alternatives = tuple(prompt for name in RULES[condition].alternatives for prompt in REFERENCES[name])
    return positives + alternatives + ((query,) if query is not None else ())


def weather_scores(scores, condition, standalone, minimum=None, margin=None):
    positive_end = len(SEARCH_POSITIVES[condition])
    positive = scores[:, :positive_end].max(axis=1)
    alternatives = scores[:, positive_end:] if standalone else scores[:, positive_end:-1]
    competing = alternatives.max(axis=1)
    rule = RULES[condition]
    # Similarity floors reject weak evidence even when all alternatives score lower.
    floor = rule.minimum if minimum is None else minimum
    gap = rule.margin if margin is None else margin
    eligible = (positive >= floor) & (positive - competing >= gap)
    return np.where(eligible, positive if standalone else scores[:, -1], -np.inf)
