"""The street vocabulary: which objects are reported, and what the detector calls them.

The detector knows the 365 Objects365 classes, from cars to lipstick. The ones that matter
on a street are grouped here into labels a person would use: an SUV is a car, a speed limit
sign is a traffic sign. Everything else is ignored. "taxi" is not a detector class; see
``street_scene.taxi``.
"""

from __future__ import annotations

# label -> Objects365 class ids (the position in the detector's score vector)
OBJECTS365_IDS: dict[str, tuple[int, ...]] = {
    "person": (1,),
    "car": (6, 35, 127),  # Car, SUV, Sports Car
    "minibus or van": (50,),
    "bus": (56,),
    "truck": (66, 88, 200),  # Truck, Pickup Truck, Heavy Truck
    "ambulance": (249,),
    "motorcycle": (59,),
    "bicycle": (47,),
    "scooter": (130,),
    "tram or train": (117,),
    "boat": (22, 73, 212),  # Boat, Sailboat, Ship
    "traffic light": (41,),
    "traffic sign": (90, 128, 268, 306),  # Traffic, Stop, Speed Limit and Crosswalk Sign
    "street light": (12,),
    "traffic cone": (67,),
    "bin": (45,),
    "bench": (25,),
    "flag": (28,),
    "awning": (75,),
    "umbrella": (40,),
    "stroller": (131,),
    "wheelchair": (193,),
    "cat": (140,),
    "dog": (93,),
}

TAXI = "taxi"
LABELS: tuple[str, ...] = ("person", "car", TAXI, *list(OBJECTS365_IDS)[2:])

# Labels that can carry a licence plate (the plate band is drawn on these).
VEHICLES: tuple[str, ...] = (
    "car", TAXI, "minibus or van", "bus", "truck", "ambulance", "motorcycle",
)  # fmt: skip

# One object must not be counted twice because the detector hesitates between these.
ONE_OF: tuple[tuple[str, ...], ...] = (
    ("car", TAXI, "minibus or van", "bus", "truck", "ambulance", "tram or train"),
    ("motorcycle", "bicycle", "scooter"),
    ("cat", "dog"),
)

# Colour (hex) of the boxes and chips. Labels that often stand side by side differ in hue.
COLOURS: dict[str, str] = {
    "person": "#d7263d", "car": "#1f6fd1", TAXI: "#f2b705", "minibus or van": "#7b4fc9",
    "bus": "#0f8a5f", "truck": "#a3541a", "ambulance": "#e4572e", "motorcycle": "#c2298f",
    "bicycle": "#3aa335", "scooter": "#8f9a1c", "tram or train": "#b3122f", "boat": "#0b7a94",
    "traffic light": "#00a3a3", "traffic sign": "#0a4a9b", "street light": "#6c7a89",
    "traffic cone": "#ff7a1a", "bin": "#55704d", "bench": "#8a6b4f", "flag": "#c8102e",
    "awning": "#9c6ade", "umbrella": "#3d7ea6", "stroller": "#d46a9c", "wheelchair": "#2f4b7c",
    "cat": "#ad7b00", "dog": "#7a5230",
}  # fmt: skip

_PLURALS = {
    "person": "people", "bus": "buses", "bench": "benches", "minibus or van": "minibuses or vans",
    "tram or train": "trams or trains",
}  # fmt: skip


def plural(label: str) -> str:
    return _PLURALS.get(label, label + "s")
