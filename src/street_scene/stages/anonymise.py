"""Stage 2: anonymisation. Runs before anything is counted, read or written.

The stage needs to know where people and vehicles are, so it calls the object detector on
the pixels it receives and keeps only the resulting *boxes* in the context (the count
stage reuses them). After this stage ``ctx.image`` holds redacted pixels and no reference
to the incoming image is kept.
"""

from __future__ import annotations

import numpy as np

from street_scene.config import AnonymiseConfig
from street_scene.redact import head_band, lower_band, obfuscate, plate_candidates
from street_scene.stages.base import Stage, register_stage
from street_scene.types import Detection, Redaction, SceneContext

VEHICLE_LABELS = ("car", "bus", "truck", "motorcycle")


def plan_redactions(
    image: np.ndarray,
    faces: list[Detection],
    detections: list[Detection],
    cfg: AnonymiseConfig,
) -> list[Redaction]:
    """Decide which regions to obfuscate. Pure function: no pixels are modified here."""
    if cfg.ignore_faces_on_traffic_lights:
        lights = [d.box for d in detections if d.label == "traffic light" and d.score >= 0.5]
        faces = [
            f
            for f in faces
            if f.score >= cfg.confident_face_score + 0.2
            or not any(light.contains_point(*f.box.center) for light in lights)
        ]
    redactions: list[Redaction] = [
        Redaction(face.box.expand(cfg.face_margin), "face", face.score) for face in faces
    ]

    persons = [d for d in detections if d.label == "person" and d.score >= cfg.person_score]
    for person in persons:
        # a face belongs to a person when its centre lies in the upper half of the box
        upper = head_band(person.box, 0.5)
        scores = [f.score for f in faces if upper.contains_point(*f.box.center)]
        best = max(scores, default=None)
        if cfg.strict and (best is None or best < cfg.confident_face_score):
            redactions.append(Redaction(person.box.expand(0.05), "person_strict", person.score))
        elif cfg.head_fallback and best is None:
            redactions.append(
                Redaction(head_band(person.box, cfg.head_band), "head_fallback", person.score)
            )

    if cfg.plates != "off":
        vehicles = [
            d for d in detections if d.label in VEHICLE_LABELS and d.score >= cfg.vehicle_score
        ]
        for vehicle in vehicles:
            candidates = plate_candidates(image, vehicle.box) if "heuristic" in cfg.plates else []
            redactions.extend(Redaction(c.expand(0.15), "plate") for c in candidates)
            band_always = cfg.plates == "band" or cfg.strict
            band_fallback = cfg.plates == "heuristic+band" and not candidates
            if band_always or band_fallback:
                redactions.append(
                    Redaction(
                        lower_band(vehicle.box, cfg.plate_band_top), "plate_band", vehicle.score
                    )
                )
    return redactions


def redacted_fraction(redactions: list[Redaction], width: int, height: int) -> float:
    """Share of the image area covered by at least one redaction."""
    from street_scene.metrics import boxes_to_mask

    if not redactions:
        return 0.0
    return float(boxes_to_mask([r.box for r in redactions], width, height).mean())


@register_stage
class AnonymiseStage(Stage):
    name = "anonymise"

    def run(self, ctx: SceneContext) -> None:
        cfg = self.config.anonymise
        needs_objects = (
            cfg.strict
            or cfg.head_fallback
            or cfg.ignore_faces_on_traffic_lights
            or cfg.plates != "off"
        )
        detections: list[Detection] = []
        if needs_objects:
            low = min(cfg.person_score, cfg.vehicle_score, self.config.count.lowest_threshold)
            detections = self.resources.object_detector.detect(ctx.image, low)
            ctx.detections = detections
        schedule = "tiles+zoom" if cfg.strict else cfg.face_schedule
        faces = self.resources.face_detector.detect(ctx.image, cfg.face_score, schedule)
        redactions = plan_redactions(ctx.image, faces, detections, cfg)
        ctx.image = obfuscate(ctx.image, [r.box for r in redactions], cfg.method, cfg.mosaic_cells)
        ctx.redactions = redactions
        ctx.anonymised = True
