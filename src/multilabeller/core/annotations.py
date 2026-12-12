from __future__ import annotations

import itertools
from dataclasses import dataclass, field

from .shapes import Shape

_ids = itertools.count(1)

#: ``source`` values. Detector results use ``"detector:<name>"``.
MANUAL = "manual"
FILE = "file"


def is_detector_source(source: str) -> bool:
    return source.startswith("detector:")


@dataclass(frozen=True, eq=False)
class Annotation:
    """One object on one image. Immutable; edits produce a copy with the same id."""

    shape: Shape
    source: str = MANUAL
    id: int = field(default_factory=lambda: next(_ids))

    def with_shape(self, shape: Shape, source: str | None = MANUAL) -> "Annotation":
        """Return an edited copy. By default an edit marks the annotation as manual
        (i.e. reviewed by a person), so edited detector output changes colour."""
        return Annotation(shape, self.source if source is None else source, self.id)
