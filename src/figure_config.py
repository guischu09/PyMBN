"""Options of the network figures."""

from .ms_config import StrEnum


class BrainType(StrEnum):
    MICE_RAT = "mice/rat"
    HUMAN = "human"


class OutputFormat(StrEnum):
    PNG = "png"
    PDF = "pdf"
    SVG = "svg"
