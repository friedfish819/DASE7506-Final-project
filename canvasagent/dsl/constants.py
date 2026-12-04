"""Vocabulary shared by the generator, parser, renderer, and tests."""

SCHEMA_VERSION = "1.0.0"

BOS = "<BOS>"
EOS = "<EOS>"
PAD = "<PAD>"
UNK = "<UNK>"
INVALID = "<INVALID>"

ADD = "ADD"
CONNECT = "CONNECT"

SPECIAL_TOKENS = (PAD, BOS, EOS, UNK, INVALID)

SHAPES = ("circle", "square", "triangle", "star")
OBJECT_COLORS = ("red", "blue", "green", "yellow")
CONNECTION_COLORS = OBJECT_COLORS
CONNECTION_STYLES = ("arrow", "line")

CANVAS_WIDTH = 9
CANVAS_HEIGHT = 9
MIN_OBJECT_SIZE = 1
MAX_OBJECT_SIZE = 3
MAX_OBJECTS = 4
MAX_CONNECTIONS = 6
MAX_EDIT_STEPS = 3
