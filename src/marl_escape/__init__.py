"""Synchronous cooperative escape puzzles. Coordinates are (row, column)."""

from .actions import Action
from .game import Escape, EscapeSampler, two_rooms
from .layout import Door

__all__ = ["Action", "Door", "Escape", "EscapeSampler", "two_rooms"]
