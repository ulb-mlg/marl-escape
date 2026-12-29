from dataclasses import dataclass

Cell = tuple[int, int]


MOVES = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (0, 0))


@dataclass(frozen=True)
class Door:
    a: Cell
    b: Cell
    buttons: tuple[Cell, ...]

    @property
    def edge(self):
        return frozenset((self.a, self.b))
