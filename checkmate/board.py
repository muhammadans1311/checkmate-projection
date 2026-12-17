"""Chess square names for grid cells.

Grid cells are (row, col) as seen in the processed camera frame: row 0 at the
top, col 0 at the left. Settings name the camera-image corner where a8 is and
the neighbouring corner where h8 is. That fixes every square, including the
board's handedness. Default: a8 top-left, h8 top-right (the V5/V6 behaviour).
"""

from __future__ import annotations

from .config import BoardConfig, CORNERS

FILES = "abcdefgh"
_CORNER_CELL = {
    "top_left": (0, 0),
    "top_right": (0, 7),
    "bottom_right": (7, 7),
    "bottom_left": (7, 0),
}


class BoardOrientation:
    def __init__(self, a8_corner: str = "top_left", h8_corner: str = "top_right") -> None:
        BoardConfig(a8_corner, h8_corner).validate()
        ar, ac = _CORNER_CELL[a8_corner]
        hr, hc = _CORNER_CELL[h8_corner]
        file_step = ((hr - ar) // 7, (hc - ac) // 7)          # one file to the right on the board
        # Ranks go down (8 -> 1) towards the edge opposite the a8-h8 edge.
        if file_step[0] == 0:
            rank_step = (1 if ar == 0 else -1, 0)
        else:
            rank_step = (0, 1 if ac == 0 else -1)
        self.a8_corner = a8_corner
        self.h8_corner = h8_corner
        self._name_of: dict[tuple[int, int], str] = {}
        self._cell_of: dict[str, tuple[int, int]] = {}
        for file_index in range(8):
            for rank_down in range(8):
                row = ar + file_index * file_step[0] + rank_down * rank_step[0]
                col = ac + file_index * file_step[1] + rank_down * rank_step[1]
                name = f"{FILES[file_index]}{8 - rank_down}"
                self._name_of[(row, col)] = name
                self._cell_of[name] = (row, col)

    @classmethod
    def from_config(cls, board: BoardConfig) -> "BoardOrientation":
        return cls(board.a8_corner, board.h8_corner)

    def square_name(self, row: int, col: int) -> str:
        return self._name_of[(row, col)]

    def cell_of(self, square: str) -> tuple[int, int]:
        return self._cell_of[square.lower()]

    def rotated(self) -> "BoardOrientation":
        """Same board turned 90 degrees clockwise in the image (used by the R key)."""
        nxt = {c: CORNERS[(i + 1) % 4] for i, c in enumerate(CORNERS)}
        return BoardOrientation(nxt[self.a8_corner], nxt[self.h8_corner])

    def mirrored(self) -> "BoardOrientation":
        """Swap the a-file and h-file sides (used by the M key)."""
        return BoardOrientation(self.h8_corner, self.a8_corner)

    def describe(self) -> str:
        return f"a8 {self.a8_corner.replace('_', '-')}, h8 {self.h8_corner.replace('_', '-')}"
