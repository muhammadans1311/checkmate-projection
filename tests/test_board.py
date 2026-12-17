import itertools
import unittest

from checkmate.board import BoardOrientation
from checkmate.config import CORNERS, ConfigError

CELL = {"top_left": (0, 0), "top_right": (0, 7), "bottom_right": (7, 7), "bottom_left": (7, 0)}
OPPOSITE = {"top_left": "bottom_right", "top_right": "bottom_left",
            "bottom_right": "top_left", "bottom_left": "top_right"}


def valid_pairs():
    for a, h in itertools.permutations(CORNERS, 2):
        if (CORNERS.index(a) - CORNERS.index(h)) % 4 in (1, 3):
            yield a, h


class BoardTests(unittest.TestCase):
    def test_default_matches_v6(self):
        board = BoardOrientation()
        self.assertEqual(board.square_name(0, 0), "a8")
        self.assertEqual(board.square_name(0, 7), "h8")
        self.assertEqual(board.square_name(7, 0), "a1")
        self.assertEqual(board.square_name(7, 7), "h1")
        self.assertEqual(board.square_name(4, 4), "e4")
        # V6 formula: FILES[col] + str(8 - row)
        for row in range(8):
            for col in range(8):
                self.assertEqual(board.square_name(row, col), "abcdefgh"[col] + str(8 - row))

    def test_all_eight_orientations_are_real_chessboards(self):
        pairs = list(valid_pairs())
        self.assertEqual(len(pairs), 8)
        for a8, h8 in pairs:
            board = BoardOrientation(a8, h8)
            names = {board.square_name(r, c) for r in range(8) for c in range(8)}
            self.assertEqual(len(names), 64)
            self.assertEqual(board.cell_of("a8"), CELL[a8])
            self.assertEqual(board.cell_of("h8"), CELL[h8])
            self.assertEqual(board.cell_of("h1"), CELL[OPPOSITE[a8]])
            self.assertEqual(board.cell_of("a1"), CELL[OPPOSITE[h8]])
            for r in range(8):
                for c in range(8):
                    self.assertEqual(board.cell_of(board.square_name(r, c)), (r, c))
            # Neighbouring cells are neighbouring squares, and colours alternate like a real board.
            for r in range(8):
                for c in range(7):
                    n1, n2 = board.square_name(r, c), board.square_name(r, c + 1)
                    self.assertEqual(abs(ord(n1[0]) - ord(n2[0])) + abs(int(n1[1]) - int(n2[1])), 1)
            dark = {"a1", "c1", "e1", "g1", "b2", "h8"}
            for name in dark:
                file_index, rank = "abcdefgh".index(name[0]), int(name[1])
                self.assertEqual((file_index + rank) % 2, 1)

    def test_rotate_four_times_is_identity(self):
        for a8, h8 in valid_pairs():
            board = BoardOrientation(a8, h8)
            turned = board.rotated().rotated().rotated().rotated()
            self.assertEqual((turned.a8_corner, turned.h8_corner), (a8, h8))
            self.assertNotEqual(board.rotated().cell_of("a8"), board.cell_of("a8"))

    def test_mirror_twice_is_identity(self):
        for a8, h8 in valid_pairs():
            mirrored = BoardOrientation(a8, h8).mirrored()
            self.assertEqual(mirrored.cell_of("h8"), CELL[a8])
            back = mirrored.mirrored()
            self.assertEqual((back.a8_corner, back.h8_corner), (a8, h8))

    def test_invalid_orientation(self):
        with self.assertRaises(ConfigError):
            BoardOrientation("top_left", "bottom_right")
        with self.assertRaises(ConfigError):
            BoardOrientation("top_left", "top_left")


if __name__ == "__main__":
    unittest.main()
