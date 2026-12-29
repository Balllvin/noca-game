"""Pure-Python legal chess engine (zero python-chess dependency)."""

from __future__ import annotations

from dataclasses import dataclass

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

FILES = "abcdefgh"
RANKS = "12345678"

PIECE_VALUES: dict[str, int] = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}

_KNIGHT_DIRS = ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1))
_BISHOP_DIRS = ((-1, -1), (-1, 1), (1, -1), (1, 1))
_ROOK_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
_KING_DIRS = _BISHOP_DIRS + _ROOK_DIRS


def sq_index(file_idx: int, rank_idx: int) -> int:
    """Square index 0..63 where a1=0, h1=7, a8=56, h8=63."""
    return rank_idx * 8 + file_idx


def sq_to_name(sq: int) -> str:
    return FILES[sq & 7] + RANKS[sq >> 3]


def name_to_sq(name: str) -> int:
    if len(name) != 2 or name[0] not in FILES or name[1] not in RANKS:
        raise ValueError(f"Invalid square name: {name!r}")
    return sq_index(FILES.index(name[0]), RANKS.index(name[1]))


@dataclass(frozen=True)
class Move:
    src: int
    dst: int
    promotion: str = ""

    def uci(self) -> str:
        return sq_to_name(self.src) + sq_to_name(self.dst) + self.promotion

    @classmethod
    def from_uci(cls, text: str) -> Move:
        s = text.strip().lower()
        if len(s) not in (4, 5):
            raise ValueError(f"Invalid UCI move: {text!r}")
        promo = s[4] if len(s) == 5 else ""
        if promo and promo not in "qrbn":
            raise ValueError(f"Invalid promotion piece: {promo!r}")
        return cls(name_to_sq(s[:2]), name_to_sq(s[2:4]), promo)


class ChessBoard:
    """Complete FIDE legal-move state (castling, en passant, promotions, draws)."""

    __slots__ = ("squares", "turn", "castling", "ep_sq", "halfmove", "fullmove", "history")

    def __init__(self, fen: str = START_FEN) -> None:
        self.squares: list[str] = [""] * 64
        self.turn: str = "w"
        self.castling: str = ""
        self.ep_sq: int = -1
        self.halfmove: int = 0
        self.fullmove: int = 1
        self.history: dict[str, int] = {}
        self.set_fen(fen)

    def set_fen(self, fen: str) -> None:
        parts = fen.strip().split()
        if len(parts) < 4:
            raise ValueError(f"Invalid FEN: {fen!r}")
        rows = parts[0].split("/")
        if len(rows) != 8:
            raise ValueError(f"Invalid FEN board ranks: {fen!r}")
        sq_list = [""] * 64
        for r_fen, row in enumerate(rows):
            rank_idx = 7 - r_fen
            file_idx = 0
            for ch in row:
                if ch.isdigit():
                    file_idx += int(ch)
                elif ch in "PNBRQKpnbrqk":
                    if file_idx >= 8:
                        raise ValueError(f"FEN rank overflow: {fen!r}")
                    sq_list[sq_index(file_idx, rank_idx)] = ch
                    file_idx += 1
                else:
                    raise ValueError(f"Invalid FEN piece {ch!r} in {fen!r}")
            if file_idx != 8:
                raise ValueError(f"FEN rank width != 8: {fen!r}")
        self.squares = sq_list
        if parts[1] not in ("w", "b"):
            raise ValueError(f"Invalid side to move: {parts[1]!r}")
        self.turn = parts[1]
        self.castling = "" if parts[2] == "-" else "".join(c for c in "KQkq" if c in parts[2])
        self.ep_sq = -1 if parts[3] == "-" else name_to_sq(parts[3])
        self.halfmove = int(parts[4]) if len(parts) >= 5 else 0
        self.fullmove = int(parts[5]) if len(parts) >= 6 else 1
        key = self.position_key()
        self.history = {key: 1}

    def copy(self) -> ChessBoard:
        b = ChessBoard.__new__(ChessBoard)
        b.squares = self.squares.copy()
        b.turn = self.turn
        b.castling = self.castling
        b.ep_sq = self.ep_sq
        b.halfmove = self.halfmove
        b.fullmove = self.fullmove
        b.history = self.history.copy()
        return b

    def _board_fen(self) -> str:
        rows: list[str] = []
        for rank_idx in range(7, -1, -1):
            empties = 0
            chars: list[str] = []
            for file_idx in range(8):
                p = self.squares[sq_index(file_idx, rank_idx)]
                if not p:
                    empties += 1
                else:
                    if empties:
                        chars.append(str(empties))
                        empties = 0
                    chars.append(p)
            if empties:
                chars.append(str(empties))
            rows.append("".join(chars))
        return "/".join(rows)

    def position_key(self) -> str:
        ep = "-" if self.ep_sq < 0 else sq_to_name(self.ep_sq)
        return f"{self._board_fen()} {self.turn} {self.castling or '-'} {ep}"

    def fen(self) -> str:
        return f"{self.position_key()} {self.halfmove} {self.fullmove}"

    def piece_at(self, sq: int) -> str:
        return self.squares[sq]

    def king_square(self, color: str) -> int:
        target = "K" if color == "w" else "k"
        for i, p in enumerate(self.squares):
            if p == target:
                return i
        raise ValueError(f"King {target!r} missing from board.")

    def is_square_attacked(self, sq: int, by_color: str) -> bool:
        f = sq & 7
        r = sq >> 3
        board = self.squares

        if by_color == "w":
            if r > 0:
                if f > 0 and board[sq_index(f - 1, r - 1)] == "P":
                    return True
                if f < 7 and board[sq_index(f + 1, r - 1)] == "P":
                    return True
            knight, bishop, rook, queen, king = "N", "B", "R", "Q", "K"
        else:
            if r < 7:
                if f > 0 and board[sq_index(f - 1, r + 1)] == "p":
                    return True
                if f < 7 and board[sq_index(f + 1, r + 1)] == "p":
                    return True
            knight, bishop, rook, queen, king = "n", "b", "r", "q", "k"

        for df, dr in _KNIGHT_DIRS:
            nf, nr = f + df, r + dr
            if 0 <= nf < 8 and 0 <= nr < 8 and board[sq_index(nf, nr)] == knight:
                return True

        for df, dr in _KING_DIRS:
            nf, nr = f + df, r + dr
            if 0 <= nf < 8 and 0 <= nr < 8 and board[sq_index(nf, nr)] == king:
                return True

        for df, dr in _BISHOP_DIRS:
            nf, nr = f + df, r + dr
            while 0 <= nf < 8 and 0 <= nr < 8:
                p = board[sq_index(nf, nr)]
                if p:
                    if p == bishop or p == queen:
                        return True
                    break
                nf += df
                nr += dr

        for df, dr in _ROOK_DIRS:
            nf, nr = f + df, r + dr
            while 0 <= nf < 8 and 0 <= nr < 8:
                p = board[sq_index(nf, nr)]
                if p:
                    if p == rook or p == queen:
                        return True
                    break
                nf += df
                nr += dr

        return False

    def is_in_check(self, color: str | None = None) -> bool:
        c = self.turn if color is None else color
        opp = "b" if c == "w" else "w"
        return self.is_square_attacked(self.king_square(c), opp)

    def _is_own(self, piece: str, color: str) -> bool:
        return bool(piece) and (piece.isupper() if color == "w" else piece.islower())

    def _pseudo_legal_moves(self) -> list[Move]:
        moves: list[Move] = []
        color = self.turn
        opp = "b" if color == "w" else "w"
        board = self.squares

        for sq, p in enumerate(board):
            if not self._is_own(p, color):
                continue
            f = sq & 7
            r = sq >> 3
            pt = p.lower()

            if pt == "p":
                dr = 1 if color == "w" else -1
                start_rank = 1 if color == "w" else 6
                promo_rank = 7 if color == "w" else 0
                nr = r + dr
                if 0 <= nr < 8:
                    fwd = sq_index(f, nr)
                    if not board[fwd]:
                        if nr == promo_rank:
                            for pr in ("q", "r", "b", "n"):
                                moves.append(Move(sq, fwd, pr))
                        else:
                            moves.append(Move(sq, fwd))
                            if r == start_rank:
                                fwd2 = sq_index(f, r + 2 * dr)
                                if not board[fwd2]:
                                    moves.append(Move(sq, fwd2))
                    for df in (-1, 1):
                        nf = f + df
                        if 0 <= nf < 8:
                            cap = sq_index(nf, nr)
                            target = board[cap]
                            if target and self._is_own(target, opp):
                                if nr == promo_rank:
                                    for pr in ("q", "r", "b", "n"):
                                        moves.append(Move(sq, cap, pr))
                                else:
                                    moves.append(Move(sq, cap))
                            elif cap == self.ep_sq:
                                moves.append(Move(sq, cap))
            elif pt == "n":
                for df, dr in _KNIGHT_DIRS:
                    nf, nr = f + df, r + dr
                    if 0 <= nf < 8 and 0 <= nr < 8:
                        dst = sq_index(nf, nr)
                        if not self._is_own(board[dst], color):
                            moves.append(Move(sq, dst))
            elif pt in ("b", "r", "q"):
                dirs = _BISHOP_DIRS if pt == "b" else (_ROOK_DIRS if pt == "r" else _KING_DIRS)
                for df, dr in dirs:
                    nf, nr = f + df, r + dr
                    while 0 <= nf < 8 and 0 <= nr < 8:
                        dst = sq_index(nf, nr)
                        target = board[dst]
                        if not target:
                            moves.append(Move(sq, dst))
                        elif self._is_own(target, opp):
                            moves.append(Move(sq, dst))
                            break
                        else:
                            break
                        nf += df
                        nr += dr
            elif pt == "k":
                for df, dr in _KING_DIRS:
                    nf, nr = f + df, r + dr
                    if 0 <= nf < 8 and 0 <= nr < 8:
                        dst = sq_index(nf, nr)
                        if not self._is_own(board[dst], color):
                            moves.append(Move(sq, dst))
                if color == "w" and sq == 4 and not self.is_square_attacked(4, "b"):
                    if "K" in self.castling and not board[5] and not board[6]:
                        if not self.is_square_attacked(5, "b") and not self.is_square_attacked(6, "b"):
                            moves.append(Move(4, 6))
                    if "Q" in self.castling and not board[3] and not board[2] and not board[1]:
                        if not self.is_square_attacked(3, "b") and not self.is_square_attacked(2, "b"):
                            moves.append(Move(4, 2))
                elif color == "b" and sq == 60 and not self.is_square_attacked(60, "w"):
                    if "k" in self.castling and not board[61] and not board[62]:
                        if not self.is_square_attacked(61, "w") and not self.is_square_attacked(62, "w"):
                            moves.append(Move(60, 62))
                    if "q" in self.castling and not board[59] and not board[58] and not board[57]:
                        if not self.is_square_attacked(59, "w") and not self.is_square_attacked(58, "w"):
                            moves.append(Move(60, 58))
        return moves

    def _apply_unchecked(self, move: Move) -> tuple[str, str, int, int, int, str]:
        """Mutate board in place and return undo record."""
        board = self.squares
        piece = board[move.src]
        captured = board[move.dst]
        prev_castling = self.castling
        prev_ep = self.ep_sq
        prev_half = self.halfmove
        prev_full = self.fullmove

        board[move.src] = ""
        # Handle en passant capture.
        if piece.lower() == "p" and move.dst == self.ep_sq and not captured:
            cap_sq = move.dst - 8 if self.turn == "w" else move.dst + 8
            captured = board[cap_sq]
            board[cap_sq] = ""

        placed = (move.promotion.upper() if self.turn == "w" else move.promotion.lower()) if move.promotion else piece
        board[move.dst] = placed

        # Handle castling rook hop.
        if piece == "K" and move.src == 4 and move.dst == 6:
            board[7], board[5] = "", "R"
        elif piece == "K" and move.src == 4 and move.dst == 2:
            board[0], board[3] = "", "R"
        elif piece == "k" and move.src == 60 and move.dst == 62:
            board[63], board[61] = "", "r"
        elif piece == "k" and move.src == 60 and move.dst == 58:
            board[56], board[59] = "", "r"

        # Update castling rights.
        c = self.castling
        if c:
            if move.src == 4 or move.dst == 4:
                c = c.replace("K", "").replace("Q", "")
            if move.src == 60 or move.dst == 60:
                c = c.replace("k", "").replace("q", "")
            if move.src == 7 or move.dst == 7:
                c = c.replace("K", "")
            if move.src == 0 or move.dst == 0:
                c = c.replace("Q", "")
            if move.src == 63 or move.dst == 63:
                c = c.replace("k", "")
            if move.src == 56 or move.dst == 56:
                c = c.replace("q", "")
            self.castling = c

        # Update en passant square.
        if piece.lower() == "p" and abs(move.dst - move.src) == 16:
            self.ep_sq = (move.src + move.dst) >> 1
        else:
            self.ep_sq = -1

        self.halfmove = 0 if (piece.lower() == "p" or captured) else self.halfmove + 1
        if self.turn == "b":
            self.fullmove += 1
        self.turn = "b" if self.turn == "w" else "w"
        return piece, captured, prev_ep, prev_half, prev_full, prev_castling

    def _undo_unchecked(self, move: Move, undo: tuple[str, str, int, int, int, str]) -> None:
        piece, captured, prev_ep, prev_half, prev_full, prev_castling = undo
        board = self.squares
        self.turn = "b" if self.turn == "w" else "w"
        self.ep_sq = prev_ep
        self.halfmove = prev_half
        self.fullmove = prev_full
        self.castling = prev_castling

        board[move.src] = piece
        if piece.lower() == "p" and move.dst == prev_ep and captured:
            board[move.dst] = ""
            cap_sq = move.dst - 8 if self.turn == "w" else move.dst + 8
            board[cap_sq] = captured
        else:
            board[move.dst] = captured

        if piece == "K" and move.src == 4 and move.dst == 6:
            board[7], board[5] = "R", ""
        elif piece == "K" and move.src == 4 and move.dst == 2:
            board[0], board[3] = "R", ""
        elif piece == "k" and move.src == 60 and move.dst == 62:
            board[63], board[61] = "r", ""
        elif piece == "k" and move.src == 60 and move.dst == 58:
            board[56], board[59] = "r", ""

    def legal_moves(self) -> list[Move]:
        mover = self.turn
        out: list[Move] = []
        for mv in self._pseudo_legal_moves():
            undo = self._apply_unchecked(mv)
            if not self.is_in_check(mover):
                out.append(mv)
            self._undo_unchecked(mv, undo)
        return out

    def is_legal(self, move: Move) -> bool:
        return move in self.legal_moves()

    def push(self, move: Move) -> None:
        if not self.is_legal(move):
            raise ValueError(f"Illegal move {move.uci()} for FEN {self.fen()}")
        self._apply_unchecked(move)
        key = self.position_key()
        self.history[key] = self.history.get(key, 0) + 1

    def push_uci(self, uci: str) -> Move:
        mv = Move.from_uci(uci)
        self.push(mv)
        return mv

    def is_checkmate(self) -> bool:
        return self.is_in_check() and not self.legal_moves()

    def is_stalemate(self) -> bool:
        return (not self.is_in_check()) and not self.legal_moves()

    def is_insufficient_material(self) -> bool:
        pieces = [p for p in self.squares if p and p.lower() != "k"]
        if not pieces:
            return True
        if len(pieces) == 1 and pieces[0].lower() in ("n", "b"):
            return True
        if len(pieces) == 2 and all(p.lower() == "b" for p in pieces):
            # Two bishops on same square color cannot mate.
            bsqs = [i for i, p in enumerate(self.squares) if p.lower() == "b"]
            if ((bsqs[0] & 7) + (bsqs[0] >> 3)) % 2 == ((bsqs[1] & 7) + (bsqs[1] >> 3)) % 2:
                return True
        return False

    def is_draw(self) -> bool:
        if self.is_stalemate():
            return True
        if self.halfmove >= 100:
            return True
        if self.history.get(self.position_key(), 0) >= 3:
            return True
        if self.is_insufficient_material():
            return True
        return False

    def outcome(self) -> tuple[bool, str | None, str]:
        """Return (terminated, winner_color_or_None, reason)."""
        if self.is_checkmate():
            winner = "b" if self.turn == "w" else "w"
            return True, winner, "checkmate"
        if self.is_stalemate():
            return True, None, "stalemate"
        if self.halfmove >= 100:
            return True, None, "fifty_move"
        if self.history.get(self.position_key(), 0) >= 3:
            return True, None, "threefold_repetition"
        if self.is_insufficient_material():
            return True, None, "insufficient_material"
        return False, None, "ongoing"

    def material_balance_white(self) -> int:
        total = 0
        for p in self.squares:
            if not p:
                continue
            v = PIECE_VALUES[p.lower()]
            total += v if p.isupper() else -v
        return total

    def perft(self, depth: int) -> int:
        if depth == 0:
            return 1
        mover = self.turn
        total = 0
        for mv in self._pseudo_legal_moves():
            undo = self._apply_unchecked(mv)
            if not self.is_in_check(mover):
                total += 1 if depth == 1 else self.perft(depth - 1)
            self._undo_unchecked(mv, undo)
        return total
