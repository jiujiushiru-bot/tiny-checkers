# Tiny checkers engine (rebuild): alpha-beta search, iterative deepening
# by fixed node count, transposition table, capture quiescence,
# piece-square evaluation. Deterministic: the node budget is fixed, there
# is no wall clock and no randomness, so the same position always yields
# the same move. Talks to the env at MAKEFUN_ENV_URL (POST /game, /move).
import json
import os
import sys
import urllib.error
import urllib.request

ENV = os.environ.get("MAKEFUN_ENV_URL")
if not ENV:
    sys.exit("MAKEFUN_ENV_URL is not set")

# The 32 dark squares, rank by rank from Black's side: a1 c1 e1 g1 b2 ...
RK = [i // 4 for i in range(32)]
FL = [(i % 4) * 2 + (i // 4) % 2 for i in range(32)]
# Direction offsets in (rank, file): 0 up-left, 1 up-right, 2 down-left,
# 3 down-right. Black men move up (0, 1); White men move down (2, 3).
DR = (1, 1, -1, -1)
DF = (-1, 1, -1, 1)
STEP = [[-1] * 4 for _ in range(32)]
LAND = [[-1] * 4 for _ in range(32)]
for sq in range(32):
    for d in range(4):
        r, f = RK[sq] + DR[d], FL[sq] + DF[d]
        if 0 <= r < 8 and 0 <= f < 8:
            STEP[sq][d] = r * 4 + f // 2
            r2, f2 = r + DR[d], f + DF[d]
            if 0 <= r2 < 8 and 0 <= f2 < 8:
                LAND[sq][d] = r2 * 4 + f2 // 2

# Piece-square bonuses: men like to advance and sit central, kings like
# the middle of the board.
ADV = []
CENT = []
for i in range(32):
    ADV.append(4 * RK[i] + (5 if 2 <= RK[i] <= 5 and 2 <= FL[i] <= 5 else 0))
    CENT.append(4 - max(abs(RK[i] - 3.5), abs(FL[i] - 3.5)))

MATE = 100000
NODE_BUDGET = 15000
NODES = 0
TT = {}


class OutOfNodes(Exception):
    pass


def call(path, body):
    req = urllib.request.Request(
        ENV + path,
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req) as res:
            return json.load(res)
    except urllib.error.HTTPError as e:
        sys.exit(f"{path}: HTTP {e.code} {e.read().decode(errors='replace')}")


def parse_pos(pos):
    """'bbbbbbbbbbbb........wwwwwwwwwwww b 0' -> (board, side, quiet plies).
    Pieces: 0 empty, 1 black man, 2 black king, 3 white man, 4 white king;
    side 0 is Black."""
    parts = pos.split()
    mp = {".": 0, "b": 1, "B": 2, "w": 3, "W": 4}
    return [mp[c] for c in parts[0]], 0 if parts[1] == "b" else 1, int(parts[2])


def mine(pc, side):
    return pc != 0 and (pc < 3) == (side == 0)


def dirs_for(pc, side):
    if pc in (2, 4):
        return (0, 1, 2, 3)
    return (0, 1) if side == 0 else (2, 3)


def crowns(pc, sq, side):
    return (pc == 1 and sq >= 28) or (pc == 3 and sq < 4)


def jumps(bd, sq, pc, side, path, taken, out):
    """Every multi-jump from sq. The board is mutated and restored."""
    again = False
    for d in dirs_for(pc, side):
        mid = STEP[sq][d]
        tgt = LAND[sq][d]
        if mid >= 0 and tgt >= 0 and bd[mid] and not mine(bd[mid], side) and not bd[tgt]:
            again = True
            victim = bd[mid]
            bd[mid] = 0
            bd[sq] = 0
            bd[tgt] = pc
            if crowns(pc, tgt, side):
                # Crowning ends the move even if the new king could jump on.
                out.append((path + [tgt], taken + [mid]))
            else:
                jumps(bd, tgt, pc, side, path + [tgt], taken + [mid], out)
            bd[mid] = victim
            bd[sq] = pc
            bd[tgt] = 0
    if not again and taken:
        out.append((path, taken))


def gen(bd, side):
    """Legal moves as (path, taken) pairs; captures are compulsory, and
    among captures the longest ones are tried first."""
    caps = []
    for sq in range(32):
        pc = bd[sq]
        if mine(pc, side):
            jumps(bd, sq, pc, side, [sq], [], caps)
    if caps:
        caps.sort(key=lambda mv: -len(mv[1]))
        return caps
    steps = []
    for sq in range(32):
        pc = bd[sq]
        if mine(pc, side):
            for d in dirs_for(pc, side):
                tgt = STEP[sq][d]
                if tgt >= 0 and not bd[tgt]:
                    steps.append(([sq, tgt], []))
    return steps


def do_move(bd, mv):
    path, taken = mv
    pc = bd[path[0]]
    bd[path[0]] = 0
    for c in taken:
        bd[c] = 0
    end = path[-1]
    if pc == 1 and end >= 28:
        pc = 2
    elif pc == 3 and end < 4:
        pc = 4
    bd[end] = pc


def evaluate(bd):
    """Static score from Black's point of view: man 100, king 160."""
    s = 0
    for i, pc in enumerate(bd):
        if pc == 1:
            s += 100 + ADV[i]
        elif pc == 2:
            s += 160 + CENT[i]
        elif pc == 3:
            s -= 100 + ADV[31 - i]
        elif pc == 4:
            s -= 160 + CENT[31 - i]
    return s


def search(bd, side, depth, alpha, beta, ply, quiet):
    global NODES
    NODES += 1
    if NODES > NODE_BUDGET:
        raise OutOfNodes
    if quiet >= 40:
        return 0
    key = (bytes(bd), side)
    ent = TT.get(key)
    if ent and ent[0] >= depth:
        v = ent[1]
        if ent[2] == 0:
            return v
        if ent[2] == 1 and v > alpha:
            alpha = v
        elif ent[2] == 2 and v < beta:
            beta = v
        if alpha >= beta:
            return v
    moves = gen(bd, side)
    if not moves:
        return -MATE + ply
    if depth <= 0:
        # Quiescence: keep searching while captures are on the board,
        # up to 8 extra plies, then stand pat on the static score.
        if not moves[0][1] or depth <= -8:
            return evaluate(bd) if side == 0 else -evaluate(bd)
    if ent and ent[3] is not None:
        for k, mv in enumerate(moves):
            if tuple(mv[0]) == ent[3]:
                moves.insert(0, moves.pop(k))
                break
    best = -MATE
    best_path = None
    a = alpha
    for mv in moves:
        nb = bd[:]
        do_move(nb, mv)
        q = 0 if mv[1] else quiet + 1
        v = -search(nb, 1 - side, depth - 1, -beta, -a, ply + 1, q)
        if v > best:
            best = v
            best_path = mv[0]
        if v > a:
            a = v
        if a >= beta:
            break
    if best <= alpha:
        flag = 2
    elif best >= beta:
        flag = 1
    else:
        flag = 0
    TT[key] = (depth, best, flag, tuple(best_path) if best_path else None)
    return best


def move_to_path(ms):
    path = []
    for i in range(0, len(ms), 2):
        f = ord(ms[i]) - 97
        r = int(ms[i + 1]) - 1
        path.append(r * 4 + f // 2)
    taken = []
    for a, c in zip(path, path[1:]):
        if abs(RK[c] - RK[a]) == 2:
            rm = (RK[a] + RK[c]) // 2
            fm = (FL[a] + FL[c]) // 2
            taken.append(rm * 4 + fm // 2)
    return (path, taken)


def greedy(legal, side):
    """Fallback when the search finds nothing: most captures first, then
    a crowning move, then the first move in the env's order."""
    def rank(ms):
        path, taken = move_to_path(ms)
        end = path[-1]
        crown = end >= 28 if side == 0 else end < 4
        return (-len(taken), not crown)
    return min(legal, key=rank)


def choose(pos, legal):
    global NODES
    if len(legal) == 1:
        return legal[0]
    bd, side, quiet = parse_pos(pos)
    cands = [(move_to_path(m), m) for m in legal]
    best = None
    NODES = 0
    try:
        d = 1
        while True:
            scored = []
            for mv, ms in cands:
                nb = bd[:]
                do_move(nb, mv)
                q = 0 if mv[1] else quiet + 1
                v = -search(nb, 1 - side, d - 1, -MATE, MATE, 1, q)
                scored.append((v, ms))
            scored.sort(key=lambda x: (-x[0], x[1]))
            best = scored[0][1]
            if scored[0][0] > MATE - 200 or scored[0][0] < -MATE + 200:
                break
            cands = [(move_to_path(ms), ms) for _, ms in scored]
            d += 1
    except OutOfNodes:
        pass
    return best or greedy(legal, side)


def main():
    while True:
        g = call("/game", {})
        if g["status"] == "done":
            break
        while g["status"] == "your_move":
            g = call("/move", {"game": g["game"], "move": choose(g["position"], g["legal_moves"])})
        print(f"game {g['game']}: {g['outcome']} by {g['reason']}", file=sys.stderr)
    print(f"done: {g.get('wins')} won, {g.get('draws')} drawn, {g.get('losses')} lost", file=sys.stderr)


if __name__ == "__main__":
    main()
