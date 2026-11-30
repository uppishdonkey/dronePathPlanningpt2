#!/usr/bin/env python3
"""
multi_drone.py - final task: prescanned (SLAM) vs onboard-lidar multi-drone navigation in CoppeliaSim.

Needs drone_slam.py in the same folder (it provides the lidar model, occupancy grid and scan matching).

SETUP (once)
  1. Open your saved drone_scene.ttt, then File > Save scene as... multi_scene.ttt
     (the scene needs the Quadcopter with its 'target' inside it, and the ray sensor /SensorFront, range 2 m).
  2. python3 multi_drone.py build      # builds arena, 18 obstacles, 5 targets, 6 drones, 5 hidden proxies
  3. File > Save scene (Cmd+S) in CoppeliaSim.
  4. python3 multi_drone.py check      # sanity check: does the lidar see obstacles and other drones?

RUN
  python3 multi_drone.py scan                  # scout drone maps the arena -> arena_map.npz
  python3 multi_drone.py test1                 # five SENSORLESS drones fly paths planned on the scout's map
  python3 multi_drone.py test2                 # five drones with onboard LIDAR, no prior map
  python3 multi_drone.py compare               # scan (or load map) + test1 + test2 + comparison table
  options: --map arena_map.npz  --noise 0.25 (corrupt the prescan)  --odom-mult 2  --seed 1

Scenario (from the illustration): drone k flies to Target k. Drone 2 is the top-centre drone (it was
labelled "1" twice in the picture); drone 1 is the right-hand one. Edit STARTS / TARGETS below to change that.
"""
import argparse
import csv
import heapq
import math
import sys

import numpy as np

import drone_slam as ds
from drone_slam import Grid

# =============================================================================== scenario (metres)
ARENA = (-7.0, 7.0, -4.0, 4.0)
CYLINDERS = [(-3.58, 2.15), (-1.32, 1.21), (3.10, 2.36), (1.64, 0.94),
             (-3.10, -0.44), (1.19, -0.86), (1.19, -2.50), (3.54, -2.54)]
CYL_R = 0.45
BOXES = [(-1.64, 2.91), (0.51, 2.26), (4.57, 1.42), (-5.46, 1.73), (-0.03, 0.52),
         (-5.07, -0.04), (-0.88, -0.93), (3.21, -1.07), (-2.35, -2.20), (5.52, -1.74)]
BOX_SIZE = (1.0, 0.6)
OBST_H = 3.0
STARTS = {1: (5.96, 2.03), 2: (0.56, 3.44), 3: (-4.85, 3.17), 4: (-3.78, -3.18), 5: (4.92, -3.24)}
TARGETS = {1: (-5.77, -3.53), 2: (-2.82, 3.31), 3: (1.99, -3.66), 4: (5.97, 2.90), 5: (-6.01, 0.51)}
SCOUT_START = (-0.5, -3.4)
DRONE_NAMES = {0: 'Scout', 1: 'Drone1', 2: 'Drone2', 3: 'Drone3', 4: 'Drone4', 5: 'Drone5'}

# =============================================================================== parameters
CRUISE_ALT = 1.5
CLIMB = 0.4
V = 0.5                      # cruise speed of every drone (m/s)
DRONE_R = 0.30               # drone radius used for scoring and planning
COLLIDE_SEP = 2 * DRONE_R    # centre distance below this = drone-drone collision
SEP_PLAN = 0.8               # separation the coordinated planner tries to keep (m)
INFLATE = 0.50               # smallest planner keep-out radius around obstacles (fallback)
INFLATES = (0.60, 0.50)      # preferred keep-out radii, widest first
SOFT = 0.90
SOFT_W = 1.5
SCAN_EVERY = 5               # control ticks between lidar scans
REPLAN_EVERY = 1.5           # s, onboard replanning period (test 2)
SAFE = 1.0                   # reactive lidar safety distance
REP_SPEED = 0.6
LAND_RATE = 0.3
LAND_HOLD = 6.0              # s a landing drone is assumed to occupy the airspace (planner)
WP_TIMEOUT = 40.0


# =============================================================================== geometry (scoring only)
def obstacle_clearance(p):
    """Signed distance from point p to the nearest obstacle surface (metres), minus the drone radius."""
    best = 1e9
    for (x, y) in CYLINDERS:
        best = min(best, math.hypot(p[0] - x, p[1] - y) - CYL_R)
    hx, hy = BOX_SIZE[0] / 2, BOX_SIZE[1] / 2
    for (x, y) in BOXES:
        dx, dy = abs(p[0] - x) - hx, abs(p[1] - y) - hy
        d = math.hypot(max(dx, 0), max(dy, 0)) if (dx > 0 or dy > 0) else max(dx, dy)
        best = min(best, d)
    return best - DRONE_R


def boundary_samples():
    pts = []
    for (x, y) in CYLINDERS:
        for a in np.linspace(0, 2 * math.pi, 60, endpoint=False):
            pts.append((x + CYL_R * math.cos(a), y + CYL_R * math.sin(a)))
    hx, hy = BOX_SIZE[0] / 2, BOX_SIZE[1] / 2
    for (x, y) in BOXES:
        for t in np.linspace(-hx, hx, 11):
            pts += [(x + t, y - hy), (x + t, y + hy)]
        for t in np.linspace(-hy, hy, 7):
            pts += [(x - hx, y + t), (x + hx, y + t)]
    return np.array(pts)


def map_quality(grid):
    occ = np.argwhere(grid.occ())
    if len(occ) == 0:
        return dict(cells=0, recall=0.0, spurious=1.0)
    cx, cy = grid.world(occ[:, 0], occ[:, 1])
    cells = np.stack([cx, cy], 1)
    samples = boundary_samples()
    d_s = np.min(np.hypot(samples[:, None, 0] - cells[None, :, 0], samples[:, None, 1] - cells[None, :, 1]), axis=1)
    spurious = np.mean([obstacle_clearance((x, y)) + DRONE_R > 0.3 for x, y in cells])
    return dict(cells=len(occ), recall=float((d_s < 0.2).mean()), spurious=float(spurious))


# =============================================================================== planning
def costmaps(grid, start, goal, unknown_free, inflate=None):
    occ = grid.occ()
    blocked = occ if unknown_free else (~grid.free() | occ)
    hard = ds.dilate(blocked, (INFLATE if inflate is None else inflate) / grid.res, pad_value=False)
    soft = ds.dilate(blocked, SOFT / grid.res, pad_value=False)
    rc = int(0.4 / grid.res)
    for p in (start, goal):                     # we know we are standing at the start / must reach the goal
        i, j = (int(v) for v in grid.cell(p[0], p[1]))
        for di in range(-rc, rc + 1):
            for dj in range(-rc, rc + 1):
                if di * di + dj * dj <= rc * rc and grid.inside(i + di, j + dj):
                    hard[i + di, j + dj] = False
    return hard, soft


def disc_cells(grid, p, r):
    i0, j0 = (int(v) for v in grid.cell(p[0], p[1]))
    rc = int(math.ceil(r / grid.res))
    out = []
    for di in range(-rc, rc + 1):
        for dj in range(-rc, rc + 1):
            if (di * di + dj * dj) * grid.res ** 2 <= r * r and grid.inside(i0 + di, j0 + dj):
                out.append((i0 + di, j0 + dj))
    return out


def line_clear(grid, hard, p, q):
    n = max(2, int(math.hypot(q[0] - p[0], q[1] - p[1]) / (grid.res * 0.5)))
    i, j = grid.cell(np.linspace(p[0], q[0], n), np.linspace(p[1], q[1], n))
    return bool(grid.inside(i, j).all() and not hard[i, j].any())


def astar(grid, hard, soft, start, goal, extra=None):
    si, sj = (int(v) for v in grid.cell(start[0], start[1]))
    gi, gj = (int(v) for v in grid.cell(goal[0], goal[1]))
    if not (grid.inside(si, sj) and grid.inside(gi, gj)):
        return None
    g = np.full((grid.nx, grid.ny), np.inf)
    parent = {}
    g[si, sj] = 0.0
    heap = [(0.0, si, sj)]
    nb = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
          (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
    while heap:
        f, i, j = heapq.heappop(heap)
        if (i, j) == (gi, gj):
            break
        for di, dj, c in nb:
            ni, nj = i + di, j + dj
            if not grid.inside(ni, nj) or hard[ni, nj]:
                continue
            w = 1.0 + SOFT_W * soft[ni, nj] + (extra[ni, nj] if extra is not None else 0.0)
            ng = g[i, j] + c * w
            if ng < g[ni, nj]:
                g[ni, nj] = ng
                parent[(ni, nj)] = (i, j)
                heapq.heappush(heap, (ng + math.hypot(gi - ni, gj - nj), ni, nj))
    if not np.isfinite(g[gi, gj]):
        return None
    cells = [(gi, gj)]
    while cells[-1] != (si, sj):
        cells.append(parent[cells[-1]])
    cells.reverse()
    pts = [tuple(float(v) for v in grid.world(i, j)) for i, j in cells]
    pts[0], pts[-1] = tuple(start), tuple(goal)
    out, k = [pts[0]], 0
    while k < len(pts) - 1:
        m = len(pts) - 1
        while m > k + 1 and not line_clear(grid, hard, pts[k], pts[m]):
            m -= 1
        out.append(pts[m])
        k = m
    return out


class Traj:
    """A path flown at constant speed V after a start delay. Before the delay the drone hovers at the start;
    after arrival it holds the goal for LAND_HOLD seconds and is then assumed to be on the ground."""

    def __init__(self, path, delay):
        self.pts = np.array(path, float)
        seg = np.hypot(*np.diff(self.pts, axis=0).T) if len(self.pts) > 1 else np.zeros(0)
        self.s = np.concatenate([[0.0], np.cumsum(seg)])
        self.L = float(self.s[-1])
        self.delay = float(delay)
        self.end = self.delay + self.L / V

    def at(self, ts):
        s = np.clip(V * (np.asarray(ts) - self.delay), 0.0, self.L)
        x = np.interp(s, self.s, self.pts[:, 0])
        y = np.interp(s, self.s, self.pts[:, 1])
        gone = np.asarray(ts) > self.end + LAND_HOLD
        x, y = np.where(gone, np.nan, x), np.where(gone, np.nan, y)
        return x, y

    def ref(self, tau):
        """Reference position and velocity at mission time tau."""
        s = min(max(V * (tau - self.delay), 0.0), self.L)
        i = int(np.searchsorted(self.s, s, side='right')) - 1
        i = min(max(i, 0), len(self.pts) - 2) if len(self.pts) > 1 else 0
        if len(self.pts) < 2:
            return self.pts[0].copy(), np.zeros(2)
        a, b = self.pts[i], self.pts[i + 1]
        seglen = max(self.s[i + 1] - self.s[i], 1e-9)
        pos = a + (b - a) * (s - self.s[i]) / seglen
        vel = (b - a) / seglen * V if (tau > self.delay and s < self.L) else np.zeros(2)
        return pos, vel


TS = np.arange(0.0, 400.0, 0.25)


def conflicts(traj, others):
    x, y = traj.at(TS)
    for o in others:
        ox, oy = o.at(TS)
        d = np.hypot(x - ox, y - oy)
        if np.any(d[~np.isnan(d)] < SEP_PLAN):
            return True
    return False


def find_delay(path, others, max_delay=150.0):
    for d in np.arange(0.0, max_delay, 0.5):
        t = Traj(path, d)
        if not conflicts(t, others):
            return float(d)
    return None


def make_cands(grid, starts, goals, i, trajs, maps):
    """All distinct (finish time, path, delay) options for drone i given the already-planned drones."""
    m1 = np.zeros(maps[i][0][0].shape, bool)           # steer away from the other drones' take-off points ...
    for j in starts:
        if j != i:
            for (a, b) in disc_cells(grid, starts[j], 0.2):
                m1[a, b] = True
    m2 = m1.copy()                            # ... and away from the routes of higher-priority drones
    for t in trajs.values():
        for k in np.arange(0, t.end, 0.5):
            x, y = t.at(np.array([k]))
            if not np.isnan(x[0]):
                a, b = (int(v) for v in grid.cell(x[0], y[0]))
                if grid.inside(a, b):
                    m2[a, b] = True
    extras = [None,
              3.0 * ds.dilate(m1, 1.3 / grid.res, pad_value=False),
              3.0 * ds.dilate(m2, 1.3 / grid.res, pad_value=False),
              10.0 * ds.dilate(m2, 1.6 / grid.res, pad_value=False),
              30.0 * ds.dilate(m2, 2.0 / grid.res, pad_value=False)]
    others = list(trajs.values())
    cands, seen = [], set()
    for tier, (hard, soft) in enumerate(maps[i]):          # widest obstacle margin first
        for extra in extras:
            path = astar(grid, hard, soft, starts[i], goals[i], extra)
            if path is None:
                continue
            key = tuple((round(x, 1), round(y, 1)) for x, y in path)
            if key in seen:
                continue
            seen.add(key)
            d = find_delay(path, others)
            if d is not None:
                cands.append((d + ds_len(path) / V + 8.0 * tier, path, d, tier))
    cands.sort(key=lambda c: c[0])
    return cands


def plan_order(grid, starts, goals, order, maps, log, budget=30, branch=3):
    """Prioritised planning for ONE priority order, with backtracking. Each drone picks a path + start delay
    that keeps SEP_PLAN from every higher-priority drone. If a later drone gets stuck, the planner goes back and
    gives an earlier drone its next-best route (up to `budget` tries). Returns the best plan found."""
    best = {}
    left = [budget]

    def rec(k, trajs):
        nonlocal best
        if len(trajs) > len(best):
            best = dict(trajs)
        if k == len(order) or len(trajs) == len(order):
            return len(trajs) == len(order)
        if left[0] <= 0:
            return False
        i = order[k]
        cands = make_cands(grid, starts, goals, i, trajs, maps)
        chosen = cands[:branch]                       # fastest few ...
        seen_tiers = {c[3] for c in chosen}
        chosen += [c for c in cands[branch:] if c[3] not in seen_tiers][:1]   # ... plus one from the other margin level
        for fin, path, d, tier in chosen:
            left[0] -= 1
            t2 = dict(trajs)
            t2[i] = Traj(path, d)
            if rec(k + 1, t2):
                return True
            if left[0] <= 0:
                break
        return False

    rec(0, {})
    info = {}
    for i in order:
        info[i] = best.get(i)
        if info[i] is None:
            log.append('  drone %d: NO conflict-free plan found on this map' % i)
        else:
            t = info[i]
            log.append('  drone %d: %d waypoints, %.1f m, waits %.1f s before departing' % (i, len(t.pts), t.L, t.delay))
    return info


def coordinate(grid, starts, goals, unknown_free=False, tries=6, seed=0):
    """Searches over priority orders and keeps the one that plans the most drones, then finishes soonest.
    First tries to keep a wide margin (0.6 m) from obstacles where it can; if that cannot plan every drone,
    falls back to the plain 0.5 m margin."""
    ids = sorted(starts)
    overall = None
    for radii, n_orders in (((0.60, 0.50), 3), ((0.50,), tries)):
        maps, nominal = {}, {}
        for i in starts:
            maps[i] = [costmaps(grid, starts[i], goals[i], unknown_free, r) for r in radii]
            p = astar(grid, maps[i][-1][0], maps[i][-1][1], starts[i], goals[i])
            nominal[i] = ds_len(p) if p else 0.0
        orders = [sorted(ids, key=lambda i: -nominal[i]), sorted(ids, key=lambda i: nominal[i]), ids]
        rng = np.random.default_rng(seed)
        while len(orders) < n_orders:
            o = [int(v) for v in rng.permutation(ids)]
            if o not in orders:
                orders.append(o)
        print('  planning with obstacle margins %s m' % (list(radii),))
        best = None
        for order in orders[:max(n_orders, 3)]:
            log = []
            info = plan_order(grid, starts, goals, order, maps, log)
            planned = [t for t in info.values() if t is not None]
            score = (len(planned), -max([t.end for t in planned], default=1e9))
            print('  priority order %s -> %d/5 planned%s' % (order, len(planned), '' if not planned else ', all landed by t=%.0f s' % max(t.end for t in planned)))
            if best is None or score > best[0]:
                best = (score, order, info, log)
            if len(planned) == len(ids):
                break
        if overall is None or best[0] > overall[0]:
            overall = best
        if overall[0][0] == len(ids):
            break
    print('best priority order: %s' % (overall[1],))
    for l in overall[3]:
        print(l)
    return overall[2]


def ds_len(path):
    if not path or len(path) < 2:
        return 0.0
    return float(sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path[:-1], path[1:])))


# =============================================================================== simulation plumbing
TARGETS_BY_DRONE = {}


def index_targets(sim):
    """Run while the sim is STOPPED: remember which target dummy belongs to which drone."""
    TARGETS_BY_DRONE.clear()
    for h in sim.getObjectsInTree(sim.handle_scene):
        if sim.getObjectAlias(h, -1).split('#')[0] == 'target':
            p = sim.getObjectParent(h)
            if p != -1:
                TARGETS_BY_DRONE[sim.getObjectAlias(p, -1)] = h


def find_by_alias(sim, alias, root=None):
    if alias == 'target' and root is not None:
        return TARGETS_BY_DRONE.get(sim.getObjectAlias(root, -1))
    for h in sim.getObjectsInTree(sim.handle_scene):
        if sim.getObjectAlias(h, -1).split('#')[0] == alias:
            return h
    return None


def need(sim, path):
    try:
        return sim.getObject(path)
    except Exception:
        sys.exit("\nCould not find '%s' in the open scene. Run 'python3 multi_drone.py build' first "
                 "(with your Quadcopter scene open), or check the object names." % path)


class Ctx:
    def __init__(self, client, sim, args):
        index_targets(sim)
        self.client, self.sim, self.args = client, sim, args
        self.rng = np.random.default_rng(args.seed)
        self.mult = args.odom_mult
        self.world = sim.handle_world
        self.lidar = need(sim, '/SensorFront')
        self.dt = sim.getSimulationTimeStep()
        self.proxy = {i: need(sim, '/Proxy%d' % i) for i in range(1, 6)}
        self.k = 0
        self.agents = []
        self.min_sep = 99.0
        self.hit_pairs = set()
        self.log_t = -1.0

    def scan(self, tp):
        ranges = np.full(ds.N_BEAMS, np.nan)
        sim = self.sim
        for b in range(ds.N_BEAMS):
            ox = tp[0] + ds.SENSOR_FORWARD * math.cos(ds.ANGLES[b])
            oy = tp[1] + ds.SENSOR_FORWARD * math.sin(ds.ANGLES[b])
            sim.setObjectPose(self.lidar, [ox, oy, tp[2]] + ds.BEAM_QUATS[b], self.world)
            res, dist, *_ = sim.checkProximitySensor(self.lidar, sim.handle_all)
            if res > 0:
                ranges[b] = dist + ds.SENSOR_FORWARD + self.rng.normal(0, ds.RANGE_NOISE)
        return ranges

    def step(self):
        self.client.step()
        self.k += 1
        for a in self.agents:
            a.after_step()
        air = [a for a in self.agents if a.true[2] > 0.8 and a.state not in ('DONE',)]
        for x in range(len(air)):
            for y in range(x + 1, len(air)):
                d = float(np.hypot(*(air[x].true[:2] - air[y].true[:2])))
                self.min_sep = min(self.min_sep, d)
                if d < COLLIDE_SEP:
                    self.hit_pairs.add((air[x].idx, air[y].idx))
        t = self.sim.getSimulationTime()
        if t - self.log_t >= 10.0:
            self.log_t = t
            print('  t=%5.1fs  ' % t + '  '.join('%s:%s(%.1f,%.1f)' % (a.name, a.state[:4], a.true[0], a.true[1])
                                                 for a in self.agents))

    def run(self, agents, tlimit):
        self.agents = agents
        started, t0 = False, 0.0
        while True:
            t = self.sim.getSimulationTime()
            if not started and all(a.state == 'READY' for a in agents):
                started, t0 = True, t
                for a in agents:
                    a.t0 = t0
                    a.state = 'FLY'
                print('--- all drones airborne and stable: mission clock starts ---')
            for a in agents:
                a.update(t)
            self.step()
            if started and all(a.state == 'DONE' for a in agents):
                return t0, t
            if started and t - t0 > tlimit:
                print('--- time limit reached ---')
                return t0, t
            if not started and t > 90:
                print('--- takeoff did not stabilise ---')
                return t0, t


# =============================================================================== one drone
class Agent:
    def __init__(self, ctx, idx, mode, goal=None, traj=None, grid=None, waypoints=None):
        self.ctx, self.sim = ctx, ctx.sim
        self.idx, self.mode = idx, mode
        self.name = DRONE_NAMES[idx]
        self.base = need(self.sim, '/' + self.name)
        self.target = find_by_alias(self.sim, 'target', self.base)
        if self.target is None:
            sys.exit('Drone %s has no child named "target".' % self.name)
        self.true = np.array(self.sim.getObjectPosition(self.base, ctx.world))
        self.est = self.true[:2].copy()
        self.tgt = self.true.copy()
        self.sim.setObjectPosition(self.target, list(self.tgt), ctx.world)
        self.goal = None if goal is None else np.array(goal, float)
        self.traj, self.grid, self.waypoints = traj, grid, waypoints
        self.state = 'TAKEOFF'
        self.stable = 0.0
        self.t0 = 0.0
        self.path, self.wi, self.last_plan = None, 1, -99.0
        self.path_goal = -1
        self.ranges = None
        self.wp_i, self.wp_t = 0, 0.0
        self.dist = 0.0
        self.min_clear = 99.0
        self.arrive_t = None
        self.trace = []
        self.hold_t = 0.0

    def after_step(self):
        now = np.array(self.sim.getObjectPosition(self.base, self.ctx.world))
        moved = now[:2] - self.true[:2]
        m = self.ctx.mult
        self.est = self.est + moved * (1 + ds.ODOM_SCALE_ERR * m) + self.ctx.rng.normal(0, ds.ODOM_NOISE * m, 2)
        self.true = now
        if self.state not in ('DONE',) and now[2] > 0.8:
            self.dist += float(np.hypot(*moved))
            self.min_clear = min(self.min_clear, obstacle_clearance(now))
        if self.ctx.k % 10 == 0 and self.state != 'DONE':
            self.trace.append(now[:2].copy())
        if self.idx in self.ctx.proxy and self.proxy_active:
            self.sim.setObjectPosition(self.ctx.proxy[self.idx], [now[0], now[1], now[2]], self.ctx.world)

    proxy_active = False

    # ------------------------------------------------------------------ helpers
    def apply(self, v):
        dt = self.ctx.dt
        sp = float(np.hypot(*v))
        if sp > 1.4 * V:
            v = v * (1.4 * V / sp)
        self.tgt[:2] += v * dt
        lead = self.tgt[:2] - self.true[:2]
        L = float(np.hypot(*lead))
        if L > ds.LEAD_MAX:
            self.tgt[:2] = self.true[:2] + lead / L * ds.LEAD_MAX
        self.sim.setObjectPosition(self.target, list(self.tgt), self.ctx.world)

    def perceive(self):
        self.ranges = self.ctx.scan(self.true)
        if self.mode == 'scout' and getattr(self.ctx.args, 'match', False):
            field = ds.likelihood_field(self.grid)
            self.est = ds.match_scan(self.grid, self.est, self.ranges, field)
        if self.grid is not None:
            self.grid.integrate(self.est, self.ranges)

    def repulsion(self, att):
        r = self.ranges
        if r is None:
            return np.zeros(2), 0.0
        m = ~np.isnan(r) & (r < SAFE)
        if not m.any():
            return np.zeros(2), 0.0
        w = (SAFE - r[m]) / SAFE
        dirs = np.stack([np.cos(ds.ANGLES[m]), np.sin(ds.ANGLES[m])], 1)
        push = -(w[:, None] * dirs).sum(0)
        pn = float(np.hypot(*push))
        strength = min(1.0, float(w.max()) * 1.5)
        out = (push / pn * REP_SPEED * strength) if pn > 1e-6 else np.zeros(2)
        a = att / (np.hypot(*att) + 1e-9)
        u = dirs[int(np.argmax(w))]
        if float(a @ u) > 0.3:                       # obstacle ahead: slide round it
            cross = a[0] * u[1] - a[1] * u[0]
            if abs(cross) < 0.1:                     # dead ahead: everyone goes to their RIGHT (no head-on dance)
                side = np.array([a[1], -a[0]])
            else:
                side = np.array([a[1], -a[0]]) if cross > 0 else np.array([-a[1], a[0]])
            out = out + side * 0.5 * strength
        return out, strength

    def head(self, wp, final=False):
        d = np.asarray(wp, float) - self.est
        dist = float(np.hypot(*d))
        speed = min(V, (0.8 * dist + 0.03) if final else (0.5 * dist + 0.1))
        return d / max(dist, 1e-9) * speed, dist

    # ------------------------------------------------------------------ state machine
    def update(self, t):
        s = self.state
        if s in ('DONE', 'IDLE'):
            return
        dt = self.ctx.dt
        if s == 'TAKEOFF':
            self.tgt[2] = min(self.tgt[2] + CLIMB * dt, CRUISE_ALT)
            ok = self.tgt[2] >= CRUISE_ALT and abs(self.true[2] - CRUISE_ALT) < 0.1
            self.stable = self.stable + dt if ok else 0.0
            self.apply(np.zeros(2))
            if self.stable > 2.0:
                self.state = 'READY'
                self.hold_t = 0.0
            return
        if s == 'READY':
            self.apply(np.zeros(2))
            return
        if s == 'LAND':
            self.tgt[2] = max(self.tgt[2] - LAND_RATE * dt, 0.05)
            v = np.zeros(2)
            if self.goal is not None:
                v = self.goal - self.est
                n = float(np.hypot(*v))
                v = v / n * 0.15 if n > 0.15 else v
            self.apply(v)
            self.hold_t = self.hold_t + dt if self.tgt[2] <= 0.06 else 0.0
            if self.true[2] < 0.15 or self.hold_t > 4.0:      # on the ground (or resting a little higher)
                self.state = 'DONE'
                self.proxy_active = False
                if self.idx in self.ctx.proxy:
                    self.sim.setObjectPosition(self.ctx.proxy[self.idx], [0, 0, -20], self.ctx.world)
            return
        # ---- FLY
        self.tgt[2] = CRUISE_ALT
        tau = t - self.t0
        if self.mode == 'ref':
            pos, vel = self.traj.ref(tau)
            v = vel + 2.0 * (pos - self.est)
            self.apply(v)
            if tau > self.traj.end and (np.hypot(*(self.goal - self.est)) < 0.10 or tau > self.traj.end + 6.0):
                self.arrive_t, self.state = tau, 'LAND'
            return
        if (self.ctx.k + self.idx) % SCAN_EVERY == 0:
            self.perceive()
        if self.mode == 'scout':
            if self.wp_t < self.t0:
                self.wp_t = self.t0
            wp = np.array(self.waypoints[self.wp_i])
            if self.path_goal != self.wp_i or t - self.last_plan >= REPLAN_EVERY:
                hard, soft = costmaps(self.grid, self.est, wp, True)
                p = astar(self.grid, hard, soft, self.est, wp)
                self.last_plan, self.path_goal = t, self.wp_i
                self.path, self.wi = (p if p else [tuple(self.est), tuple(wp)]), 1
            while self.wi < len(self.path) - 1 and np.hypot(*(np.array(self.path[self.wi]) - self.est)) < 0.35:
                self.wi += 1
            att, _ = self.head(np.array(self.path[self.wi]))
            if np.hypot(*(wp - self.est)) < 0.4 or t - self.wp_t > 30.0:
                self.wp_i += 1
                self.wp_t = t
                if self.wp_i >= len(self.waypoints):
                    self.arrive_t, self.state, self.goal = tau, 'LAND', None
                    return
            rep, _ = self.repulsion(att)
            self.apply(att + rep)
            return
        # mode == 'online' (test 2): own map, own planner, reactive safety
        if self.path is None or t - self.last_plan >= REPLAN_EVERY:
            hard, soft = costmaps(self.grid, self.est, self.goal, True)
            p = astar(self.grid, hard, soft, self.est, self.goal)
            self.last_plan = t
            if p:
                self.path, self.wi = p, 1
        if self.path and len(self.path) > 1:
            while self.wi < len(self.path) - 1 and np.hypot(*(np.array(self.path[self.wi]) - self.est)) < 0.35:
                self.wi += 1
            wp = self.path[self.wi]
        else:
            wp = self.goal
        att, _ = self.head(wp, final=(self.wi >= len(self.path) - 1) if self.path else True)
        rep, strength = self.repulsion(att)
        self.apply(att * (1.0 - 0.5 * strength) + rep)
        if np.hypot(*(self.goal - self.est)) < 0.12:
            self.arrive_t, self.state = tau, 'LAND'


# =============================================================================== runs
def sim_session(ctx_args, fn):
    client, sim = ds.connect()
    ctx = Ctx(client, sim, ctx_args)
    return client, sim, ctx


def park_others(ctx, active_idx):
    """Idle drones stay on the ground: their built-in script chases 'target', so put the target at their feet."""
    for idx in range(0, 6):
        if idx in active_idx:
            continue
        base = need(ctx.sim, '/' + DRONE_NAMES[idx])
        tgt = find_by_alias(ctx.sim, 'target', base)
        p = ctx.sim.getObjectPosition(base, ctx.world)
        ctx.sim.setObjectPosition(tgt, list(p), ctx.world)
    for i in range(1, 6):
        ctx.sim.setObjectPosition(ctx.proxy[i], [0, 0, -20], ctx.world)


def lawnmower(x0=-6.4, x1=6.4, ys=(-3.2, -1.6, 0.0, 1.6, 3.2)):
    wps, left = [], True
    for y in ys:
        a, b = (x0, x1) if left else (x1, x0)
        wps += [(a, y), (b, y)]
        left = not left
    return wps


def do_scan(args):
    """Steps 1+2 of the project, reused: one scout drone with lidar sweeps the arena and builds the SLAM map."""
    client, sim = ds.connect()
    ctx = Ctx(client, sim, args)
    ds.sim_start(client, sim)
    park_others(ctx, [0])
    grid = Grid(ARENA, 0.1)
    scout = Agent(ctx, 0, 'scout', grid=grid, waypoints=lawnmower())
    print('=== SCOUT: lawn-mower sweep with lidar + scan-matching SLAM ===')
    t0, t1 = ctx.run([scout], 600)
    ds.sim_stop(client, sim)
    q = map_quality(grid)
    print('\nScout mapping time %.0f s, flight %.0f m | map: %d occupied cells, outline recall %.0f%%, spurious %.0f%%'
          % (t1 - t0, scout.dist, q['cells'], 100 * q['recall'], 100 * q['spurious']))
    return grid, dict(time=t1 - t0, dist=scout.dist, quality=q, trace=scout.trace, hit=scout.min_clear < 0)


def save_map(grid, path):
    np.savez(path, L=grid.L, known=grid.known)


def load_map(path):
    d = np.load(path)
    g = Grid(ARENA, 0.1)
    if d['L'].shape != (g.nx, g.ny):
        sys.exit('%s was built for a different arena size.' % path)
    g.L, g.known = d['L'].copy(), d['known'].copy()
    return g


def corrupt(grid, level, rng):
    """drone_slam.add_noise, but keeping THIS arena's size (its Grid.copy() assumes the old 10x6 m arena,
    which put every noisy map in the wrong coordinate frame)."""
    old = Grid.copy

    def copy(self):
        g = Grid(ARENA, 0.1)
        g.L, g.known = self.L.copy(), self.known.copy()
        return g
    Grid.copy = copy
    try:
        return ds.add_noise(grid, level, rng)
    finally:
        Grid.copy = old


def run_test1(args, grid, scan_info):
    client, sim = ds.connect()
    ctx = Ctx(client, sim, args)
    rng = np.random.default_rng(args.seed + 7)
    if args.noise > 0:
        grid = corrupt(grid, args.noise, rng)
        print('prescan corrupted with noise level %.2f' % args.noise)
    print('\n=== TEST 1: five sensorless drones, paths planned on the scout\'s map ===')
    print('coordinated planning (prioritised, longest route first):')
    info = coordinate(grid, STARTS, TARGETS)
    ds.sim_start(client, sim)
    flying = [i for i in range(1, 6) if info.get(i) is not None]
    park_others(ctx, flying)
    agents = []
    for i in flying:
        a = Agent(ctx, i, 'ref', goal=TARGETS[i], traj=info[i])
        agents.append(a)
    t0, t1 = ctx.run(agents, 300) if agents else (0, 0)
    ds.sim_stop(client, sim)
    return collect('Test 1 (prescan)', ctx, agents, info, t0, t1, scan_info)


def run_test2(args):
    client, sim = ds.connect()
    ctx = Ctx(client, sim, args)
    print('\n=== TEST 2: five drones, each with onboard lidar, no prior map ===')
    ds.sim_start(client, sim)
    park_others(ctx, [1, 2, 3, 4, 5])
    agents = []
    for i in range(1, 6):
        a = Agent(ctx, i, 'online', goal=TARGETS[i], grid=Grid(ARENA, 0.1))
        a.proxy_active = True
        agents.append(a)
    t0, t1 = ctx.run(agents, 300)
    ds.sim_stop(client, sim)
    return collect('Test 2 (onboard lidar)', ctx, agents, {i: True for i in range(1, 6)}, t0, t1, None)


def collect(label, ctx, agents, info, t0, t1, scan_info):
    rows = []
    by = {a.idx: a for a in agents}
    for i in range(1, 6):
        a = by.get(i)
        if a is None:
            rows.append(dict(idx=i, planned=False, reached=False, time=float('nan'), dist=float('nan'),
                             err=float('nan'), clear=float('nan'), trace=[]))
            continue
        err = float(np.hypot(*(a.true[:2] - np.array(TARGETS[i]))))
        rows.append(dict(idx=i, planned=True, reached=(a.state == 'DONE' and err < 0.6), time=a.arrive_t if a.arrive_t else float('nan'),
                         dist=a.dist, err=err, clear=a.min_clear, trace=a.trace))
    res = dict(label=label, rows=rows, min_sep=ctx.min_sep, drone_hits=len(ctx.hit_pairs), pairs=sorted(ctx.hit_pairs),
               obst_hits=sum(1 for r in rows if r['planned'] and r['clear'] < 0), makespan=t1 - t0, scan=scan_info)
    return res


def print_result(res):
    print('\n%s' % res['label'])
    print('%-6s %-8s %-9s %-9s %-10s %-12s' % ('drone', 'reached', 'time (s)', 'path (m)', 'land err', 'min clearance'))
    for r in res['rows']:
        if not r['planned']:
            print('%-6d %-8s %s' % (r['idx'], 'NO PLAN', '(no conflict-free plan on this map)'))
        else:
            print('%-6d %-8s %-9.1f %-9.1f %-10.2f %-12.2f%s' % (r['idx'], r['reached'], r['time'], r['dist'], r['err'],
                                                              r['clear'], '  <-- hit obstacle' if r['clear'] < 0 else ''))
    print('closest approach between any two drones: %.2f m (collision below %.1f m) | drone-drone collisions: %d %s'
          % (res['min_sep'], COLLIDE_SEP, res['drone_hits'], res['pairs'] if res['pairs'] else ''))


def summarize(res):
    rows = [r for r in res['rows'] if r['planned']]
    reached = [r for r in rows if r['reached']]
    mean = lambda k: float(np.mean([r[k] for r in reached])) if reached else float('nan')
    return dict(reached=len(reached), planned=len(rows), obst=res['obst_hits'], drone=res['drone_hits'],
                min_sep=res['min_sep'], t=mean('time'), d=mean('dist'), make=res['makespan'])


def print_comparison(r1, r2):
    a, b = summarize(r1), summarize(r2)
    print('\n' + '=' * 70)
    print('COMPARISON')
    print('=' * 70)
    print('%-34s %-16s %-16s' % ('', 'Test 1 prescan', 'Test 2 onboard'))
    print('%-34s %-16s %-16s' % ('drones that reached their target', '%d / 5' % a['reached'], '%d / 5' % b['reached']))
    print('%-34s %-16s %-16s' % ('drones with a plan', '%d / 5' % a['planned'], '5 / 5'))
    print('%-34s %-16d %-16d' % ('drone-obstacle collisions', a['obst'], b['obst']))
    print('%-34s %-16d %-16d' % ('drone-drone collisions', a['drone'], b['drone']))
    print('%-34s %-16.2f %-16.2f' % ('closest drone-drone approach (m)', a['min_sep'], b['min_sep']))
    print('%-34s %-16.1f %-16.1f' % ('mean time to target (s)', a['t'], b['t']))
    print('%-34s %-16.1f %-16.1f' % ('mean path length (m)', a['d'], b['d']))
    print('%-34s %-16.1f %-16.1f' % ('mission time, all drones (s)', a['make'], b['make']))
    if r1['scan']:
        print('Test 1 also needed a one-off scout flight: %.0f s, %.0f m (map outline recall %.0f%%).'
              % (r1['scan']['time'], r1['scan']['dist'], 100 * r1['scan']['quality']['recall']))


def save_outputs(r1, r2, prefix='multi'):
    with open(prefix + '_results.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['test', 'drone', 'reached', 'time_s', 'path_m', 'landing_err_m', 'min_obstacle_clearance_m'])
        for res in (r1, r2):
            for r in res['rows']:
                w.writerow([res['label'], r['idx'], r['reached'], round(r['time'], 1), round(r['dist'], 1),
                            round(r['err'], 2), round(r['clear'], 2)])
    print('saved %s_results.csv' % prefix)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception:
        return
    cols = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple']
    for n, res in enumerate((r1, r2), 1):
        fig, ax = plt.subplots(figsize=(10, 6))
        for (x, y) in CYLINDERS:
            ax.add_patch(plt.Circle((x, y), CYL_R, color='firebrick'))
        for (x, y) in BOXES:
            ax.add_patch(plt.Rectangle((x - BOX_SIZE[0] / 2, y - BOX_SIZE[1] / 2), *BOX_SIZE, color='firebrick'))
        for r in res['rows']:
            i = r['idx']
            ax.plot(*STARTS[i], marker='^', color=cols[i - 1], ms=9)
            ax.plot(*TARGETS[i], marker='*', color=cols[i - 1], ms=14)
            if len(r['trace']):
                t = np.array(r['trace'])
                ax.plot(t[:, 0], t[:, 1], color=cols[i - 1], lw=1.5, label='drone %d' % i)
        ax.set_xlim(ARENA[0], ARENA[1])
        ax.set_ylim(ARENA[2], ARENA[3])
        ax.set_aspect('equal')
        ax.set_title('%s  (triangle = start, star = target)' % res['label'])
        ax.legend(fontsize=7, loc='upper left')
        fig.tight_layout()
        fig.savefig('%s_test%d.png' % (prefix, n), dpi=130)
        plt.close(fig)
        print('saved %s_test%d.png' % (prefix, n))


# =============================================================================== commands
def cmd_scan(args):
    grid, info = do_scan(args)
    save_map(grid, args.map)
    print('map saved to', args.map)
    if not args.no_png:
        ds.save_png(grid, args.map.replace('.npz', '.png'), None, None, info['trace'], None, 'scout map of the arena')


def get_map(args):
    try:
        grid = load_map(args.map)
        print('using saved scout map', args.map)
        return grid, dict(time=float('nan'), dist=float('nan'), quality=map_quality(grid), trace=[])
    except FileNotFoundError:
        print('no saved map yet -> flying the scout first')
        grid, info = do_scan(args)
        save_map(grid, args.map)
        return grid, info


def cmd_test1(args):
    grid, info = get_map(args)
    r1 = run_test1(args, grid, info)
    print_result(r1)
    save_outputs(r1, r1, 'multi_t1only')


def cmd_test2(args):
    r2 = run_test2(args)
    print_result(r2)
    save_outputs(r2, r2, 'multi_t2only')


def cmd_compare(args):
    grid, info = get_map(args)
    r1 = run_test1(args, grid, info)
    print_result(r1)
    r2 = run_test2(args)
    print_result(r2)
    print_comparison(r1, r2)
    save_outputs(r1, r2)


def cmd_check(args):
    client, sim = ds.connect()
    ctx = Ctx(client, sim, args)
    ds.sim_start(client, sim)
    for _ in range(5):
        client.step()
    ok = True

    def beam(origin, ang):
        h = ctx.lidar
        q = ds.rot_to_quat([[0, -math.sin(ang), math.cos(ang)], [0, math.cos(ang), math.sin(ang)], [-1, 0, 0]])
        sim.setObjectPose(h, list(origin) + q, ctx.world)
        res, dist, *_ = sim.checkProximitySensor(h, sim.handle_all)
        return dist if res > 0 else None

    # 1) an obstacle: circle at CYLINDERS[3], beam from 1.5 m above it pointing down the y axis
    cx, cy = CYLINDERS[3]
    d = beam((cx, cy + 1.5 + CYL_R, CRUISE_ALT), -math.pi / 2)
    exp = 1.5
    print('obstacle test : measured %s m, expected about %.2f m -> %s' % (None if d is None else round(d, 2), exp,
          'OK' if d is not None and abs(d - exp) < 0.15 else 'FAIL'))
    ok &= d is not None and abs(d - exp) < 0.15
    # 2) a drone proxy: put Proxy1 in free space and look at it
    sim.setObjectPosition(ctx.proxy[1], [-6.0, -1.5, CRUISE_ALT], ctx.world)
    client.step()
    d = beam((-6.0 + 1.5 + 0.3, -1.5, CRUISE_ALT), math.pi)
    print('drone test    : measured %s m, expected about 1.50 m -> %s' % (None if d is None else round(d, 2),
          'OK' if d is not None and abs(d - 1.5) < 0.15 else 'FAIL (other drones are invisible to the lidar!)'))
    ok &= d is not None and abs(d - 1.5) < 0.15
    sim.setObjectPosition(ctx.proxy[1], [0, 0, -20], ctx.world)
    for i in range(0, 6):
        b = sim.getObject('/' + DRONE_NAMES[i])
        t = find_by_alias(sim, 'target', b)
        print('%-7s found, target dummy %s' % (DRONE_NAMES[i], 'found' if t is not None else 'MISSING'))
        ok &= t is not None
    ds.sim_stop(client, sim)
    print('\nALL CHECKS PASSED' if ok else '\nSOME CHECKS FAILED - see above')


# =============================================================================== scene builder
def cmd_build(args):
    client, sim = ds.connect()
    world = sim.handle_world
    if sim.getSimulationState() != sim.simulation_stopped:
        sim.stopSimulation()
    # 1) remove leftovers from the single-drone scene
    for n in ['/Point_A', '/Point_B', '/Obstacle1', '/Obstacle2', '/Obstacle3', '/SensorLeft', '/SensorRight',
              '/Floor', '/Ground', '/Cylinder']:
        try:
            h = sim.getObject(n)
            sim.removeObjects(sim.getObjectsInTree(h))
            print('removed', n)
        except Exception:
            pass

    def shape(kind, sizes, pos, name, color, static=True, respondable=True):
        t = sim.primitiveshape_cylinder if kind == 'cyl' else sim.primitiveshape_cuboid
        h = sim.createPrimitiveShape(t, sizes, 0)
        sim.setObjectAlias(h, name)
        sim.setObjectPosition(h, list(pos), world)
        try:
            sim.setShapeColor(h, None, sim.colorcomponent_ambient_diffuse, list(color))
        except Exception:
            pass
        sim.setObjectInt32Param(h, sim.shapeintparam_static, 1 if static else 0)
        sim.setObjectInt32Param(h, sim.shapeintparam_respondable, 1 if respondable else 0)
        return h

    W, H = ARENA[1] - ARENA[0], ARENA[3] - ARENA[2]
    shape('box', [W + 2, H + 2, 0.1], [0, 0, -0.05], 'ArenaFloor', [0.85, 0.85, 0.85])
    for n, (x, y) in enumerate(CYLINDERS, 1):
        shape('cyl', [2 * CYL_R, 2 * CYL_R, OBST_H], [x, y, OBST_H / 2], 'ObstacleC%d' % n, [0.75, 0.1, 0.1])
    for n, (x, y) in enumerate(BOXES, 1):
        shape('box', [BOX_SIZE[0], BOX_SIZE[1], OBST_H], [x, y, OBST_H / 2], 'ObstacleB%d' % n, [0.75, 0.1, 0.1])
    for i, (x, y) in TARGETS.items():
        shape('cyl', [0.7, 0.7, 0.02], [x, y, 0.011], 'Target%d' % i, [0.1, 0.7, 0.2], respondable=False)
    for i in range(1, 6):
        shape('cyl', [2 * DRONE_R, 2 * DRONE_R, 1.0], [0, 0, -20], 'Proxy%d' % i, [0.5, 0.5, 0.5], respondable=False)
    print('created floor, %d obstacles, %d targets, 5 drone proxies' % (len(CYLINDERS) + len(BOXES), len(TARGETS)))

    # 2) drones: find the Quadcopter(s) (any top-level object that has a child called 'target'), copy up to six
    def bases():
        out = []
        for h in sim.getObjectsInTree(sim.handle_scene):
            if sim.getObjectAlias(h, -1).split('#')[0] == 'target':
                p = sim.getObjectParent(h)
                if p != -1 and p not in out:
                    out.append(p)
        return out
    bs = bases()
    if not bs:
        sys.exit('No Quadcopter with a "target" found. Drag one in from Model browser > robots > mobile first.')
    tries = 0
    while len(bs) < 6 and tries < 8:
        tries += 1
        try:
            new = sim.copyPasteObjects([bs[0]], 1)
        except Exception as e:
            print('could not copy the Quadcopter automatically (%s).' % e)
            print('Please select the Quadcopter in the hierarchy and press Cmd+C then Cmd+V until you have 6, then rerun build.')
            return
        bs = bases()
    z0 = sim.getObjectPosition(bs[0], world)[2]
    starts = {0: SCOUT_START, **STARTS}
    for k, b in enumerate(bs[:6]):
        sim.setObjectAlias(b, DRONE_NAMES[k])
    for k, b in enumerate(bs[:6]):
        sim.setObjectPosition(b, [starts[k][0], starts[k][1], z0], world)
    print('drones placed: Scout + Drone1..Drone5.')
    print('\nNow save the scene in CoppeliaSim (Cmd+S), then run:  python3 multi_drone.py check')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    def common(p):
        p.add_argument('--seed', type=int, default=0)
        p.add_argument('--odom-mult', type=float, default=1.0)
        p.add_argument('--map', default='arena_map.npz')
        p.add_argument('--noise', type=float, default=0.0, help='corrupt the prescan before planning (test 1)')
        p.add_argument('--match', action='store_true', help='use scan matching in the scout (helps only if odometry is very poor)')
        p.add_argument('--no-png', action='store_true')
    for name, fn in (('build', cmd_build), ('check', cmd_check), ('scan', cmd_scan), ('test1', cmd_test1),
                     ('test2', cmd_test2), ('compare', cmd_compare)):
        p = sub.add_parser(name)
        common(p)
        p.set_defaults(f=fn)
    args = ap.parse_args()
    args.f(args)


if __name__ == '__main__':
    main()
