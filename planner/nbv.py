"""
nbv.py - the next-best-view (NBV) planner: pick the next position AND heading, trading map
information against battery energy.

Plain-English summary
---------------------
Every step the planner:
  1. lists the safe candidate views near the drone (candidates.py; the map decides what is safe),
  2. scores each with   utility = expected information gain x exp(-lambda x energy)
     (information_gain.py, energy.py). `lambda` (per joule) says how much the drone
     cares about the battery: 0 = ignore energy, larger = prefer cheap moves.
  3. looks one move further ahead ("receding horizon"): for the best few first moves
     it also scores the best SECOND move from there, and adds that, discounted by the
     energy of both moves. The first move of the best two-move plan wins.
  4. flies only that first move, then repeats from step 1 with the updated map.
Planning again after every move means new observations immediately change the plan.

Smoothness (Phase 5): with `turn_per_rad` = mu > 0 the utility is also multiplied by
exp(-mu x turn), where turn (radians) = how far the heading changes + how far the direction
of travel bends compared with the previous move. Sharp turns cost little energy on a
multirotor, but they make the flight jerky and, if sensor data arrive late, put that data
at the wrong heading. mu = 0 (the default) is the Phase 4 planner.

If no nearby view would gain at least `min_gain` bits, a purely local planner would get
stuck (e.g. in a corner it has fully explored, while unexplored space remains elsewhere).
Then it makes a GLOBAL step instead, the usual fix (Selin et al., 2019):
  a. find every place the drone can reach through space its map says is safe, and how far
     away it is by the shortest safe route (Dijkstra's shortest-path algorithm, candidates.py),
  b. score viewpoints on a coarse 2 m lattice of those places by
     gain x exp(-lambda x energy to fly there),
  c. commit to the best one as a goal, and each step take the safe move that shortens the
     route to it the most, looking in the direction of travel; re-plan locally once there.
     If 3 steps in a row bring it no closer (the route needs moves the candidate set
     can't make), it gives up on that goal and picks another.
It stops ("exploration finished") when no reachable viewpoint gains at least `min_gain`
bits; the mission loop stops it earlier if the battery budget is used up.

Two versions are compared in Phase 4:
  geometry only    gain computed as if every frame gets full weight (w = 1), fixed safety margin.
  trust-aware      gain computed with the range camera's CURRENT fusion weight (a distrusted
                   sensor is expected to teach the map less), and the safety margin grows as
                   range trust falls (a less reliable map deserves more distance from obstacles).
Neither version tries to work out WHY a sensor is distrusted; it only discounts it.

Reference (public): A. Bircher, M. Kamel, K. Alexis, H. Oleynikova and R. Siegwart, "Receding
horizon 'next-best-view' planner for 3D exploration", ICRA 2016 (gain x exp(-lambda x cost));
M. Selin, M. Tiger, D. Duberg, F. Heintz and P. Jensfelt, "Efficient autonomous exploration planning
of large-scale 3-D environments", IEEE Robotics and Automation Letters, 2019 (NBV + frontier hybrid).
"""

import numpy as np

from planner.baselines import SAFETY_MARGIN
from planner.candidates import SafetyMap, views_at
from planner.energy import EnergyModel
from planner.information_gain import view_gains
from simulator.sensors import Pose

GLOBAL_SPACING = 4  # voxels between global viewpoints (2 m sideways; 1 m in height)
STALL_LIMIT = 3     # global steps without progress before a goal is abandoned
ARRIVED = 1.0       # metres; within one move of the goal counts as arrived
EXTRA_MARGIN = 0.5  # metres added to the safety margin when range trust is zero (trust-aware only)


class NextBestView:
    def __init__(self, world_size, start_position, trust_aware=False, energy_per_joule=0.0005,
                 top_k=3, min_gain=2.0, energy_model=None, turn_per_rad=0.0):
        self.name = "NBV (trust-aware)" if trust_aware else "NBV (geometry only)"
        self.world_size = world_size
        self.start_position = np.asarray(start_position, dtype=float)
        self.trust_aware = trust_aware
        self.lam = energy_per_joule
        self.mu = turn_per_rad
        self.previous_position = None  # believed position at the previous call (direction of travel)
        self.top_k = top_k
        self.min_gain = min_gain
        self.energy = energy_model or EnergyModel()
        self.last_safe_count = 0
        self.goal = None          # committed global goal (a Pose), if any
        self.goal_route = np.inf  # shortest safe route left to the goal, metres
        self.stalled = 0          # global steps in a row without getting closer to the goal
        self.given_up = []        # goal positions abandoned because the drone couldn't get closer
        self.global_steps = 0     # how many steps were global steps

    def _weight_and_margin(self, weights):
        """Fusion weight to assume for the next frame, and the safety margin to keep."""
        if not self.trust_aware or not weights:
            return 1.0, SAFETY_MARGIN
        trust = weights.get("trust_range", np.nan)
        trust = 1.0 if not np.isfinite(trust) else trust
        return weights["w_range"], SAFETY_MARGIN + EXTRA_MARGIN * (1.0 - trust)

    def _views(self, safety, position):
        positions = safety.safe_positions(position)
        if not positions:
            positions = [np.asarray(position, dtype=float)]  # hovering in place never moves the drone
        return [v for p in positions for v in views_at(p)]

    def _turn(self, here, views, last_move):
        """Heading change + bend in the direction of travel (radians) for flying from `here` to each view."""
        yaws = np.array([v.yaw for v in views])
        turn = np.abs(np.angle(np.exp(1j * (yaws - here.yaw))))
        if last_move is not None and np.linalg.norm(last_move[:2]) > 0.5:
            moves = np.array([v.position[:2] for v in views]) - here.position[:2]
            moving = np.linalg.norm(moves, axis=1) > 0.5
            bend = np.angle(np.exp(1j * (np.arctan2(moves[:, 1], moves[:, 0])
                                         - np.arctan2(last_move[1], last_move[0]))))
            turn += np.where(moving, np.abs(bend), 0.0)
        return turn

    def next_pose(self, grid, believed, weights=None):
        """The next Pose to fly to, or None if there is nothing worth looking at nearby."""
        last_move = None if self.previous_position is None else believed.position - self.previous_position
        self.previous_position = believed.position
        w, margin = self._weight_and_margin(weights)
        safety = SafetyMap(grid, self.start_position, self.world_size, margin=margin)
        first = self._views(safety, believed.position)
        self.last_safe_count = len(first) // 8
        gains = view_gains(grid, first, weight=w)
        if w < 1.0:
            done = view_gains(grid, first, weight=1.0).max() < self.min_gain  # "finished?" is about the map, not trust
        else:
            done = gains.max() < self.min_gain
        if done or self.goal is not None:
            self.global_steps += 1
            return self._global_step(grid, believed, safety, w)  # None when exploration is finished
        cost1 = np.array([self.energy.move_energy(believed, v) for v in first])
        utility1 = gains * np.exp(-self.lam * cost1)
        if self.mu > 0:
            utility1 = utility1 * np.exp(-self.mu * self._turn(believed, first, last_move))

        # Look one move further ahead from the most promising first moves.
        best_total, best_view = -np.inf, None
        for n in np.argsort(utility1)[::-1][:self.top_k]:
            second = self._views(safety, first[n].position)
            gains2 = view_gains(grid, second, weight=w)
            cost2 = np.array([self.energy.move_energy(first[n], v) for v in second])
            utility2 = gains2 * np.exp(-self.lam * (cost1[n] + cost2))
            if self.mu > 0:
                utility2 = utility2 * np.exp(-self.mu * self._turn(first[n], second, first[n].position - believed.position))
            total = utility1[n] + np.max(utility2)
            if total > best_total:
                best_total, best_view = total, first[n]
        return best_view

    def _global_step(self, grid, believed, safety, w):
        """One step toward the best reachable far-away viewpoint (see the summary above)."""
        if self.goal is not None:
            reached = np.linalg.norm(self.goal.position - believed.position) <= ARRIVED
            if reached or view_gains(grid, [self.goal])[0] < self.min_gain:
                self.goal = None
            elif self.stalled >= STALL_LIMIT:
                self.given_up.append(self.goal.position)
                self.goal = None
        if self.goal is None:
            from_here = safety.travel_distances(believed.position)
            lattice = np.zeros(grid.shape, dtype=bool)
            lattice[::GLOBAL_SPACING, ::GLOBAL_SPACING, ::GLOBAL_SPACING // 2] = True
            reachable = np.argwhere(lattice & np.isfinite(from_here))
            centres = grid.origin + (reachable + 0.5) * grid.voxel_size
            ok = [all(np.linalg.norm(c - g) > ARRIVED for g in self.given_up) for c in centres]
            reachable = reachable[np.array(ok, dtype=bool)] if len(ok) else reachable
            if len(reachable) == 0:
                return None
            centres = grid.origin + (reachable + 0.5) * grid.voxel_size
            views = [v for c in centres for v in views_at(c)]
            geometric = view_gains(grid, views, weight=1.0)
            if geometric.max() < self.min_gain:
                return None  # nothing reachable is worth looking at: exploration finished
            gains = geometric if w == 1.0 else view_gains(grid, views, weight=w)
            route = np.repeat(from_here[tuple(reachable.T)], len(views) // len(centres))
            energy_to_go = self.energy.hover_power * (route / self.energy.cruise_speed + self.energy.dwell_time)
            self.goal = views[int(np.argmax(gains * np.exp(-self.lam * energy_to_go)))]
            self.goal_route, self.stalled = np.inf, 0

        to_goal = safety.travel_distances(self.goal.position)
        options = safety.safe_positions(believed.position) or [believed.position]
        remaining = [to_goal[safety.voxel_of(p)] if grid.in_bounds(safety.voxel_of(p)) else np.inf for p in options]
        best = options[int(np.argmin(remaining))]
        if min(remaining) < self.goal_route - 0.1:
            self.goal_route, self.stalled = min(remaining), 0
        else:
            self.stalled += 1
        if np.linalg.norm(best - self.goal.position) <= ARRIVED or np.allclose(best[:2], believed.position[:2]):
            yaw = self.goal.yaw                                   # arrived (or only height changes): use the goal view
        else:
            yaw = np.arctan2(best[1] - believed.y, best[0] - believed.x)  # look where we are going
        return Pose(*best, yaw=yaw)


if __name__ == "__main__":
    # Quick self-check: run `python -m planner.nbv` from the repo root.
    import time

    from models.occupancy_grid import OccupancyGrid
    from simulator.scene import Scene
    from simulator.sensors import RangeCamera

    scene, camera = Scene(), RangeCamera()
    grid = OccupancyGrid(scene.grid_shape, scene.voxel_size)
    pose = Pose(2.0, 10.0, 4.0, yaw=0.0)
    planner = NextBestView(scene.size, pose.position)
    energy = 0.0
    for step in range(8):
        grid.integrate_scan(pose.position, camera.model.ray_directions(pose),
                            camera.capture(scene, pose).ravel(), camera.model.max_range)
        t0 = time.perf_counter()
        nxt = planner.next_pose(grid, pose)
        dt = time.perf_counter() - t0
        e = planner.energy.move_energy(pose, nxt)
        energy += e
        print(f"step {step}: at ({pose.x:4.1f}, {pose.y:4.1f}, {pose.z:3.1f}) yaw {np.degrees(pose.yaw):4.0f} -> "
              f"({nxt.x:4.1f}, {nxt.y:4.1f}, {nxt.z:3.1f}) yaw {np.degrees(nxt.yaw):4.0f} | "
              f"{planner.last_safe_count:2d} safe positions | {e:4.0f} J | planned in {dt:.2f} s | "
              f"true clearance {scene.clearance(nxt.position):.2f} m")
        pose = nxt
    print(f"Energy for 8 moves: {energy / 1000:.1f} kJ")
