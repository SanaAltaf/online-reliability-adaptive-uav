"""
baselines.py - two simple ways to fly the drone, for comparison with smarter planners later.

Plain-English summary
---------------------
A "baseline" is a deliberately simple method. A later, smarter planner is
only interesting if it beats these.

  fixed_orbit       Fly one circle around the building at constant height, always
                    looking at the building's centre. Planned in advance; it never
                    reacts to what the drone sees.
  random_trajectory A random walk: each step, turn by a random amount and move about
                    1 m, looking in the direction of travel. Moves that would come
                    too close to an object or leave the world are rejected and
                    re-drawn. Seeded, so the "random" path is repeatable.

Both return a list of Pose objects (position + heading), one per time step,
and both use the TRUE scene to stay safe. That is fine for baselines; a real
planner would have to rely on the drone's own map.
"""

import numpy as np

from simulator.sensors import Pose

SAFETY_MARGIN = 0.75  # metres the drone must keep from every object and the world's edges


def fixed_orbit(scene, n_steps=48, center=(10.0, 10.0), radius=7.0, altitude=5.0, laps=1):
    """Waypoints evenly spaced on a circle, each facing the circle's centre, going round `laps` times."""
    poses = []
    for angle in np.linspace(0.0, 2 * np.pi * laps, n_steps, endpoint=False):
        x = center[0] + radius * np.cos(angle)
        y = center[1] + radius * np.sin(angle)
        yaw = angle + np.pi  # pointing back toward the centre
        poses.append(Pose(x, y, altitude, yaw))
    unsafe = [p for p in poses if not scene.is_free(p.position, SAFETY_MARGIN)]
    if unsafe:
        raise ValueError(f"Orbit passes too close to an object, e.g. at {unsafe[0]}")
    return poses


def random_trajectory(scene, n_steps=48, start=(2.0, 10.0, 4.0), step_length=0.9,
                      z_limits=(1.5, 8.0), seed=0, max_tries=100):
    """A seeded random walk that never goes within SAFETY_MARGIN of an object."""
    rng = np.random.default_rng(seed)
    position = np.array(start, dtype=float)
    heading = 0.0
    poses = [Pose(*position, yaw=heading)]
    while len(poses) < n_steps:
        for _ in range(max_tries):
            new_heading = heading + rng.normal(0.0, np.radians(45))  # mostly keep going, sometimes turn
            move = step_length * np.array([np.cos(new_heading), np.sin(new_heading), 0.0])
            move[2] = rng.normal(0.0, 0.3)                           # small random climb or descent
            candidate = position + move
            midpoint = position + move / 2
            if (z_limits[0] <= candidate[2] <= z_limits[1]
                    and scene.is_free(candidate, SAFETY_MARGIN)
                    and scene.is_free(midpoint, SAFETY_MARGIN)):
                break
        else:
            # Boxed in: turn around instead of moving this step.
            new_heading, candidate = heading + np.pi, position
        position, heading = candidate, new_heading
        poses.append(Pose(*position, yaw=heading))
    return poses


def path_length(poses):
    """Total distance flown along a list of poses, in metres."""
    points = np.array([p.position for p in poses])
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


class FollowPath:
    """Wraps a pre-planned list of poses so it can be flown by the Phase 4 closed-loop mission.

    It ignores the map, trust and energy, and just hands out the next waypoint each step
    (starting again from the first one if the list runs out). The drone flies so that its
    BELIEVED position reaches the waypoint, so under pose drift the true path is shifted.
    """

    def __init__(self, name, poses):
        self.name = name
        self.poses = poses
        self.index = 0

    def next_pose(self, grid, believed, weights=None):
        self.index += 1
        return self.poses[self.index % len(self.poses)]


class RandomSafeMoves:
    """A fair random baseline for Phase 4: random moves, but only ones the drone's MAP says are safe.

    (random_trajectory above checks safety against the TRUE scene, which a real drone can't do.)
    Each step it picks one of the safe candidate positions at random (planner/candidates.py),
    preferring to keep going roughly the same way, and looks in the direction it moved.
    """

    name = "Random (map-safe)"

    def __init__(self, world_size, start_position, seed=0):
        self.world_size = world_size
        self.start_position = np.asarray(start_position, dtype=float)
        self.rng = np.random.default_rng(seed)
        self.heading = 0.0

    def next_pose(self, grid, believed, weights=None):
        from planner.candidates import SafetyMap  # imported here to avoid a circular import
        here = believed.position
        moves = [p for p in SafetyMap(grid, self.start_position, self.world_size).safe_positions(here)
                 if np.linalg.norm(p[:2] - here[:2]) > 0]
        if not moves:
            # Nowhere safe to go: turn 90 degrees in place to look somewhere new.
            self.heading += np.pi / 2
            return Pose(*here, yaw=self.heading)
        # Prefer moves close to the current heading (weights fall off with the turn angle).
        angles = np.array([np.arctan2(p[1] - here[1], p[0] - here[0]) for p in moves])
        turn = np.abs((angles - self.heading + np.pi) % (2 * np.pi) - np.pi)
        chances = np.exp(-turn / np.radians(45))
        choice = self.rng.choice(len(moves), p=chances / chances.sum())
        self.heading = angles[choice]
        return Pose(*moves[choice], yaw=self.heading)


if __name__ == "__main__":
    # Quick self-check: run `python -m planner.baselines` from the repo root.
    from simulator.scene import Scene

    scene = Scene()
    for name, poses in [("fixed_orbit", fixed_orbit(scene)), ("random (seed 0)", random_trajectory(scene))]:
        clearance_ok = all(scene.is_free(p.position, SAFETY_MARGIN) for p in poses)
        print(f"{name:<16} {len(poses)} poses, path length {path_length(poses):5.1f} m, "
              f"all >= {SAFETY_MARGIN} m from objects: {clearance_ok}")
        for p in poses[:3]:
            print(f"    x={p.x:5.2f}  y={p.y:5.2f}  z={p.z:4.2f}  yaw={np.degrees(p.yaw):7.1f} deg")
    same = [p.position.tolist() for p in random_trajectory(scene, seed=0)] == \
           [p.position.tolist() for p in random_trajectory(scene, seed=0)]
    print(f"Same seed gives the same random path: {same}")
