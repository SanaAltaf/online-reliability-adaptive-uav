"""
energy.py - how much battery energy a move costs a small multirotor (multi-rotor drone).

Plain-English summary
---------------------
A multirotor spends most of its energy just staying in the air: the rotors must
keep pushing air down to hold up the drone's weight, even when it isn't moving.
So the main cost of a move is TIME in the air, plus a little extra for climbing.

  hover power (watts)
      Momentum theory (the basic physics of a rotor) gives the ideal power to
      hold up a weight W = m g with rotors of total disc area A in air of density rho:
          P_ideal = W^(3/2) / sqrt(2 * rho * A)
      Real rotors are less efficient; the "figure of merit" (FoM, about 0.6 for
      small drones) is the ratio ideal/actual, so  P_hover = P_ideal / FoM.
      For the default 1.5 kg quadrotor with 24 cm propellers this is about 140 W.

  time of one move (seconds)
      The drone flies horizontally at cruise speed, climbs/descends at climb speed and
      turns (yaws) at a fixed turn rate, all at the same time; the move takes as long
      as the slowest of the three. Then it hovers for `dwell_time` to capture a frame.

  energy of one move (joules = watts x seconds)
      E = P_hover x time  +  m g x (height gained) / FoM
      The second part is the extra work to lift the drone higher. Descending gives
      no energy back (real drones can't recover it).

Simplifications (stated honestly): no wind, no acceleration phases, and forward
flight is charged at hover power (at the slow speeds used here, about 1.5 m/s,
the real difference is small). The point is a sensible, physically grounded
cost, not an exact battery model.

Reference (public): J. G. Leishman, "Principles of Helicopter Aerodynamics",
2nd ed., Cambridge University Press, 2006 (momentum theory, figure of merit).
"""

from dataclasses import dataclass

import numpy as np

G = 9.81  # gravity, m/s^2


@dataclass
class EnergyModel:
    mass: float = 1.5             # kg
    n_rotors: int = 4
    rotor_radius: float = 0.12    # m (24 cm propellers)
    air_density: float = 1.225    # kg/m^3 at sea level
    figure_of_merit: float = 0.6  # rotor efficiency, ideal power / actual power
    cruise_speed: float = 1.5     # m/s, horizontal
    climb_speed: float = 1.0      # m/s, vertical
    yaw_rate_deg: float = 60.0    # degrees per second of turning
    dwell_time: float = 1.0       # s of hovering at each view to capture a frame

    @property
    def hover_power(self):
        """Electrical power (W) needed to hover, from momentum theory."""
        weight = self.mass * G
        disc_area = self.n_rotors * np.pi * self.rotor_radius ** 2
        return weight ** 1.5 / np.sqrt(2 * self.air_density * disc_area) / self.figure_of_merit

    def move_time(self, start, end):
        """Seconds to go from pose `start` to pose `end` (both simulator.sensors.Pose), including the dwell."""
        horizontal = np.hypot(end.x - start.x, end.y - start.y)
        vertical = abs(end.z - start.z)
        turn = abs((end.yaw - start.yaw + np.pi) % (2 * np.pi) - np.pi)  # shortest way round, radians
        travel = max(horizontal / self.cruise_speed, vertical / self.climb_speed,
                     turn / np.radians(self.yaw_rate_deg))
        return travel + self.dwell_time

    def move_energy(self, start, end):
        """Joules used by the move from `start` to `end`."""
        climb = max(end.z - start.z, 0.0)
        return self.hover_power * self.move_time(start, end) + self.mass * G * climb / self.figure_of_merit


if __name__ == "__main__":
    # Quick self-check: run `python -m planner.energy` from the repo root.
    from planner.baselines import fixed_orbit, random_trajectory
    from simulator.scene import Scene
    from simulator.sensors import Pose

    model = EnergyModel()
    print(f"Hover power: {model.hover_power:.0f} W")
    here = Pose(5, 5, 4, yaw=0)
    for label, there in [("hover in place (just capture a frame)", Pose(5, 5, 4, 0)),
                         ("turn 90 degrees in place", Pose(5, 5, 4, np.pi / 2)),
                         ("fly 2 m level", Pose(7, 5, 4, 0)),
                         ("climb 1 m", Pose(5, 5, 5, 0)),
                         ("descend 1 m", Pose(5, 5, 3, 0))]:
        print(f"  {label:<40} {model.move_time(here, there):4.2f} s  {model.move_energy(here, there):6.0f} J")

    scene = Scene()
    for label, poses in [("two-lap orbit, 96 steps", fixed_orbit(scene, n_steps=96, laps=2)),
                         ("random walk, 96 steps", random_trajectory(scene, n_steps=96, seed=1))]:
        energy = sum(model.move_energy(a, b) for a, b in zip(poses[:-1], poses[1:]))
        print(f"  {label:<40} {energy / 1000:5.1f} kJ  ({energy / 3600:4.1f} Wh)")
