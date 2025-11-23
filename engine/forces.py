import numpy as np


def apply_gravity(body, gravity, dt):
    body.vel += np.array(gravity, dtype=float) * dt


def apply_drag(body):
    v = body.vel
    speed = np.linalg.norm(v)
    if speed == 0:
        return

    rho = 1.2
    Cd = getattr(body, "drag", 0.47)
    A = np.pi * getattr(body, "radius", 1) ** 2

    drag_force = -0.5 * rho * Cd * A * speed**2 * (v / speed)

    body.vel += drag_force * body.inv_mass


def apply_all_forces(body, gravity, dt=1 / 60):
    apply_gravity(body, gravity, dt)
    apply_drag(body)

    body.vel += body.forces * body.inv_mass * dt

    body.clear_forces()


def apply_spring(body_a, body_b, rest_length, k):
    delta = body_b.pos - body_a.pos
    dist = np.linalg.norm(delta)
    if dist == 0:
        return
    direction = delta / dist
    force_magnitude = -k * (dist - rest_length)
    force = force_magnitude * direction
    body_a.forces += force
    body_b.forces -= force


def apply_damping(body, coefficient):
    damping_force = -coefficient * body.vel
    body.forces += damping_force


def apply_point_force(body, point, force):
    body.forces += force
    r = np.array(point) - body.pos
    torque = np.cross(r, force)
    body.torque += torque


def apply_global_force(env, force):
    for body in env.bodies:
        body.forces += force
