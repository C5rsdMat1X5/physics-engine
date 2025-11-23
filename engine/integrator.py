import numpy as np


def integrate(body, dt, gravity=np.array([0, 500])):
    total_force = body.forces + body.mass * gravity

    speed = np.linalg.norm(body.vel)
    if speed > 0:
        rho = 1.2
        Cd = getattr(body, "drag", 0.47)
        A = np.pi * getattr(body, "radius", 1) ** 2
        drag_force = -0.5 * rho * Cd * A * speed**2 * (body.vel / speed)
        total_force += drag_force

    acc = total_force * body.inv_mass
    body.acc = acc

    body.vel += acc * dt
    body.pos += body.vel * dt

    angular_acc = body.torque * body.inv_inertia
    body.angular_velocity += angular_acc * dt
    body.rotation += body.angular_velocity * dt

    body.clear_forces()
