import numpy as np


class RigidBody:
    def __init__(
        self,
        pos,
        color=(255, 255, 255),
        shape="circle",
        radius=20,
        vertices=None,
        mass=1.0,
        restitution=0.5,
        friction=0.3,
        tag="default",
        col_tags=["default"],
    ):
        self.pos = np.array(pos, dtype=float)
        self.vel = np.zeros(2)
        self.acc = np.zeros(2)

        self.tag = tag
        self.col_tags = col_tags
        self.shape = shape
        self.color = color

        if shape == "circle":
            self.radius = radius
            self.inertia = 0.5 * mass * radius**2

        elif shape == "triangle":
            if vertices is not None:
                self.vertices = np.array(vertices, dtype=float)
            else:
                h = np.sqrt(3) / 2 * radius
                self.vertices = np.array(
                    [[0, -2 / 3 * h], [-radius / 2, 1 / 3 * h], [radius / 2, 1 / 3 * h]]
                )
            self.inertia = mass * radius**2 / 12

        else:
            raise ValueError("Shape no soportado")

        self.mass = mass
        self.inv_mass = 0 if mass == 0 else 1 / mass
        self.inv_inertia = 0 if self.inertia == 0 else 1 / self.inertia

        self.rotation = 0.0
        self.angular_velocity = 0.0
        self.torque = 0.0

        self.forces = np.zeros(2)
        self.drag = 0.47

        self.restitution = restitution
        self.friction = friction

    def apply_force(self, f):
        self.forces += np.array(f, dtype=float)

    def apply_torque(self, t):
        self.torque += t

    def clear_forces(self):
        self.forces[:] = 0
        self.torque = 0

    def get_global_vertices(self):
        if self.shape != "triangle":
            return None
        c, s = np.cos(self.rotation), np.sin(self.rotation)
        R = np.array([[c, -s], [s, c]])
        return np.dot(self.vertices, R.T) + self.pos
