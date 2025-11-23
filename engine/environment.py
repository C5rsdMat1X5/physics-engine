import numpy as np
from .rigidbody import RigidBody
from .forces import apply_all_forces
from .integrator import integrate
from .collisions import check_collision, resolve_collision_full


class PhysicsEnv:
    def __init__(self, gravity=(0, 500)):
        self.gravity = np.array(gravity, dtype=float)
        self.bodies = []

    def create_body(self, **kwargs):
        body = RigidBody(**kwargs)
        self.bodies.append(body)
        return body

    def remove_body(self, body):
        if body in self.bodies:
            self.bodies.remove(body)

    def clear_bodies(self):
        self.bodies.clear()

    def get_bodies_by_shape(self, shape):
        return [b for b in self.bodies if b.shape == shape]

    def find_body_at_pos(self, pos, radius=5):
        pos = np.array(pos, dtype=float)
        for body in self.bodies:
            if body.shape == "circle":
                if np.linalg.norm(body.pos - pos) <= body.radius + radius:
                    return body
            elif body.shape == "triangle":
                verts = body.get_global_vertices()
                center = np.mean(verts, axis=0)
                max_dist = max(np.linalg.norm(v - center) for v in verts)
                if np.linalg.norm(center - pos) <= max_dist + radius:
                    return body
        return None

    def step(self, dt):
        for body in self.bodies:
            apply_all_forces(body, self.gravity, dt)
        for body in self.bodies:
            integrate(body, dt, self.gravity)
        n = len(self.bodies)
        for i in range(n):
            for j in range(i + 1, n):
                a = self.bodies[i]
                b = self.bodies[j]
                collision_info = check_collision(a, b)
                if collision_info is not None:
                    normal, penetration, contact_point = collision_info
                    resolve_collision_full(a, b, normal, penetration, contact_point)

    def substep(self, dt, n):
        for _ in range(n):
            self.step(dt / n)

    def set_gravity(self, vector):
        self.gravity = np.array(vector, dtype=float)
