import numpy as np


def closest_point_on_segment(p, a, b):
    ab = b - a
    t = np.dot(p - a, ab) / np.dot(ab, ab)
    t = np.clip(t, 0, 1)
    return a + t * ab


def check_collision(a, b):
    if a.tag not in b.col_tags:
        return None

    if b.tag not in a.col_tags:
        return None

    if a.shape == "circle" and b.shape == "circle":
        delta = b.pos - a.pos
        dist = np.linalg.norm(delta)
        if dist < a.radius + b.radius:
            normal = delta / (dist + 1e-8)
            penetration = a.radius + b.radius - dist
            contact_point = a.pos + normal * a.radius
            return normal, penetration, contact_point
        return None

    elif (a.shape == "circle" and b.shape == "triangle") or (
        a.shape == "triangle" and b.shape == "circle"
    ):
        if a.shape == "triangle":
            a, b = b, a

        verts = b.get_global_vertices()
        closest_dist = float("inf")
        closest_point = None

        for i in range(len(verts)):
            p1 = verts[i]
            p2 = verts[(i + 1) % len(verts)]
            point = closest_point_on_segment(a.pos, p1, p2)
            d = np.linalg.norm(a.pos - point)
            if d < closest_dist:
                closest_dist = d
                closest_point = point

        if closest_dist < a.radius:
            normal = (a.pos - closest_point) / (closest_dist + 1e-8)
            penetration = a.radius - closest_dist
            contact_point = closest_point
            return normal, penetration, contact_point
        return None

    elif a.shape == "triangle" and b.shape == "triangle":
        verts_a = a.get_global_vertices()
        verts_b = b.get_global_vertices()
        min_overlap = float("inf")
        collision_normal = np.zeros(2)

        def get_normals(verts):
            normals = []
            for i in range(len(verts)):
                p1 = verts[i]
                p2 = verts[(i + 1) % len(verts)]
                edge = p2 - p1
                normal = np.array([-edge[1], edge[0]])
                normal /= np.linalg.norm(normal) + 1e-8
                normals.append(normal)
            return normals

        axes = get_normals(verts_a) + get_normals(verts_b)

        for axis in axes:
            proj_a = [np.dot(v, axis) for v in verts_a]
            proj_b = [np.dot(v, axis) for v in verts_b]
            min_a, max_a = min(proj_a), max(proj_a)
            min_b, max_b = min(proj_b), max(proj_b)
            overlap = min(max_a, max_b) - max(min_a, min_b)
            if overlap <= 0:
                return None
            elif overlap < min_overlap:
                min_overlap = overlap
                collision_normal = axis

        proj_a_on_normal = [(v, np.dot(v, collision_normal)) for v in verts_a]
        proj_b_on_normal = [(v, np.dot(v, collision_normal)) for v in verts_b]
        min_proj_a = min(p[1] for p in proj_a_on_normal)
        max_proj_b = max(p[1] for p in proj_b_on_normal)

        deepest_points = []
        for v, proj in proj_a_on_normal:
            if proj <= max_proj_b:
                deepest_points.append(v)
        for v, proj in proj_b_on_normal:
            if proj >= min_proj_a:
                deepest_points.append(v)
        if deepest_points:
            contact_point = np.mean(deepest_points, axis=0)
        else:
            contact_point = (np.mean(verts_a, axis=0) + np.mean(verts_b, axis=0)) / 2

        return collision_normal, min_overlap, contact_point

    return None


def resolve_collision_full(a, b, normal, contact_point, penetration):
    total_inv_mass = a.inv_mass + b.inv_mass
    if total_inv_mass == 0:
        return

    a.pos -= normal * (penetration * (a.inv_mass / total_inv_mass))
    b.pos += normal * (penetration * (b.inv_mass / total_inv_mass))

    ra = contact_point - a.pos
    rb = contact_point - b.pos

    rv = (b.vel + np.cross(getattr(b, "ang_vel", 0), rb)) - (
        a.vel + np.cross(getattr(a, "ang_vel", 0), ra)
    )
    vel_along_normal = np.dot(rv, normal)
    if vel_along_normal > 0:
        return

    e = min(getattr(a, "restitution", 0), getattr(b, "restitution", 0))
    ra_cross_n = np.cross(ra, normal)
    rb_cross_n = np.cross(rb, normal)
    inv_mass_sum = (
        a.inv_mass
        + b.inv_mass
        + (ra_cross_n**2) * getattr(a, "inv_inertia", 0)
        + (rb_cross_n**2) * getattr(b, "inv_inertia", 0)
    )
    if inv_mass_sum == 0:
        return
    j = -(1 + e) * vel_along_normal
    j /= inv_mass_sum
    impulse = j * normal

    a.vel -= impulse * a.inv_mass
    b.vel += impulse * b.inv_mass
    if hasattr(a, "ang_vel") and hasattr(a, "inv_inertia"):
        a.ang_vel -= ra_cross_n * j * a.inv_inertia
    if hasattr(b, "ang_vel") and hasattr(b, "inv_inertia"):
        b.ang_vel += rb_cross_n * j * b.inv_inertia

    tangent = rv - vel_along_normal * normal
    tangent_norm = np.linalg.norm(tangent)
    if tangent_norm > 1e-8:
        tangent = tangent / tangent_norm
        jt = -np.dot(rv, tangent)
        jt /= inv_mass_sum
        mu = np.sqrt(getattr(a, "friction", 0) ** 2 + getattr(b, "friction", 0) ** 2)
        jt = np.clip(jt, -j * mu, j * mu)
        friction_impulse = jt * tangent
        a.vel -= friction_impulse * a.inv_mass
        b.vel += friction_impulse * b.inv_mass
        if hasattr(a, "ang_vel") and hasattr(a, "inv_inertia"):
            a.ang_vel -= np.cross(ra, friction_impulse) * a.inv_inertia
        if hasattr(b, "ang_vel") and hasattr(b, "inv_inertia"):
            b.ang_vel += np.cross(rb, friction_impulse) * b.inv_inertia
