from helperclasses import Ray, Intersection, Material, changeRayFrame, getRayPoint, changeIntersectFrame

import taichi as ti
import taichi.math as tm

EPSILON = 10 ** (-5)

@ti.dataclass
class Sphere:
    material_id: int
    radius: float
    M: tm.mat4
    M_inv: tm.mat4
    velocity: tm.vec3

@ti.func
def intersectSphere(sphere: Sphere, ray: Ray, t_min: float, t_max: float) -> Intersection:
    ''' Ray-sphere intersection  
    Args:
        sphere (Sphere): sphere to intersect with
        ray (Ray): ray in world space
        t_min (float): minimum t value for valid intersection
        t_max (float): maximum t value for valid intersection
    Returns:
        Intersection: intersection data (is_hit, t, normal, point, material)
    '''

    hit = Intersection() # default is no intersection (is_hit = False)

    # Objective 2: Implement ray-sphere intersection
    world_ray = ray
    if ray.time != 0.0:
        world_ray = Ray(ray.origin - sphere.velocity * ray.time, ray.direction, ray.time)
    local_ray = changeRayFrame(world_ray, sphere.M_inv)

    p = local_ray.origin
    d = local_ray.direction
    R = sphere.radius

    a = tm.dot(d, d)
    b_half = tm.dot(p, d)
    c = tm.dot(p, p) - R * R

    discriminant = b_half * b_half - a * c

    if discriminant >= 0.0:
        sqrt_disc = tm.sqrt(discriminant)
        t1 = (-b_half - sqrt_disc) / a
        t2 = (-b_half + sqrt_disc) / a

        t_hit = 0.0
        hit_found = False
        if t1 >= t_min and t1 <= t_max:
            t_hit = t1
            hit_found = True
        elif t2 >= t_min and t2 <= t_max:
            t_hit = t2
            hit_found = True

        if hit_found:
            local_pos = getRayPoint(local_ray, t_hit)
            local_normal = tm.normalize(local_pos) # outward normal
            hit.is_hit = True
            hit.t = t_hit
            hit.position = local_pos
            hit.normal = local_normal
            hit.mat = sphere.material_id
            hit = changeIntersectFrame(hit, sphere.M, sphere.M_inv)
            if ray.time != 0.0:
                hit.position += sphere.velocity * ray.time

    return hit



@ti.dataclass
class Plane:
    material_id: int    
    normal: tm.vec3         # only plane normal (goes through origin in local space)
    M: tm.mat4              # transformation matrix to world space  
    M_inv: tm.mat4          # inverse transformation matrix to local space  

@ti.func
def intersectPlane(plane: Plane, ray: Ray, t_min: float, t_max: float) -> Intersection:
    ''' Ray-plane intersection
    Args:
        plane (Plane): plane to intersect with
        ray (Ray): ray in world space
        t_min (float): minimum t value for valid intersection
        t_max (float): maximum t value for valid intersection
    Returns:
        Intersection: intersection data (is_hit, t, normal, point, material)
        
        Note, nominally the intersection will be computed with the plane
        at the origin with the specified normal.  For a plane away from 
        the origin, the M and M_inv members of the Plane class must be used to 
        transform the ray into the plane's local frame for intersection, and
        likewise used to transform the resulting intersection data back to world space.

        Note, the plane can have two materials (when two_materials is true) which
        are applied in a checkerboard pattern in the plane's local XZ plane.
    '''

    hit = Intersection() # default is no intersection (is_hit = False)

    # Objective 5: Implement ray-plane intersection
    local_ray = changeRayFrame(ray, plane.M_inv)

    denom = tm.dot(local_ray.direction, plane.normal)
    if ti.abs(denom) > 1e-6:
        t = -tm.dot(local_ray.origin, plane.normal) / denom
        if t >= t_min and t <= t_max:
            local_pos = getRayPoint(local_ray, t)
            hit.is_hit = True
            hit.t = t
            hit.position = local_pos
            hit.normal = plane.normal
            hit.mat = plane.material_id
            hit.texture_coords = tm.vec3(local_pos.x, local_pos.z, 0.0)
            hit = changeIntersectFrame(hit, plane.M, plane.M_inv)

    return hit


@ti.dataclass
class AABox:
    material_id: int
    minpos: tm.vec3     # lower left corner
    maxpos: tm.vec3     # upper right corner
    M: tm.mat4
    M_inv: tm.mat4
    velocity: tm.vec3

@ti.func
def intersectAABox(aabox: AABox, ray: Ray, t_min: float, t_max: float) -> Intersection:
    hit = Intersection() # default is no intersection (is_hit = False)

    # Objective 7: Ray-AABox intersection using the slab method
    world_ray = ray
    if ray.time != 0.0:
        world_ray = Ray(ray.origin - aabox.velocity * ray.time, ray.direction, ray.time)
    local_ray = changeRayFrame(world_ray, aabox.M_inv)
    p = local_ray.origin
    d = local_ray.direction

    dx = d.x if ti.abs(d.x) > 1e-12 else (1e-12 if d.x >= 0.0 else -1e-12)
    dy = d.y if ti.abs(d.y) > 1e-12 else (1e-12 if d.y >= 0.0 else -1e-12)
    dz = d.z if ti.abs(d.z) > 1e-12 else (1e-12 if d.z >= 0.0 else -1e-12)

    tx_min = (aabox.minpos.x - p.x) / dx
    tx_max = (aabox.maxpos.x - p.x) / dx
    tx_entry = ti.min(tx_min, tx_max)
    tx_exit = ti.max(tx_min, tx_max)

    ty_min = (aabox.minpos.y - p.y) / dy
    ty_max = (aabox.maxpos.y - p.y) / dy
    ty_entry = ti.min(ty_min, ty_max)
    ty_exit = ti.max(ty_min, ty_max)

    tz_min = (aabox.minpos.z - p.z) / dz
    tz_max = (aabox.maxpos.z - p.z) / dz
    tz_entry = ti.min(tz_min, tz_max)
    tz_exit = ti.max(tz_min, tz_max)

    t_entry = ti.max(ti.max(tx_entry, ty_entry), tz_entry)
    t_exit = ti.min(ti.min(tx_exit, ty_exit), tz_exit)

    if t_exit >= t_entry:
        t_hit = -1.0
        hit_normal = tm.vec3(0.0)
        if t_entry >= t_min and t_entry <= t_max:
            t_hit = t_entry
            if t_entry == tx_entry:
                hit_normal = tm.vec3(-1.0 if tx_entry == tx_min else 1.0, 0.0, 0.0)
            elif t_entry == ty_entry:
                hit_normal = tm.vec3(0.0, -1.0 if ty_entry == ty_min else 1.0, 0.0)
            else:
                hit_normal = tm.vec3(0.0, 0.0, -1.0 if tz_entry == tz_min else 1.0)
        elif t_exit >= t_min and t_exit <= t_max:
            t_hit = t_exit
            if t_exit == tx_exit:
                hit_normal = tm.vec3(1.0 if tx_exit == tx_max else -1.0, 0.0, 0.0)
            elif t_exit == ty_exit:
                hit_normal = tm.vec3(0.0, 1.0 if ty_exit == ty_max else -1.0, 0.0)
            else:
                hit_normal = tm.vec3(0.0, 0.0, 1.0 if tz_exit == tz_max else -1.0)

        if t_hit >= 0.0:
            hit.is_hit = True
            hit.t = t_hit
            hit.position = getRayPoint(local_ray, t_hit)
            hit.normal = hit_normal
            hit.mat = aabox.material_id
            hit = changeIntersectFrame(hit, aabox.M, aabox.M_inv)
            if ray.time != 0.0:
                hit.position += aabox.velocity * ray.time

    return hit


@ti.dataclass
class Mesh:
    material_id: int
    faces_ids_start: ti.i32
    faces_ids_count: ti.i32
    M: tm.mat4
    M_inv: tm.mat4
    bbox_min: tm.vec3
    bbox_max: tm.vec3
    velocity: tm.vec3
    has_uv: int

@ti.func
def hitAABB(bmin: tm.vec3, bmax: tm.vec3, p: tm.vec3, d: tm.vec3, t_min: float, t_max: float) -> bool:
    tmin = t_min
    tmax = t_max
    for k in ti.static(range(3)):
        safe_d = d[k] if ti.abs(d[k]) > 1e-12 else (1e-12 if d[k] >= 0.0 else -1e-12)
        inv_d = 1.0 / safe_d
        t0 = (bmin[k] - p[k]) * inv_d
        t1 = (bmax[k] - p[k]) * inv_d
        tmin = ti.max(tmin, ti.min(t0, t1))
        tmax = ti.min(tmax, ti.max(t0, t1))
    return tmax >= tmin

@ti.func
def intersectMesh(mesh: Mesh,                  # data for this mesh (start face and number of faces, etc.)
                  meshes_verts: ti.template(), # all vertices (for all meshes)
                  meshes_faces: ti.template(), # all faces (for all meshes)
                  meshes_uvs: ti.template(),
                  ray: Ray,
                  t_min: float,
                  t_max: float
) -> Intersection:
    
    out_intersect = Intersection() # default is no intersection (is_hit = False)

    # Objective 8: Implement ray-mesh intersection
    world_ray = ray
    if ray.time != 0.0:
        world_ray = Ray(ray.origin - mesh.velocity * ray.time, ray.direction, ray.time)
    local_ray = changeRayFrame(world_ray, mesh.M_inv)
    p = local_ray.origin
    d = local_ray.direction

    closest_t = t_max
    hit_pos = tm.vec3(0.0)
    hit_normal = tm.vec3(0.0)
    hit_uv = tm.vec2(0.0)
    is_hit = False

    if hitAABB(mesh.bbox_min, mesh.bbox_max, p, d, t_min, t_max):
        ti.loop_config(serialize=True)
        for i in range(mesh.faces_ids_start, mesh.faces_ids_start + mesh.faces_ids_count):
            face = meshes_faces[i]
            a = meshes_verts[face[0]]
            b = meshes_verts[face[1]]
            c = meshes_verts[face[2]]

            ab = b - a
            ac = c - a
            n = tm.cross(ab, ac)

            denom = tm.dot(d, n)
            if ti.abs(denom) > 1e-6:
                t = tm.dot(a - p, n) / denom

                if t >= t_min and t < closest_t:
                    x = p + t * d

                    c1 = tm.cross(b - a, x - a)
                    c2 = tm.cross(c - b, x - b)
                    c3 = tm.cross(a - c, x - c)

                    if tm.dot(c1, n) >= 0.0 and tm.dot(c2, n) >= 0.0 and tm.dot(c3, n) >= 0.0:
                        is_hit = True
                        closest_t = t
                        hit_pos = x
                        hit_normal = n
                        if mesh.has_uv == 1:
                            n_sq = tm.dot(n, n)
                            if n_sq > 1e-12:
                                inv_n_sq = 1.0 / n_sq
                                w_a = tm.dot(c2, n) * inv_n_sq
                                w_b = tm.dot(c3, n) * inv_n_sq
                                w_c = 1.0 - w_a - w_b
                                hit_uv = w_a * meshes_uvs[face[0]] + w_b * meshes_uvs[face[1]] + w_c * meshes_uvs[face[2]]

    if is_hit:
        out_intersect.is_hit = True
        out_intersect.t = closest_t
        out_intersect.position = hit_pos
        out_intersect.normal = tm.normalize(hit_normal)
        out_intersect.mat = mesh.material_id
        out_intersect.texture_coords = tm.vec3(hit_uv.x, hit_uv.y, 0.0)
        out_intersect = changeIntersectFrame(out_intersect, mesh.M, mesh.M_inv)
        if ray.time != 0.0:
            out_intersect.position += mesh.velocity * ray.time

    return out_intersect
