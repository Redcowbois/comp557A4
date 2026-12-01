import geometry as geom
from helperclasses import Ray, Intersection, Light, Material
from camera import Camera

import numpy as np

import taichi as ti
import taichi.math as tm

shadow_epsilon = 10**(-2)

@ti.data_oriented
class Scene:
    def __init__( self ):
        ## Allocate empty fields with default sizes    
        # Taichi does not accept a zero-length field, so we create a field of size at least one if the list is empty.
        # Moreover, different sized fields will cause recompilation when used in kernels, so minimums are set to try
        # to ensure kernel reuse.  Finally, the count fields to track the number of objects must be put into fields
        # to hide the value from the hash used for compilation caching. 
        
        self.nb_spheres = ti.field(dtype=int, shape=())        
        self.spheres = geom.Sphere.field(shape=(10))
        self.nb_planes = ti.field(dtype=int, shape=())
        self.planes = geom.Plane.field(shape=(1))
        self.nb_aaboxes = ti.field(dtype=int, shape=())
        self.aaboxes = geom.AABox.field(shape=(30))
        self.nb_meshes = ti.field(dtype=int, shape=())
        self.meshes = geom.Mesh.field(shape=(5))
        self.nb_lights = ti.field(dtype=int, shape=())
        self.lights = Light.field(shape=(5))
        self.meshes_verts = ti.Vector.field(3, shape=(10000), dtype=float)
        self.meshes_faces = ti.Vector.field(3, shape=(10000), dtype=int)
        self.meshes_uvs = ti.Vector.field(2, shape=(10000), dtype=float)

        self.iter_counter = ti.field(dtype=float, shape=())

        # Sizes ideally should match exactly the numpy stuff we plan to load in.
        self.texture_data = ti.Vector.field(3, dtype=ti.f32, shape=(1,256,256))
        self.texture_sizes = ti.field(ti.i32, shape=(1,2)) # could be a vector field instead

        self.material_field = Material.field(shape=(20))

        self.env_map_id = ti.field(dtype=int, shape=())
        self.env_power = ti.field(dtype=float, shape=())
        self.path_tracing = ti.field(dtype=int, shape=())

        self.image = ti.Vector.field( n=3, dtype=float, shape=(512, 700) )


    def load(
            self,
            camera: Camera,
            ambient: tm.vec3,
            texture_data: np.array, # NxWxHx3
            texture_sizes: np.array,
            materials,
            objects,
            lights,
            meshes_verts: np.array,
            meshes_faces: np.array,
            env_map_id: int = -1,
            env_power: float = 1.0,
            meshes_uvs: np.array = None,
            path_tracing: bool = False,
    ):
        self.camera = camera
        self.ambient = ambient  # ambient lighting
        self.env_map_id[None] = env_map_id
        self.env_power[None] = env_power
        self.path_tracing[None] = 1 if path_tracing else 0
        
        print("Texture data shape:", texture_data.shape, "field shape:", self.texture_data.shape)

        if self.texture_data.shape[2] != texture_data.shape[2] or self.texture_data.shape[1] != texture_data.shape[1] or self.texture_data.shape[0] < texture_data.shape[0]:
            print("Warning: reallocating texture_data field to match loaded textures")
            self.texture_data = ti.Vector.field(3, dtype=ti.f32, shape=(texture_data.shape[0], texture_data.shape[1], texture_data.shape[2]))
        print("Texture data shape:", texture_data.shape, "field shape:", self.texture_data.shape)
        self.texture_data.from_numpy(texture_data)

        print("now doing texture sizes")
        if self.texture_sizes.shape[0] != texture_sizes.shape[0]:
            print("Warning: reallocating texture_sizes field to match loaded number of textures")
            self.texture_sizes = ti.field(ti.i32, shape=texture_sizes.shape)
        self.texture_sizes.from_numpy(texture_sizes)

        print("Doing materials")
        if len(materials) > self.material_field.shape[0]:
            print("Warning: reallocating material_field to larger size")
            self.material_field = Material.field(shape=(len(materials)))
        for i,m in enumerate(materials): self.material_field[i] = m

        self.nb_spheres[None] = len(objects["sphere"])        
        if self.nb_spheres[None] > self.spheres.shape[0]:
            print("Warning: reallocating spheres field to larger size")
            self.spheres = geom.Sphere.field(shape=(self.nb_spheres[None]))
        for i,s in enumerate(objects["sphere"]): self.spheres[i] = s
        
        self.nb_planes[None] = len(objects["plane"])
        if self.nb_planes[None] > self.planes.shape[0]:
            print("Warning: reallocating planes field to larger size")
            self.planes = geom.Plane.field(shape=(self.nb_planes[None]))
        for i,p in enumerate(objects["plane"]): self.planes[i] = p

        self.nb_aaboxes[None] = len(objects["box"])
        if self.nb_aaboxes[None] > self.aaboxes.shape[0]:
            print("Warning: reallocating aaboxes field to larger size")
            self.aaboxes = geom.AABox.field(shape=(self.nb_aaboxes[None]))
        for i,a in enumerate(objects["box"]): self.aaboxes[i] = a

        self.nb_meshes[None] = len(objects["mesh"])
        if self.nb_meshes[None] > self.meshes.shape[0]:
            print("Warning: reallocating meshes field to larger size")
            self.meshes = geom.Mesh.field(shape=(self.nb_meshes[None]))
        for i,m in enumerate(objects["mesh"]): self.meshes[i] = m

        print("done with geometry")     

        self.nb_lights[None] = len(lights)
        self.lights = Light.field(shape=max(5, self.nb_lights[None]))
        if self.nb_lights[None] > self.lights.shape[0]:
            print("Warning: reallocating lights field to larger size")
            self.lights = Light.field(shape=(self.nb_lights[None]))
        # TODO: Does this work?  it seems preferable to the for enumerate loop
        #self.lights.copy_from(lights)
        for i,l in enumerate(lights): self.lights[i] = l

        print("done with lights")

        if meshes_verts.shape[0] > 0: # only copy if there actually are meshes!
            if (self.meshes_verts.shape[0] != meshes_verts.shape[0]):
                self.meshes_verts = ti.Vector.field(3, shape=(meshes_verts.shape[0]), dtype=float)
                self.meshes_uvs = ti.Vector.field(2, shape=(meshes_verts.shape[0]), dtype=float)
            if (self.meshes_faces.shape[0] != meshes_faces.shape[0]):
                self.meshes_faces = ti.Vector.field(3, shape=(meshes_faces.shape[0]), dtype=int)
            self.meshes_verts.from_numpy(meshes_verts)
            self.meshes_faces.from_numpy(meshes_faces)
            if meshes_uvs is not None:
                self.meshes_uvs.from_numpy(meshes_uvs)

        if self.image.shape[0] != self.camera.width or self.image.shape[1] != self.camera.height:
            print("Warning: reallocating image field to match camera dimensions")
            self.image = ti.Vector.field( n=3, dtype=float, shape=(self.camera.width, self.camera.height) )

        self.iter_counter[None] = 0.0

        print("Scene loaded into Scene object.")

    @ti.func
    def sample_cosine_hemisphere(self, n: tm.vec3) -> tm.vec3:
        u1 = ti.random()
        u2 = ti.random()
        r = tm.sqrt(u1)
        phi = 2.0 * tm.pi * u2
        x = r * tm.cos(phi)
        y = r * tm.sin(phi)
        z = tm.sqrt(ti.max(0.0, 1.0 - u1))

        up = tm.vec3(0.0, 1.0, 0.0) if ti.abs(n.y) < 0.999 else tm.vec3(1.0, 0.0, 0.0)
        t = tm.normalize(tm.cross(up, n))
        b = tm.cross(n, t)
        return tm.normalize(t * x + b * y + n * z)

    @ti.func
    def trace_ray(self, ray: Ray) -> tm.vec3:
        sample_colour = tm.vec3(0, 0, 0)
        throughput = tm.vec3(1, 1, 1)
        cur_ray = ray
        alive = 1
        pt = self.path_tracing[None]

        ti.loop_config(serialize=True)
        for depth in range(8):
            if alive == 1:
                intersect = self.intersect_scene(cur_ray, 0, float('inf'))
                if not intersect.is_hit:
                    if self.env_map_id[None] != -1:
                        sample_colour += throughput * self.getEnvColour(cur_ray.direction)
                    alive = 0
                else:
                    mat = self.material_field[intersect.mat]
                    if mat.bump_strength > 0.0:
                        intersect.normal = self.perturb_normal(mat, intersect)
                    d = tm.normalize(cur_ray.direction)
                    n_out = tm.normalize(intersect.normal)

                    sample_colour += throughput * mat.emission

                    n = n_out
                    cos_i = -tm.dot(d, n)
                    entering = 1
                    if cos_i < 0.0:
                        n = -n_out
                        cos_i = -cos_i
                        entering = 0

                    do_fresnel_opaque = 0
                    if mat.transmission == 0.0 and mat.fresnel == 1:
                        r0 = (1.0 - mat.ior) / (1.0 + mat.ior)
                        r0 = r0 * r0
                        f_r = r0 + (1.0 - r0) * tm.pow(ti.max(1.0 - cos_i, 0.0), 5.0)
                        if ti.random() < f_r:
                            do_fresnel_opaque = 1

                    # Single direct-lighting call site keeps kernel inlining compact
                    direct_weight = 0.0
                    if pt == 0:
                        if mat.transmission > 0.0:
                            direct_weight = 1.0 - mat.transmission
                        elif do_fresnel_opaque == 1:
                            direct_weight = 0.0
                        elif mat.reflectivity > 0.0:
                            direct_weight = 1.0 - mat.reflectivity
                        else:
                            direct_weight = 1.0
                    elif self.nb_lights[None] > 0 and mat.transmission == 0.0 and do_fresnel_opaque == 0:
                        direct_weight = 1.0 - mat.reflectivity

                    if direct_weight > 0.0:
                        sample_colour += throughput * direct_weight * self.compute_shading(intersect, cur_ray)

                    if mat.transmission > 0.0:
                        eta = 1.0 / mat.ior if entering == 1 else mat.ior
                        k = 1.0 - eta * eta * (1.0 - cos_i * cos_i)

                        r0 = (1.0 - mat.ior) / (1.0 + mat.ior)
                        r0 = r0 * r0
                        cos_theta = cos_i
                        if k >= 0.0 and eta > 1.0:
                            cos_theta = tm.sqrt(ti.max(k, 0.0))
                        fresnel_r = r0 + (1.0 - r0) * tm.pow(ti.max(1.0 - cos_theta, 0.0), 5.0)
                        if k < 0.0:
                            fresnel_r = 1.0

                        if k < 0.0 or ti.random() < fresnel_r:
                            r_dir = tm.normalize(d - 2.0 * tm.dot(d, n) * n)
                            cur_ray = Ray(intersect.position + shadow_epsilon * n, r_dir, cur_ray.time)
                        else:
                            sqrt_k = tm.sqrt(ti.max(k, 0.0))
                            t_dir = tm.normalize(eta * d + (eta * cos_i - sqrt_k) * n)
                            cur_ray = Ray(intersect.position - shadow_epsilon * n, t_dir, cur_ray.time)
                            if entering == 1:
                                throughput *= mat.diffuse

                        throughput *= mat.transmission
                    elif do_fresnel_opaque == 1 or (mat.reflectivity > 0.0 and (pt == 0 or ti.random() < mat.reflectivity)):
                        r_dir = tm.normalize(d - 2.0 * tm.dot(d, n) * n)
                        cur_ray = Ray(intersect.position + shadow_epsilon * n, r_dir, cur_ray.time)
                        if do_fresnel_opaque == 0 and pt == 0:
                            throughput *= mat.reflectivity
                    elif pt == 1:
                        bounce_dir = self.sample_cosine_hemisphere(n)
                        cur_ray = Ray(intersect.position + shadow_epsilon * n, bounce_dir, cur_ray.time)
                        throughput *= self.eval_albedo(mat, intersect)
                    else:
                        alive = 0

                    max_tp = ti.max(throughput.x, ti.max(throughput.y, throughput.z))
                    if max_tp < 1e-4:
                        alive = 0
                    elif pt == 1 and depth >= 3:
                        p_rr = ti.min(max_tp, 0.95)
                        if ti.random() > p_rr:
                            alive = 0
                        else:
                            throughput /= p_rr

        return sample_colour

    @ti.kernel
    def render( self ):
        self.iter_counter[None] += 1.0
        for x,y in ti.ndrange(self.camera.width, self.camera.height):
            ray = self.camera.create_ray( x, y )
            sample_colour = self.trace_ray(ray)
            self.image[x,y] += (sample_colour - self.image[x,y]) / self.iter_counter[None]


    @ti.func
    def intersect_scene(self, ray: Ray, t_min: float, t_max: float) -> Intersection:
        best = Intersection() # default is no intersection (is_hit = False)        
        ti.loop_config(serialize=True) 
        for i in range(self.nb_spheres[None]):
            hit = geom.intersectSphere(self.spheres[i], ray, t_min, t_max )
            if hit.is_hit: best = hit; t_max = hit.t # keep best hit only
        ti.loop_config(serialize=True) 
        for i in range(self.nb_planes[None]):
            hit = geom.intersectPlane(self.planes[i], ray, t_min, t_max )
            if hit.is_hit: best = hit; t_max = hit.t                
        ti.loop_config(serialize=True) 
        for i in range(self.nb_aaboxes[None]):
            hit = geom.intersectAABox(self.aaboxes[i], ray, t_min, t_max )
            if hit.is_hit: best = hit; t_max = hit.t
        ti.loop_config(serialize=True) 
        for i in range(self.nb_meshes[None]):
            hit = geom.intersectMesh(self.meshes[i], self.meshes_verts, self.meshes_faces, self.meshes_uvs, ray, t_min, t_max)
            if hit.is_hit: best = hit; t_max = hit.t
        return best


    @ti.func
    def compute_shading(self, intersect: Intersection, ray: Ray) -> tm.vec3:
        sample_colour = tm.vec3(0, 0, 0)

        material = self.material_field[intersect.mat]
        kd = self.eval_albedo(material, intersect)

        # Ambient shading (skipped in path tracing where GI provides indirect fill)
        if self.path_tracing[None] == 0:
            sample_colour += self.ambient * kd

        intersect.normal = tm.normalize(intersect.normal)

        v = -tm.normalize(ray.direction)

        ti.loop_config(serialize=True) 
        for l in range(self.nb_lights[None]):
            light = self.lights[l]
            l_dir = light.vector
            attenuation = 1.0
            t_max_light = 1e10

            if light.ltype >= 1: # point or area light
                target_pos = light.vector
                if light.ltype == 2:
                    target_pos += (ti.random() - 0.5) * light.edge_u + (ti.random() - 0.5) * light.edge_v
                to_light = target_pos - intersect.position
                dist = tm.length(to_light)
                if dist > 0.0:
                    l_dir = to_light / dist
                # Attenuation coefficients: [quadratic, linear, constant]
                denom = light.attenuation[2] + light.attenuation[1] * dist + light.attenuation[0] * dist * dist
                if denom > 0.0:
                    attenuation = 1.0 / denom
                t_max_light = dist

            n_dot_l = tm.dot(intersect.normal, l_dir)
            if n_dot_l > 0.0:
                shadow_ray = Ray(intersect.position + shadow_epsilon * intersect.normal, l_dir, ray.time)
                shadow_hit = self.intersect_scene(shadow_ray, 0.0, t_max_light)
                if not shadow_hit.is_hit:
                    # Diffuse shading (Lambertian)
                    diffuse_term = kd * light.colour * n_dot_l * attenuation
                    sample_colour += diffuse_term

                    # Specular shading (Blinn-Phong)
                    h = tm.normalize(v + l_dir)
                    n_dot_h = tm.dot(intersect.normal, h)
                    if n_dot_h > 0.0 and material.shininess > 0.0:
                        specular_term = material.specular * light.colour * tm.pow(n_dot_h, material.shininess) * attenuation
                        sample_colour += specular_term

        return sample_colour
    
    @ti.func
    def getTextureColour( self, texture_id: int, u: float, v: float ) -> tm.vec3:
        tex_width = self.texture_sizes[texture_id, 0]
        tex_height = self.texture_sizes[texture_id, 1]
        u = u - tm.floor(u) # wrap!
        v = v - tm.floor(v)
        x = ti.cast(u * tex_width, ti.i32) % tex_width
        y = ti.cast(v * tex_height, ti.i32) % tex_height
        return self.texture_data[texture_id,y,x] # or is it x,y?  

    @ti.func
    def getEnvColour(self, direction: tm.vec3) -> tm.vec3:
        d = tm.normalize(direction)
        u = 0.5 + tm.atan2(d.z, d.x) / (2.0 * tm.pi)
        v = 0.5 - tm.asin(ti.min(ti.max(d.y, -1.0), 1.0)) / tm.pi
        u = u - tm.floor(u)
        v = ti.min(ti.max(v, 0.0), 0.9999)

        tex_id = self.env_map_id[None]
        w = self.texture_sizes[tex_id, 0]
        h = self.texture_sizes[tex_id, 1]
        fx = u * w - 0.5
        fy = v * h - 0.5
        x0 = ti.cast(tm.floor(fx), ti.i32) % w
        y0 = ti.min(ti.max(ti.cast(tm.floor(fy), ti.i32), 0), h - 1)
        x1 = (x0 + 1) % w
        y1 = ti.min(y0 + 1, h - 1)
        tx = fx - tm.floor(fx)
        ty = fy - tm.floor(fy)

        c00 = self.texture_data[tex_id, y0, x0]
        c10 = self.texture_data[tex_id, y0, x1]
        c01 = self.texture_data[tex_id, y1, x0]
        c11 = self.texture_data[tex_id, y1, x1]
        c0 = c00 * (1.0 - tx) + c10 * tx
        c1 = c01 * (1.0 - tx) + c11 * tx
        return (c0 * (1.0 - ty) + c1 * ty) * self.env_power[None]

    @ti.func
    def fade(self, t: float) -> float:
        return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)

    @ti.func
    def grad3(self, ix: ti.i32, iy: ti.i32, iz: ti.i32, dx: float, dy: float, dz: float) -> float:
        h = ti.cast(ix, ti.u32) * ti.u32(374761393) + ti.cast(iy, ti.u32) * ti.u32(668265263) + ti.cast(iz, ti.u32) * ti.u32(2147483647)
        h = (h ^ (h >> ti.u32(13))) * ti.u32(1274126177)
        h = h ^ (h >> ti.u32(16))
        idx = ti.cast(h & ti.u32(15), ti.i32)
        u = dx if idx < 8 else dy
        v = dy if idx < 4 else (dx if (idx == 12 or idx == 14) else dz)
        su = u if (idx & 1) == 0 else -u
        sv = v if (idx & 2) == 0 else -v
        return su + sv

    @ti.func
    def perlin3(self, p: tm.vec3) -> float:
        ix = ti.cast(tm.floor(p.x), ti.i32)
        iy = ti.cast(tm.floor(p.y), ti.i32)
        iz = ti.cast(tm.floor(p.z), ti.i32)
        fx = p.x - tm.floor(p.x)
        fy = p.y - tm.floor(p.y)
        fz = p.z - tm.floor(p.z)

        ux = self.fade(fx)
        uy = self.fade(fy)
        uz = self.fade(fz)

        n000 = self.grad3(ix,     iy,     iz,     fx,       fy,       fz)
        n100 = self.grad3(ix + 1, iy,     iz,     fx - 1.0, fy,       fz)
        n010 = self.grad3(ix,     iy + 1, iz,     fx,       fy - 1.0, fz)
        n110 = self.grad3(ix + 1, iy + 1, iz,     fx - 1.0, fy - 1.0, fz)
        n001 = self.grad3(ix,     iy,     iz + 1, fx,       fy,       fz - 1.0)
        n101 = self.grad3(ix + 1, iy,     iz + 1, fx - 1.0, fy,       fz - 1.0)
        n011 = self.grad3(ix,     iy + 1, iz + 1, fx,       fy - 1.0, fz - 1.0)
        n111 = self.grad3(ix + 1, iy + 1, iz + 1, fx - 1.0, fy - 1.0, fz - 1.0)

        nx00 = n000 + ux * (n100 - n000)
        nx10 = n010 + ux * (n110 - n010)
        nx01 = n001 + ux * (n101 - n001)
        nx11 = n011 + ux * (n111 - n011)
        nxy0 = nx00 + uy * (nx10 - nx00)
        nxy1 = nx01 + uy * (nx11 - nx01)
        return nxy0 + uz * (nxy1 - nxy0)

    @ti.func
    def fbm3(self, p: tm.vec3) -> float:
        total = 0.0
        amp = 0.5
        freq = 1.0
        ti.loop_config(serialize=True)
        for _ in range(4):
            total += amp * self.perlin3(p * freq)
            freq *= 2.0
            amp *= 0.5
        return total

    @ti.func
    def eval_albedo(self, mat: Material, intersect: Intersection) -> tm.vec3:
        kd = mat.diffuse
        if mat.texture_id != -1:
            kd *= self.getTextureColour(mat.texture_id, intersect.texture_coords.x, intersect.texture_coords.y)
        if mat.noise_type > 0:
            p = intersect.position * mat.noise_scale
            t = 0.0
            if mat.noise_type == 1:
                t = ti.min(ti.max(0.5 + 0.5 * self.fbm3(p), 0.0), 1.0)
            elif mat.noise_type == 2:
                t = 0.5 + 0.5 * tm.sin(p.x * 3.0 + 5.0 * self.fbm3(p))
            else:
                ring = tm.length(tm.vec2(p.x, p.z)) * 4.0 + 1.5 * self.fbm3(p)
                t = ring - tm.floor(ring)
            kd = kd * (1.0 - t) + mat.noise_colour * t
        return kd

    @ti.func
    def perturb_normal(self, mat: Material, intersect: Intersection) -> tm.vec3:
        n = tm.normalize(intersect.normal)
        p = intersect.position * mat.noise_scale
        eps = 0.02
        n0 = self.fbm3(p)
        grad = tm.vec3(
            (self.fbm3(p + tm.vec3(eps, 0.0, 0.0)) - n0) / eps,
            (self.fbm3(p + tm.vec3(0.0, eps, 0.0)) - n0) / eps,
            (self.fbm3(p + tm.vec3(0.0, 0.0, eps)) - n0) / eps,
        )
        grad_tan = grad - tm.dot(grad, n) * n
        return tm.normalize(n - mat.bump_strength * grad_tan)
    