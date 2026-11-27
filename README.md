YOUR NAME and STUDENT NUMBER

Do you wish you use your late penalty waiver for this submission?

- No

Did you discuss the assignment with other students, the TAs, or the prof?  If yes, write a sentence to say who you talked to and what discussion was helpful.  If no, leave as "No discussion".

- No discussion

If you used any LLM tools, give a short description of how you used them.  If you did not use any LLM tools, leave as "No LLM tools used".

- I used LLM tools to understand the course content and to help me debug some issues. Mostly as a pair programmer to help me vocalize my thoughts. I also used LLM to help me understand the repository.

Explain decisions you made in writing the code.

- Replaced recursive ray tracing with an iterative 8-bounce loop in `trace_ray` because Taichi `@ti.func` does not support recursion, keeping `intersect_scene` and `compute_shading` to single call sites so kernel compilation stays fast.
- Turned off `debug` and `advanced_optimization` in `main.py` and ran the first sample pass before opening `ti.GUI` to prevent window freezes during compilation.
- Used per-sample stochastic selection (Russian roulette / Monte Carlo) for Fresnel reflection vs. refraction, thin-lens DOF, linear motion blur, and cosine-weighted path tracing, plus bit-hashed 3D Perlin noise without extra lookup tables.

Additional Features (Section 9)

1. Mirror / Fresnel Reflection and Refraction (0.5 + 0.5 = 1.0 mark)
   - Added `reflectivity`, `fresnel` (Schlick Fresnel on opaque materials), `transmission`, and `ior` to `Material`, with total internal reflection and entry-only tinting.
   - Test scene: `scenes/ReflectionRefraction.json` -> `out/ReflectionRefraction.png`

2. Single AABB Mesh Culling (0.5 marks)
   - Precomputes local-space `(bbox_min, bbox_max)` per mesh and runs a slab test in `intersectMesh` before iterating over triangles.
   - On `scenes/BigMeshAABB.json` (14,400 triangles, 8 passes on Vulkan at 0.5x scale after compilation), render time dropped from 0.984s to 0.183s (5.38x speedup).
   - Test scenes: `scenes/BigMeshAABB.json` -> `out/BigMeshAABB.png`, `scenes/BunnyMesh.json` -> `out/BunnyMesh.png`

3. Depth of Field Blur (1.0 mark)
   - Added `aperture` and `focal_distance` (defaults to distance to `lookAt`) in `Camera.create_ray`, sampling origins uniformly on a lens disk aimed at the focal plane.
   - Test scene: `scenes/DOF.json` -> `out/DOF.png`

4. Simple Motion Blur (0.5 marks)
   - Added `motion_blur` and per-object/node `velocity` vectors on spheres, boxes, and meshes, shifting rays by `-velocity * ray.time` across primary, bounce, and shadow rays.
   - Test scene: `scenes/MotionBlur.json` -> `out/MotionBlur.png`

5. Environment Maps (1.0 mark)
   - Added `env_map` and `env_power` for bilinear equirectangular sphere-map lookup on ray misses using `textures/env_sky.png`.
   - Test scene: `scenes/EnvMap.json` -> `out/EnvMap.png`

6. Texture-Mapped Meshes (1.0 mark)
   - Loads per-vertex UVs with `trimesh` into `meshes_uvs` and interpolates them in `intersectMesh` via barycentric coordinates.
   - Test scene: `scenes/TexturedMesh.json` (`meshes/uv_cube.obj`, `meshes/uv_torus.obj`, `textures/uv_test.png`) -> `out/TexturedMesh.png`

7. Perlin Noise and Bump Maps (1.0 mark)
   - Added `noise_type` (`"fbm"`, `"marble"`, `"wood"`), `noise_scale`, `noise_colour`, and `bump_strength` using 3D gradient noise (4-octave fBm) and finite-difference normal perturbation.
   - Test scene: `scenes/PerlinNoise.json` -> `out/PerlinNoise.png`

8. Path Tracing and Emission Materials (2.0 marks)
   - Added `path_tracing` mode and `emission` materials with cosine-weighted hemisphere sampling and Russian roulette termination starting at depth 3.
   - Test scene: `scenes/PathTracingCornell.json` -> `out/PathTracingCornell.png`

9. Area Lights for Soft Shadows (1.0 mark)
   - Added `area` light type defined by center `position` and span vectors `u`, `v` (or `size`), sampling random target points across the rectangle per pass to produce soft shadows.
   - Test scene: `scenes/AreaLights.json` -> `out/AreaLights.png`