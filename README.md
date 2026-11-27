YOUR NAME and STUDENT NUMBER

Do you wish you use your late penalty waiver for this submission?

- No

Did you discuss the assignment with other students, the TAs, or the prof?  If yes, write a sentence to say who you talked to and what discussion was helpful.  If no, leave as "No discussion".

- No discussion

If you used any LLM tools, give a short description of how you used them.  If you did not use any LLM tools, leave as "No LLM tools used".

- I used LLM tools to understand the course content and to help me debug some issues. Mostly as a pair programmer to help me vocalize my thoughts. I also used LLM to help me understand the repository.

Explain decisions you made in writing the code.

- Kept bounce tracing inside a single iterative `for` loop with one `intersect_scene` and one `compute_shading` call site (avoiding Taichi recursion limits and `@ti.func` inlining bloat). Disabled `debug` bounds checking and `advanced_optimization` in `main.py` and warmed up the first render pass before opening `ti.GUI` so SPIR-V compilation stays ~5–7s without freezing the window. Used stochastic sampling per AA pass for Fresnel reflection/refraction, thin-lens DOF, linear motion blur, and cosine-weighted path tracing, and pure integer-hash 3D Perlin noise to avoid lookup-table overhead on GPU.

## Additional Features (Section 9)

1. **Mirror / Fresnel Reflection & Refraction (`0.5 + 0.5 = 1.0`)**
   - Materials support `reflectivity`, `fresnel` (Schlick Fresnel on opaque surfaces), `transmission`, and `ior` (Schlick Fresnel with total internal reflection, entry-only tinting, and stochastic reflection/refraction sampling).
   - Test scene: `scenes/ReflectionRefraction.json` -> `out/ReflectionRefraction.png`
2. **Single AABB Mesh Culling (`0.5`)**
   - Precomputes local-space `(bbox_min, bbox_max)` per mesh and performs a slab test in `intersectMesh` before scanning triangles. On `scenes/BigMeshAABB.json` (14,400-triangle torus, 8 passes at `-ti vulkan -f 0.5` post-compile), render time dropped from `0.984s` to `0.183s` (**5.38x speedup**).
   - Test scenes: `scenes/BigMeshAABB.json` -> `out/BigMeshAABB.png`, `scenes/BunnyMesh.json` -> `out/BunnyMesh.png`
3. **Depth of Field Blur (`1.0`)**
   - Camera supports `aperture` and `focal_distance` (defaults to `lookAt` distance), jittering ray origins uniformly over a thin-lens disk aimed at the flat focal plane.
   - Test scene: `scenes/DOF.json` -> `out/DOF.png`
4. **Simple Motion Blur (`0.5`)**
   - Supports `motion_blur: true` and per-object `velocity` vectors on `sphere`, `box`, and `mesh` primitives, shifting rays in world space by `-velocity * ray.time` (also propagated to shadow and bounce rays).
   - Test scene: `scenes/MotionBlur.json` -> `out/MotionBlur.png`
5. **Environment Maps (`1.0`)**
   - Supports equirectangular `env_map` textures and `env_power` scaling with bilinear filtering on ray misses (`textures/env_sky.png`).
   - Test scene: `scenes/EnvMap.json` -> `out/EnvMap.png`
6. **Texture-Mapped Meshes (`1.0`)**
   - Loads per-vertex UVs via `trimesh` into `meshes_uvs` and interpolates them across triangles using barycentric weights derived from the edge cross products in `intersectMesh`.
   - Test scene: `scenes/TexturedMesh.json` (`meshes/uv_cube.obj`, `meshes/uv_torus.obj`, `textures/uv_test.png`) -> `out/TexturedMesh.png`
7. **Perlin Noise & Bump Mapping (`1.0`)**
   - Materials support `noise_type` (`"fbm"`, `"marble"`, `"wood"`), `noise_scale`, `noise_colour`, and `bump_strength` using 3D bit-hashed Perlin / 4-octave fBm noise and tangent-projected finite-difference normal perturbation.
   - Test scene: `scenes/PerlinNoise.json` -> `out/PerlinNoise.png`
8. **Path Tracing + Emission Materials (`2.0`)**
   - Supports `path_tracing: true` and material `emission` with cosine-weighted hemisphere sampling and Russian Roulette path termination (depth >= 3).
   - Test scene: `scenes/PathTracingCornell.json` -> `out/PathTracingCornell.png`