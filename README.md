Jiaqi Yang 261120183

Do you wish you use your late penalty waiver for this submission?

- No

Did you discuss the assignment with other students, the TAs, or the prof?  If yes, write a sentence to say who you talked to and what discussion was helpful.  If no, leave as "No discussion".

- No discussion

If you used any LLM tools, give a short description of how you used them.  If you did not use any LLM tools, leave as "No LLM tools used".

- I used LLM tools to understand the course content and to help me debug some issues. Mostly as a pair programmer to help me vocalize my thoughts. I also used LLM to help me understand the repository.

Explain decisions you made in writing the code.

I replaced recursive ray tracing with an iterative 8-bounce loop in trace_ray because Taichi @ti.func does not support recursion. Otherwise I implemented the required features based on what we learned in class. Below are the implementation for the extra topics. 

Additional Features:
1. Mirror / Fresnel Reflection and Refraction
   - Added reflectivity, fresnel (Schlick Fresnel on opaque materials), transmission, and ior to Material, with total internal reflection and entry-only tinting.
   - Test scene: scenes/ReflectionRefraction.json and adventure/ReflectionRefraction.png

2. Single AABB Mesh Culling 
   - Precomputes local-space (bbox_min, bbox_max) per mesh and runs a slab test in intersectMesh before iterating over triangles.
   - Test scenes: scenes/BigMeshAABB.json and adventure/BigMeshAABB.png, scenes/BunnyMesh.json and out/BunnyMesh.png

3. Depth of Field Blur 
   - Added aperture and focal_distance (defaults to distance to lookAt) in Camera.create_ray, sampling origins uniformly on a lens disk aimed at the focal plane.
   - Test scene: scenes/DOF.json and adventure/DOF.png

4. Simple Motion Blur 
   - Added motion_blur and per-object/node velocity vectors on spheres, boxes, and meshes, shifting rays by -velocity * ray.time across primary, bounce, and shadow rays.
   - Test scene: scenes/MotionBlur.json and adventure/MotionBlur.png

5. Environment Maps 
   - Added env_map and env_power for sphere-map lookup on ray misses using textures/env_sky.png.
   - Test scene: scenes/EnvMap.json and adventure/EnvMap.png

6. Texture-Mapped Meshes 
   - Loads per-vertex UVs with trimesh into meshes_uvs and interpolates them in intersectMesh via barycentric coordinates.
   - Test scene: scenes/TexturedMesh.json (meshes/uv_cube.obj, meshes/uv_torus.obj, textures/uv_test.png) and adventure/TexturedMesh.png

7. Perlin Noise and Bump Maps 
   - Added noise_type ("fbm", "marble", "wood"), noise_scale, noise_colour, and bump_strength using 3D gradient noise (4-octave fBm) and finite-difference normal perturbation.
   - Test scene: scenes/PerlinNoise.json and adventure/PerlinNoise.png

8. Path Tracing and Emission Materials 
   - Added path_tracing mode and emission materials with cosine-weighted hemisphere sampling and Russian roulette termination starting at depth 3.
   - Test scene: scenes/PathTracingCornell.json and adventure/PathTracingCornell.png

9. Area Lights for Soft Shadows
   - Added area light type defined by center position and span vectors u, v (or size), sampling random target points across the rectangle per pass to produce soft shadows.
   - Test scene: scenes/AreaLights.json and adventure/AreaLights.png

There is a showcase scene and image that combine a bunch of stuff together.