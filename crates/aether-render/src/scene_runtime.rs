//! Render-side scene bridge converting [`aether_scene::world_doc::UnifiedScene`]
//! and [`crate::terrain::TerrainSystem`] heightfields into [`RenderSceneSnapshot`].
//!
//! Lives in `aether-render` (with no audio, physics, or navigation dependencies)
//! so embedded game clients can load `.aether` scenes, resolve procedural
//! primitives (`primitive:cylinder`, `primitive:capsule`, `primitive:cube`, ...)
//! and `heightmap:<name>` terrain meshes, and mutate per-frame entity transforms
//! without rebuilding static geometry.

use std::collections::{BTreeMap, HashMap};

use aether_scene::world_doc::{LightKind, UnifiedScene};
use glam::{Mat4, Vec3};

use crate::terrain::TerrainSystem;
use crate::{
    Light, MaterialExtras, PointLight, RenderCameraDef, RenderEntityDesc, RenderEntityId,
    RenderMaterialDesc, RenderMaterialHandle, RenderMeshAsset, RenderMeshHandle,
    RenderSceneSnapshot, RenderWaterVolumeDesc, RenderWeatherDesc, Vertex, VolumetricCloudsConfig,
};

/// Indexed triangle geometry tuple `(vertices, indices, texcoords, tangents)`.
pub type PrimitiveMeshTuple = (Vec<Vertex>, Vec<u32>, Vec<[f32; 2]>, Vec<[f32; 4]>);

/// Built-in procedural primitive asset keys supported by [`build_primitive_mesh`].
pub const BUILTIN_PRIMITIVES: &[&str] = &[
    "primitive:cube",
    "primitive:orb",
    "primitive:sphere",
    "primitive:cylinder",
    "primitive:capsule",
    "primitive:monolith",
    "primitive:crystal",
    "primitive:tower",
    "primitive:spire",
    "primitive:plane",
];

/// Build indexed triangle geometry for a procedural primitive key.
///
/// Supports `primitive:cube`, `primitive:orb`, `primitive:sphere`,
/// `primitive:cylinder`, `primitive:capsule`, `primitive:monolith`,
/// `primitive:crystal`, `primitive:tower`, `primitive:spire`, and
/// `primitive:plane`. Unknown keys fall back to a unit cube.
pub fn build_primitive_mesh(kind: &str) -> PrimitiveMeshTuple {
    match kind {
        "primitive:orb" | "primitive:sphere" => build_uv_sphere(20, 14, 0.5),
        "primitive:cylinder" => build_cylinder(24, 0.5, 0.5),
        "primitive:capsule" => build_capsule(20, 6, 0.35, 0.35),
        "primitive:crystal" => build_scaled_box([0.36, 0.72, 0.36]),
        "primitive:monolith" => build_scaled_box([0.45, 1.0, 0.25]),
        "primitive:tower" => build_scaled_box([0.65, 1.4, 0.65]),
        "primitive:spire" => build_scaled_box([0.42, 1.6, 0.42]),
        "primitive:plane" => build_scaled_box([1.0, 0.04, 1.0]),
        _ => build_scaled_box([0.5, 0.5, 0.5]),
    }
}

/// Build an indexed triangle mesh from a [`TerrainSystem`] heightfield.
///
/// The grid spans `[-world_size/2, +world_size/2]` on both X and Z, with Y taken
/// directly from `terrain.heights[iz * width + ix]`. Normals are computed via
/// central differences and triangles are wound counter-clockwise facing `+Y`.
pub fn build_terrain_mesh(terrain: &TerrainSystem) -> PrimitiveMeshTuple {
    let w = terrain.width.max(2) as usize;
    let d = terrain.depth.max(2) as usize;
    let half = terrain.world_size * 0.5;
    let dx = terrain.world_size / (w - 1) as f32;
    let dz = terrain.world_size / (d - 1) as f32;

    let sample_h = |ix: usize, iz: usize| -> f32 {
        terrain
            .heights
            .get(iz * w + ix)
            .copied()
            .filter(|v| v.is_finite())
            .unwrap_or(0.0)
    };

    let vert_count = w * d;
    let mut vertices = Vec::with_capacity(vert_count);
    let mut uvs = Vec::with_capacity(vert_count);
    let mut tangents = Vec::with_capacity(vert_count);

    for iz in 0..d {
        let vz = iz as f32 / (d - 1) as f32;
        let z = -half + vz * terrain.world_size;
        let iz0 = iz.saturating_sub(1);
        let iz1 = (iz + 1).min(d - 1);
        let span_z = ((iz1 - iz0) as f32 * dz).max(1e-4);

        for ix in 0..w {
            let vx = ix as f32 / (w - 1) as f32;
            let x = -half + vx * terrain.world_size;
            let y = sample_h(ix, iz);

            let ix0 = ix.saturating_sub(1);
            let ix1 = (ix + 1).min(w - 1);
            let span_x = ((ix1 - ix0) as f32 * dx).max(1e-4);

            let dh_dx = (sample_h(ix1, iz) - sample_h(ix0, iz)) / span_x;
            let dh_dz = (sample_h(ix, iz1) - sample_h(ix, iz0)) / span_z;
            let normal = Vec3::new(-dh_dx, 1.0, -dh_dz).normalize_or_zero();
            let normal = if normal.length_squared() < 1e-6 {
                Vec3::Y
            } else {
                normal
            };

            vertices.push(Vertex {
                position: [x, y, z],
                normal: normal.to_array(),
            });
            uvs.push([vx, vz]);
            tangents.push([1.0, 0.0, 0.0, 1.0]);
        }
    }

    let quad_count = (w - 1) * (d - 1);
    let mut indices = Vec::with_capacity(quad_count * 6);
    for iz in 0..(d - 1) {
        for ix in 0..(w - 1) {
            let a = (iz * w + ix) as u32;
            let b = ((iz + 1) * w + ix) as u32;
            let c = a + 1;
            let d_idx = b + 1;
            // CCW upward-facing (+Y normal) for +X right, +Z south.
            indices.extend_from_slice(&[a, b, c, c, b, d_idx]);
        }
    }

    (vertices, indices, uvs, tangents)
}

/// Render-side bridge owning a [`RenderSceneSnapshot`] compiled from a
/// [`UnifiedScene`] plus optional heightmaps and dynamic entities.
#[derive(Clone, Debug)]
pub struct SceneBridge {
    snapshot: RenderSceneSnapshot,
    mesh_handles: BTreeMap<String, RenderMeshHandle>,
    entity_slots: HashMap<RenderEntityId, usize>,
    entity_ids_by_name: BTreeMap<String, RenderEntityId>,
    entity_names: HashMap<RenderEntityId, String>,
    next_mesh_id: u32,
    next_material_id: u32,
    next_entity_id: RenderEntityId,
    entity_generation: u64,
}

impl SceneBridge {
    /// Build a render bridge from a [`UnifiedScene`] using built-in procedural
    /// primitives. Call [`Self::register_heightmap`] afterwards if the scene
    /// references `heightmap:<name>` meshes, or use
    /// [`Self::from_unified_scene_with_heightmaps`].
    pub fn from_unified_scene(scene: &UnifiedScene) -> Self {
        Self::from_unified_scene_with_heightmaps(scene, &[])
    }

    /// Build a render bridge from a [`UnifiedScene`] with pre-registered named
    /// heightmaps (each entry is `(name, &TerrainSystem)`). Both `name` and
    /// `heightmap:<name>` are registered so `MeshRef` entries resolve directly.
    pub fn from_unified_scene_with_heightmaps(
        scene: &UnifiedScene,
        heightmaps: &[(&str, &TerrainSystem)],
    ) -> Self {
        let mut owned_scene = scene.clone();
        owned_scene.propagate_transforms();

        let mut mesh_handles = BTreeMap::new();
        let mut all_meshes: BTreeMap<String, RenderMeshAsset> = BTreeMap::new();
        let mut next_mesh_id = 1u32;

        for &kind in BUILTIN_PRIMITIVES {
            let handle = RenderMeshHandle(next_mesh_id);
            next_mesh_id += 1;
            let (vertices, indices, texcoords, tangents) = build_primitive_mesh(kind);
            mesh_handles.insert(kind.to_string(), handle);
            all_meshes.insert(
                kind.to_string(),
                RenderMeshAsset {
                    handle,
                    vertices,
                    indices,
                    texcoords,
                    tangents,
                    emission: [0.0; 3],
                    generation: 1,
                },
            );
        }

        for &(name, terrain) in heightmaps {
            let key = normalize_heightmap_key(name);
            let handle = RenderMeshHandle(next_mesh_id);
            next_mesh_id += 1;
            let (vertices, indices, texcoords, tangents) = build_terrain_mesh(terrain);
            mesh_handles.insert(key.clone(), handle);
            if name != key {
                mesh_handles.insert(name.to_string(), handle);
            }
            all_meshes.insert(
                key,
                RenderMeshAsset {
                    handle,
                    vertices,
                    indices,
                    texcoords,
                    tangents,
                    emission: [0.0; 3],
                    generation: 1,
                },
            );
        }

        let mut dir_light: Option<Light> = None;
        let mut point_lights: Vec<PointLight> = Vec::new();
        let mut water_volumes: Vec<RenderWaterVolumeDesc> = Vec::new();
        let mut max_entity_id: RenderEntityId = 0;

        for ent in owned_scene.entities.values() {
            max_entity_id = max_entity_id.max(ent.id.0);
            let world_pos = [
                ent.world_matrix[3][0],
                ent.world_matrix[3][1],
                ent.world_matrix[3][2],
            ];
            let world_fwd = {
                let m = Mat4::from_cols_array_2d(&ent.world_matrix);
                let (_, rot, _) = m.to_scale_rotation_translation();
                (rot * Vec3::NEG_Z).normalize_or_zero().to_array()
            };

            if let Some(l) = &ent.light {
                match l.kind {
                    LightKind::Directional => {
                        let toward = (-Vec3::from_array(world_fwd)).normalize_or_zero().to_array();
                        dir_light = Some(Light {
                            direction: toward,
                            color: l.color,
                            intensity: l.intensity,
                        });
                    }
                    LightKind::Point | LightKind::Area => {
                        point_lights.push(PointLight::point(
                            world_pos,
                            l.color,
                            l.intensity,
                            l.radius,
                            l.cast_shadows,
                        ));
                    }
                    LightKind::Spot => {
                        point_lights.push(PointLight::spot(
                            world_pos,
                            world_fwd,
                            l.outer_cone_deg,
                            l.color,
                            l.intensity,
                            l.radius,
                            l.cast_shadows,
                        ));
                    }
                }
            }

            if let Some(wv) = &ent.water_volume {
                water_volumes.push(RenderWaterVolumeDesc {
                    entity_id: ent.id.0,
                    bounds_min: [
                        world_pos[0] - wv.half_extents[0],
                        world_pos[1] - wv.half_extents[1],
                        world_pos[2] - wv.half_extents[2],
                    ],
                    bounds_max: [
                        world_pos[0] + wv.half_extents[0],
                        world_pos[1] + wv.half_extents[1],
                        world_pos[2] + wv.half_extents[2],
                    ],
                    wave_scale: wv.wave_scale,
                    wave_speed: wv.wave_speed,
                    absorption: wv.absorption,
                    ior: wv.ior,
                    color_tint: [0.16, 0.45, 0.58],
                });
            }
        }

        let mut materials = Vec::with_capacity(owned_scene.materials.len() + 1);
        let mut next_material_id = 1u32;
        materials.push(RenderMaterialDesc {
            handle: RenderMaterialHandle(0),
            generation: 1,
            ..Default::default()
        });
        for mat in owned_scene.materials.values() {
            let mid = mat.id.0 as u32;
            next_material_id = next_material_id.max(mid.saturating_add(1));
            let ior = if (mat.ior - 1.5).abs() < 1e-4
                && mat.water_strength == 0.0
                && mat.clearcoat == 0.0
            {
                0.0
            } else {
                mat.ior
            };
            materials.push(RenderMaterialDesc {
                handle: RenderMaterialHandle(mid),
                base_color_factor: mat.base_color,
                emissive_factor: mat.emissive,
                metallic: mat.metallic,
                roughness: mat.roughness,
                normal_scale: if mat.detail_bump > 0.0 {
                    mat.detail_bump
                } else {
                    1.0
                },
                alpha_cutoff: mat.alpha_cutoff,
                double_sided: mat.double_sided,
                alpha_blend: mat.alpha_blend,
                base_color_tex: None,
                metallic_roughness_tex: None,
                emissive_tex: None,
                normal_tex: None,
                extras: MaterialExtras {
                    sss_color: mat.sss_color,
                    sss_strength: mat.sss_strength,
                    sss_wrap: mat.sss_wrap,
                    clearcoat: mat.clearcoat,
                    clearcoat_roughness: mat.clearcoat_roughness,
                    ior,
                    hair_strength: mat.hair_strength,
                    hair_primary_shift: mat.hair_primary_shift,
                    hair_secondary_shift: mat.hair_secondary_shift,
                    hair_scatter: mat.hair_scatter,
                    water_strength: mat.water_strength,
                    water_wave_scale: mat.water_wave_scale,
                    water_wave_speed: mat.water_wave_speed,
                    water_absorption: mat.water_absorption,
                    sheen_strength: mat.sheen_strength,
                    detail_bump: mat.detail_bump,
                },
                generation: 1,
            });
        }

        let fallback_cube = *mesh_handles
            .get("primitive:cube")
            .expect("primitive:cube is always registered");
        let mut entities = Vec::new();
        let mut entity_slots = HashMap::new();
        let mut entity_ids_by_name = BTreeMap::new();
        let mut entity_names = HashMap::new();

        for ent in owned_scene.entities.values() {
            if ent.water_volume.is_some() {
                continue;
            }
            let Some(mref) = &ent.mesh else {
                continue;
            };
            let mesh_handle = mesh_handles
                .get(&mref.asset_path)
                .copied()
                .unwrap_or(fallback_cube);
            let mat_handle = ent
                .material
                .map(|id| RenderMaterialHandle(id.0 as u32))
                .unwrap_or(RenderMaterialHandle(0));

            let slot = entities.len();
            entities.push(RenderEntityDesc {
                id: ent.id.0,
                transform: ent.world_matrix,
                prev_transform: None,
                mesh: mesh_handle,
                material: mat_handle,
                visible: ent.visible,
                cast_shadows: mref.cast_shadows,
                generation: 1,
            });
            entity_slots.insert(ent.id.0, slot);
            entity_ids_by_name.insert(ent.name.clone(), ent.id.0);
            entity_names.insert(ent.id.0, ent.name.clone());
        }

        let meshes: Vec<RenderMeshAsset> = all_meshes.into_values().collect();
        let camera = resolve_initial_camera(&owned_scene);
        let ws = &owned_scene.weather;
        let snapshot = RenderSceneSnapshot {
            scene_generation: 1,
            camera: Some(camera),
            directional_light: dir_light,
            point_lights,
            dynamic_lights: Vec::new(),
            meshes,
            textures: Vec::new(),
            materials,
            entities,
            weather: Some(RenderWeatherDesc {
                time_s: 0.0,
                wetness: ws.surface_wetness,
                snow_coverage: ws.snow_coverage,
                wind_strength: ws.wind_speed,
                fog_density: ws.fog_density,
                fog_height_falloff: ws.fog_height_falloff,
                fog_color: ws.fog_color,
                bloom_intensity: 0.22,
                godray_strength: 0.15,
                clouds: VolumetricCloudsConfig {
                    coverage: ws.cloud_coverage,
                    density: ws.cloud_density,
                    ..VolumetricCloudsConfig::default()
                },
            }),
            decals: Vec::new(),
            fog_volumes: Vec::new(),
            water_volumes,
        };

        Self {
            snapshot,
            mesh_handles,
            entity_slots,
            entity_ids_by_name,
            entity_names,
            next_mesh_id,
            next_material_id,
            next_entity_id: max_entity_id.saturating_add(1).max(1),
            entity_generation: 1,
        }
    }

    /// Create an empty render bridge with built-in procedural primitives registered.
    pub fn empty() -> Self {
        let scene = UnifiedScene::new("EmptyScene");
        Self::from_unified_scene(&scene)
    }

    /// Register a heightmap mesh under `heightmap:<name>` (and raw `name`) and
    /// return its [`RenderMeshHandle`].
    pub fn register_heightmap(&mut self, name: &str, terrain: &TerrainSystem) -> RenderMeshHandle {
        let key = normalize_heightmap_key(name);
        let (vertices, indices, texcoords, tangents) = build_terrain_mesh(terrain);
        let handle = self.register_mesh(key.clone(), vertices, indices, texcoords, tangents);
        if name != key {
            self.mesh_handles.insert(name.to_string(), handle);
        }
        handle
    }

    /// Register a custom indexed mesh asset and return its [`RenderMeshHandle`].
    pub fn register_mesh(
        &mut self,
        key: impl Into<String>,
        vertices: Vec<Vertex>,
        indices: Vec<u32>,
        texcoords: Vec<[f32; 2]>,
        tangents: Vec<[f32; 4]>,
    ) -> RenderMeshHandle {
        let key = key.into();
        if let Some(&existing) = self.mesh_handles.get(&key) {
            if let Some(asset) = self.snapshot.meshes.iter_mut().find(|m| m.handle == existing) {
                asset.vertices = vertices;
                asset.indices = indices;
                asset.texcoords = texcoords;
                asset.tangents = tangents;
                asset.generation = asset.generation.saturating_add(1);
                self.snapshot.scene_generation = self.snapshot.scene_generation.saturating_add(1);
                return existing;
            }
        }
        let handle = RenderMeshHandle(self.next_mesh_id);
        self.next_mesh_id += 1;
        self.mesh_handles.insert(key, handle);
        self.snapshot.meshes.push(RenderMeshAsset {
            handle,
            vertices,
            indices,
            texcoords,
            tangents,
            emission: [0.0; 3],
            generation: 1,
        });
        self.snapshot.scene_generation = self.snapshot.scene_generation.saturating_add(1);
        handle
    }

    /// Look up the [`RenderMeshHandle`] registered for `key`.
    pub fn mesh_handle(&self, key: &str) -> Option<RenderMeshHandle> {
        self.mesh_handles.get(key).copied()
    }

    /// Register a new material descriptor and return its assigned [`RenderMaterialHandle`].
    pub fn register_material(&mut self, mut desc: RenderMaterialDesc) -> RenderMaterialHandle {
        let handle = if desc.handle.0 != 0
            && !self.snapshot.materials.iter().any(|m| m.handle == desc.handle)
        {
            self.next_material_id = self.next_material_id.max(desc.handle.0.saturating_add(1));
            desc.handle
        } else {
            let h = RenderMaterialHandle(self.next_material_id);
            self.next_material_id += 1;
            h
        };
        desc.handle = handle;
        if desc.generation == 0 {
            desc.generation = 1;
        }
        self.snapshot.materials.push(desc);
        self.snapshot.scene_generation = self.snapshot.scene_generation.saturating_add(1);
        handle
    }

    /// Update an existing material's base color and emissive factor in place.
    pub fn set_material_color(
        &mut self,
        handle: RenderMaterialHandle,
        base_color: [f32; 4],
        emissive: [f32; 3],
    ) -> bool {
        let Some(mat) = self.snapshot.materials.iter_mut().find(|m| m.handle == handle) else {
            return false;
        };
        mat.base_color_factor = base_color;
        mat.emissive_factor = emissive;
        mat.generation = mat.generation.saturating_add(1);
        self.snapshot.scene_generation = self.snapshot.scene_generation.saturating_add(1);
        true
    }

    /// Spawn a new entity into the snapshot and return its [`RenderEntityId`].
    pub fn spawn_entity(
        &mut self,
        name: impl Into<String>,
        mesh: RenderMeshHandle,
        material: RenderMaterialHandle,
        transform: [[f32; 4]; 4],
        visible: bool,
        cast_shadows: bool,
    ) -> RenderEntityId {
        let id = self.next_entity_id;
        self.next_entity_id = self.next_entity_id.saturating_add(1);
        let name = name.into();
        let slot = self.snapshot.entities.len();
        self.entity_generation = self.entity_generation.saturating_add(1);
        self.snapshot.entities.push(RenderEntityDesc {
            id,
            transform,
            prev_transform: None,
            mesh,
            material,
            visible,
            cast_shadows,
            generation: self.entity_generation,
        });
        self.entity_slots.insert(id, slot);
        if !name.is_empty() {
            self.entity_ids_by_name.insert(name.clone(), id);
            self.entity_names.insert(id, name);
        }
        self.snapshot.scene_generation = self.snapshot.scene_generation.saturating_add(1);
        id
    }

    /// Look up an entity ID by its scene name.
    pub fn entity_id_by_name(&self, name: &str) -> Option<RenderEntityId> {
        self.entity_ids_by_name.get(name).copied()
    }

    /// Look up an entity's name by its ID.
    pub fn entity_name(&self, id: RenderEntityId) -> Option<&str> {
        self.entity_names.get(&id).map(String::as_str)
    }

    /// Update an entity's world transform and visibility in place without
    /// reallocating or cloning static meshes/textures.
    pub fn set_entity_transform(
        &mut self,
        id: RenderEntityId,
        transform: [[f32; 4]; 4],
        visible: bool,
    ) -> bool {
        let Some(&slot) = self.entity_slots.get(&id) else {
            return false;
        };
        let Some(ent) = self.snapshot.entities.get_mut(slot) else {
            return false;
        };
        ent.prev_transform = Some(ent.transform);
        ent.transform = transform;
        ent.visible = visible;
        self.entity_generation = self.entity_generation.saturating_add(1);
        ent.generation = self.entity_generation;
        self.snapshot.scene_generation = self.snapshot.scene_generation.saturating_add(1);
        true
    }

    /// Update only an entity's visibility flag in place.
    pub fn set_entity_visible(&mut self, id: RenderEntityId, visible: bool) -> bool {
        let Some(&slot) = self.entity_slots.get(&id) else {
            return false;
        };
        let Some(ent) = self.snapshot.entities.get_mut(slot) else {
            return false;
        };
        if ent.visible == visible {
            return true;
        }
        ent.visible = visible;
        self.entity_generation = self.entity_generation.saturating_add(1);
        ent.generation = self.entity_generation;
        self.snapshot.scene_generation = self.snapshot.scene_generation.saturating_add(1);
        true
    }

    /// Update an entity's mesh handle in place (e.g. rebinding an entity to a
    /// newly registered heightmap).
    pub fn set_entity_mesh(&mut self, id: RenderEntityId, mesh: RenderMeshHandle) -> bool {
        let Some(&slot) = self.entity_slots.get(&id) else {
            return false;
        };
        let Some(ent) = self.snapshot.entities.get_mut(slot) else {
            return false;
        };
        ent.mesh = mesh;
        self.entity_generation = self.entity_generation.saturating_add(1);
        ent.generation = self.entity_generation;
        self.snapshot.scene_generation = self.snapshot.scene_generation.saturating_add(1);
        true
    }

    /// Update the active camera on the snapshot.
    pub fn set_camera(&mut self, camera: RenderCameraDef) {
        self.snapshot.camera = Some(camera);
    }

    /// Update the directional light on the snapshot.
    pub fn set_directional_light(&mut self, light: Light) {
        self.snapshot.directional_light = Some(light);
    }

    /// Replace point lights on the snapshot (reusing allocation when possible).
    pub fn set_point_lights(&mut self, lights: &[PointLight]) {
        self.snapshot.point_lights.clear();
        self.snapshot.point_lights.extend_from_slice(lights);
    }

    /// Update weather parameters on the snapshot.
    pub fn set_weather(&mut self, weather: RenderWeatherDesc) {
        self.snapshot.weather = Some(weather);
    }

    /// Borrow the underlying [`RenderSceneSnapshot`].
    pub fn snapshot(&self) -> &RenderSceneSnapshot {
        &self.snapshot
    }

    /// Mutably borrow the underlying [`RenderSceneSnapshot`].
    pub fn snapshot_mut(&mut self) -> &mut RenderSceneSnapshot {
        &mut self.snapshot
    }
}

fn normalize_heightmap_key(name: &str) -> String {
    if name.starts_with("heightmap:") {
        name.to_string()
    } else {
        format!("heightmap:{name}")
    }
}

fn resolve_initial_camera(scene: &UnifiedScene) -> RenderCameraDef {
    if let Some(cam_id) = scene.active_camera {
        if let Some(ent) = scene.entities.get(&cam_id) {
            let eye = Vec3::new(
                ent.world_matrix[3][0],
                ent.world_matrix[3][1],
                ent.world_matrix[3][2],
            );
            let m = Mat4::from_cols_array_2d(&ent.world_matrix);
            let (_, rot, _) = m.to_scale_rotation_translation();
            let fwd = (rot * Vec3::NEG_Z).normalize_or_zero();
            let fov = ent.camera.map(|c| c.fov_deg).unwrap_or(55.0);
            let znear = ent.camera.map(|c| c.znear).unwrap_or(0.1);
            let zfar = ent.camera.map(|c| c.zfar).unwrap_or(500.0);
            return RenderCameraDef {
                eye: eye.to_array(),
                target: (eye + fwd * 6.0).to_array(),
                up: [0.0, 1.0, 0.0],
                fovy_deg: fov,
                znear,
                zfar,
            };
        }
    }
    RenderCameraDef {
        eye: [0.0, 3.0, 8.5],
        target: [0.0, 0.8, 0.0],
        up: [0.0, 1.0, 0.0],
        fovy_deg: 55.0,
        znear: 0.1,
        zfar: 1000.0,
    }
}

fn build_scaled_box(he: [f32; 3]) -> PrimitiveMeshTuple {
    type BoxFaceDef = ([f32; 3], [f32; 4], [[f32; 3]; 4]);
    let [hx, hy, hz] = he;
    let faces: [BoxFaceDef; 6] = [
        (
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 1.0],
            [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]],
        ),
        (
            [0.0, 0.0, -1.0],
            [-1.0, 0.0, 0.0, 1.0],
            [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]],
        ),
        (
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 1.0],
            [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]],
        ),
        (
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
            [[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]],
        ),
        (
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 1.0],
            [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]],
        ),
        (
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0, 1.0],
            [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]],
        ),
    ];
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    let mut uvs = Vec::with_capacity(24);
    let mut tangents = Vec::with_capacity(24);
    let face_uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    for (fi, (n, t, corners)) in faces.into_iter().enumerate() {
        let base = (fi * 4) as u32;
        for (ci, pos) in corners.into_iter().enumerate() {
            vertices.push(Vertex {
                position: pos,
                normal: n,
            });
            uvs.push(face_uvs[ci]);
            tangents.push(t);
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    (vertices, indices, uvs, tangents)
}

fn build_uv_sphere(sectors: u32, stacks: u32, radius: f32) -> PrimitiveMeshTuple {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut uvs = Vec::new();
    let mut tangents = Vec::new();
    for i in 0..=stacks {
        let v = i as f32 / stacks as f32;
        let phi = v * std::f32::consts::PI;
        for j in 0..=sectors {
            let u = j as f32 / sectors as f32;
            let theta = u * std::f32::consts::TAU;
            let nx = phi.sin() * theta.cos();
            let ny = phi.cos();
            let nz = phi.sin() * theta.sin();
            vertices.push(Vertex {
                position: [nx * radius, ny * radius, nz * radius],
                normal: [nx, ny, nz],
            });
            uvs.push([u, v]);
            tangents.push([-theta.sin(), 0.0, theta.cos(), 1.0]);
        }
    }
    let stride = sectors + 1;
    for i in 0..stacks {
        for j in 0..sectors {
            let a = i * stride + j;
            let b = a + stride;
            indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
        }
    }
    (vertices, indices, uvs, tangents)
}

/// Build a Y-up cylinder centered at the origin with `radius` and `half_height`.
fn build_cylinder(segments: u32, radius: f32, half_height: f32) -> PrimitiveMeshTuple {
    let segs = segments.max(6);
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut uvs = Vec::new();
    let mut tangents = Vec::new();

    // Side wall (two rings: top and bottom).
    let side_base = vertices.len() as u32;
    for i in 0..=segs {
        let u = i as f32 / segs as f32;
        let theta = u * std::f32::consts::TAU;
        let (s, c) = theta.sin_cos();
        let nx = c;
        let nz = s;
        let tan = [-s, 0.0, c, 1.0];

        vertices.push(Vertex {
            position: [c * radius, -half_height, s * radius],
            normal: [nx, 0.0, nz],
        });
        uvs.push([u, 1.0]);
        tangents.push(tan);

        vertices.push(Vertex {
            position: [c * radius, half_height, s * radius],
            normal: [nx, 0.0, nz],
        });
        uvs.push([u, 0.0]);
        tangents.push(tan);
    }
    for i in 0..segs {
        let b0 = side_base + i * 2;
        let t0 = b0 + 1;
        let b1 = b0 + 2;
        let t1 = b0 + 3;
        indices.extend_from_slice(&[b0, t0, b1, b1, t0, t1]);
    }

    // Top cap (+Y).
    let top_center = vertices.len() as u32;
    vertices.push(Vertex {
        position: [0.0, half_height, 0.0],
        normal: [0.0, 1.0, 0.0],
    });
    uvs.push([0.5, 0.5]);
    tangents.push([1.0, 0.0, 0.0, 1.0]);
    let top_ring = vertices.len() as u32;
    for i in 0..=segs {
        let u = i as f32 / segs as f32;
        let theta = u * std::f32::consts::TAU;
        let (s, c) = theta.sin_cos();
        vertices.push(Vertex {
            position: [c * radius, half_height, s * radius],
            normal: [0.0, 1.0, 0.0],
        });
        uvs.push([0.5 + 0.5 * c, 0.5 + 0.5 * s]);
        tangents.push([1.0, 0.0, 0.0, 1.0]);
    }
    for i in 0..segs {
        indices.extend_from_slice(&[top_center, top_ring + i + 1, top_ring + i]);
    }

    // Bottom cap (-Y).
    let bot_center = vertices.len() as u32;
    vertices.push(Vertex {
        position: [0.0, -half_height, 0.0],
        normal: [0.0, -1.0, 0.0],
    });
    uvs.push([0.5, 0.5]);
    tangents.push([1.0, 0.0, 0.0, 1.0]);
    let bot_ring = vertices.len() as u32;
    for i in 0..=segs {
        let u = i as f32 / segs as f32;
        let theta = u * std::f32::consts::TAU;
        let (s, c) = theta.sin_cos();
        vertices.push(Vertex {
            position: [c * radius, -half_height, s * radius],
            normal: [0.0, -1.0, 0.0],
        });
        uvs.push([0.5 + 0.5 * c, 0.5 - 0.5 * s]);
        tangents.push([1.0, 0.0, 0.0, 1.0]);
    }
    for i in 0..segs {
        indices.extend_from_slice(&[bot_center, bot_ring + i, bot_ring + i + 1]);
    }

    (vertices, indices, uvs, tangents)
}

/// Build a Y-up capsule centered at the origin with hemispherical end caps of
/// `radius` and a cylindrical barrel spanning `[-half_height, +half_height]`.
fn build_capsule(
    sectors: u32,
    cap_rings: u32,
    radius: f32,
    half_height: f32,
) -> PrimitiveMeshTuple {
    let sectors = sectors.max(8);
    let cap_rings = cap_rings.max(3);
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut uvs = Vec::new();
    let mut tangents = Vec::new();

    // Generate latitude rings from top pole (+Y) down to bottom pole (-Y).
    // Upper hemisphere: 0..=cap_rings, then lower hemisphere: 0..=cap_rings.
    let mut ring_specs: Vec<(f32, f32, f32, f32)> = Vec::with_capacity((cap_rings * 2 + 2) as usize);
    let half_pi = std::f32::consts::FRAC_PI_2;
    let total_rings = (cap_rings * 2 + 1) as f32;

    for i in 0..=cap_rings {
        let phi = (i as f32 / cap_rings as f32) * half_pi; // 0 (pole) -> pi/2 (equator)
        let (sin_p, cos_p) = phi.sin_cos();
        let y = half_height + radius * cos_p;
        let r = radius * sin_p;
        let v = i as f32 / total_rings;
        ring_specs.push((y, r, cos_p, v));
    }
    for i in 0..=cap_rings {
        let phi = half_pi + (i as f32 / cap_rings as f32) * half_pi; // pi/2 -> pi
        let (sin_p, cos_p) = phi.sin_cos();
        let y = -half_height + radius * cos_p;
        let r = radius * sin_p;
        let v = (cap_rings + 1 + i) as f32 / total_rings;
        ring_specs.push((y, r, cos_p, v));
    }

    let stride = sectors + 1;
    for &(y, r, ny, v) in &ring_specs {
        let horiz_n = (1.0 - ny * ny).max(0.0).sqrt();
        for j in 0..=sectors {
            let u = j as f32 / sectors as f32;
            let theta = u * std::f32::consts::TAU;
            let (s, c) = theta.sin_cos();
            let nx = horiz_n * c;
            let nz = horiz_n * s;
            let n = Vec3::new(nx, ny, nz).normalize_or_zero();
            let n = if n.length_squared() < 1e-6 {
                Vec3::Y
            } else {
                n
            };
            vertices.push(Vertex {
                position: [r * c, y, r * s],
                normal: n.to_array(),
            });
            uvs.push([u, v]);
            tangents.push([-s, 0.0, c, 1.0]);
        }
    }

    let num_rings = ring_specs.len() as u32;
    for r in 0..(num_rings - 1) {
        for j in 0..sectors {
            let a = r * stride + j;
            let b = a + stride;
            indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
        }
    }

    (vertices, indices, uvs, tangents)
}

#[cfg(test)]
mod tests {
    use super::*;
    use aether_scene::world_doc::MeshRef;

    #[test]
    fn cylinder_capsule_and_cube_have_distinct_non_cube_geometry() {
        let (cube_v, cube_i, _, _) = build_primitive_mesh("primitive:cube");
        let (cyl_v, cyl_i, _, _) = build_primitive_mesh("primitive:cylinder");
        let (cap_v, cap_i, _, _) = build_primitive_mesh("primitive:capsule");

        assert_eq!(cube_v.len(), 24);
        assert_eq!(cube_i.len(), 36);
        assert!(cyl_v.len() > cube_v.len(), "cylinder must not fall back to cube");
        assert!(cyl_i.len() > cube_i.len());
        assert!(cap_v.len() > cyl_v.len(), "capsule must have smooth hemispherical caps");
        assert!(cap_i.len() > cyl_i.len());

        // Verify valid index ranges for all three.
        assert!(cyl_i.iter().all(|&idx| (idx as usize) < cyl_v.len()));
        assert!(cap_i.iter().all(|&idx| (idx as usize) < cap_v.len()));
    }

    #[test]
    fn heightmap_resolves_from_registered_terrain_system() {
        let w = 5u32;
        let d = 5u32;
        let heights: Vec<f32> = (0..(w * d))
            .map(|i| 10.0 + (i as f32) * 0.5)
            .collect();
        let terrain = TerrainSystem::from_heightfield(w, d, 40.0, 25.0, heights.clone(), None)
            .expect("valid heightfield");

        let mut scene = UnifiedScene::new("EmberholdTest");
        let ground_id = scene.spawn("ground");
        if let Some(ent) = scene.entities.get_mut(&ground_id) {
            ent.mesh = Some(MeshRef {
                asset_path: "heightmap:emberhold".to_string(),
                cast_shadows: false,
                ..MeshRef::default()
            });
        }
        let cyl_id = scene.spawn("kiln");
        if let Some(ent) = scene.entities.get_mut(&cyl_id) {
            ent.mesh = Some(MeshRef {
                asset_path: "primitive:cylinder".to_string(),
                ..MeshRef::default()
            });
        }
        let cap_id = scene.spawn("npc");
        if let Some(ent) = scene.entities.get_mut(&cap_id) {
            ent.mesh = Some(MeshRef {
                asset_path: "primitive:capsule".to_string(),
                ..MeshRef::default()
            });
        }

        let bridge =
            SceneBridge::from_unified_scene_with_heightmaps(&scene, &[("emberhold", &terrain)]);
        let hm_handle = bridge
            .mesh_handle("heightmap:emberhold")
            .expect("heightmap handle registered");
        let hm_mesh = bridge
            .snapshot()
            .meshes
            .iter()
            .find(|m| m.handle == hm_handle)
            .expect("heightmap mesh asset present");

        assert_eq!(hm_mesh.vertices.len(), (w * d) as usize);
        assert_eq!(hm_mesh.indices.len(), ((w - 1) * (d - 1) * 6) as usize);
        for (v, &expected_y) in hm_mesh.vertices.iter().zip(&heights) {
            assert!((v.position[1] - expected_y).abs() < 1e-4);
        }

        let ground_ent = bridge
            .snapshot()
            .entities
            .iter()
            .find(|e| e.id == ground_id.0)
            .expect("ground entity present");
        assert_eq!(ground_ent.mesh, hm_handle);
        assert_ne!(
            ground_ent.mesh,
            bridge.mesh_handle("primitive:cube").expect("cube")
        );

        let kiln_ent = bridge
            .snapshot()
            .entities
            .iter()
            .find(|e| e.id == cyl_id.0)
            .expect("kiln entity present");
        assert_eq!(
            kiln_ent.mesh,
            bridge.mesh_handle("primitive:cylinder").expect("cylinder")
        );

        let npc_ent = bridge
            .snapshot()
            .entities
            .iter()
            .find(|e| e.id == cap_id.0)
            .expect("npc entity present");
        assert_eq!(
            npc_ent.mesh,
            bridge.mesh_handle("primitive:capsule").expect("capsule")
        );
    }
}
