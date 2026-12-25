// The mesh of a model in the 3D scene: the GLB tiles that mesh.json lists (views.py:meshes), the nearest
// first and at most MAX_TILES at once; and the models placed in it, for example a planned house (views.py:placed).
// The GLBs are Aertak's own (engine/mesh/files.py): one mesh of positions, normals, a texture or vertex colours and
// uint32 indices, with one primitive for each material, so a small reader does instead of a full glTF loader.
// glTF is y up and stores (east, up, -north): a turn of +90 degrees about x puts it back in the scene's z up.

import * as THREE from "./vendor/three.module.min.js";

const MAX_TILES = 24;   // tiles kept loaded, the nearest to the camera
const AT_ONCE = 2;      // tiles loading at the same time
const TYPES = { 5121: Uint8Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array };
const SIZES = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 };

// The primitives of the GLB, each as a THREE.Mesh.
export async function readGlb(data) {
  const head = new DataView(data);
  if (head.getUint32(0, true) !== 0x46546c67 || head.getUint32(4, true) !== 2) throw new Error("not a glTF 2.0 binary");
  const length = head.getUint32(12, true);
  const gltf = JSON.parse(new TextDecoder().decode(new Uint8Array(data, 20, length)));
  const bin = 28 + length;
  const bytes = i => {
    const view = gltf.bufferViews[i];
    const start = bin + (view.byteOffset || 0);
    return data.slice(start, start + view.byteLength);
  };
  const array = i => {
    const a = gltf.accessors[i], view = gltf.bufferViews[a.bufferView], Type = TYPES[a.componentType];
    const start = bin + (view.byteOffset || 0) + (a.byteOffset || 0);
    return new Type(data.slice(start, start + a.count * SIZES[a.type] * Type.BYTES_PER_ELEMENT));
  };
  const pictures = await Promise.all((gltf.images || []).map(image =>
    createImageBitmap(new Blob([bytes(image.bufferView)], { type: image.mimeType }))));
  return gltf.meshes[0].primitives.map(part => readPart(gltf, part, array, pictures));
}

const WRAPS = { 33071: THREE.ClampToEdgeWrapping, 33648: THREE.MirroredRepeatWrapping, 10497: THREE.RepeatWrapping };

function readPart(gltf, part, array, pictures) {
  const at = part.attributes;
  const shape = new THREE.BufferGeometry();
  shape.setAttribute("position", new THREE.BufferAttribute(array(at.POSITION), 3));
  if (at.NORMAL !== undefined) shape.setAttribute("normal", new THREE.BufferAttribute(array(at.NORMAL), 3));
  if (at.TEXCOORD_0 !== undefined) shape.setAttribute("uv", new THREE.BufferAttribute(array(at.TEXCOORD_0), 2));
  if (at.COLOR_0 !== undefined) shape.setAttribute("color", new THREE.BufferAttribute(array(at.COLOR_0), 4, true));
  if (part.indices !== undefined) shape.setIndex(new THREE.BufferAttribute(array(part.indices), 1));
  if (at.NORMAL === undefined) shape.computeVertexNormals();
  shape.computeBoundingSphere();
  let map = null;
  const about = gltf.materials[part.material], looks = about.pbrMetallicRoughness;
  if (looks.baseColorTexture) {
    const texture = gltf.textures[looks.baseColorTexture.index], sampler = gltf.samplers[texture.sampler];
    map = new THREE.Texture(pictures[texture.source]);
    map.wrapS = WRAPS[sampler.wrapS];
    map.wrapT = WRAPS[sampler.wrapT];
    map.flipY = false;           // glTF's v runs down the picture
    map.colorSpace = THREE.SRGBColorSpace;
    map.anisotropy = 4;
    map.needsUpdate = true;
  }
  if (!about.extensions?.KHR_materials_unlit) {      // a placed model: colours without light in them
    const [r, g, b, opacity] = looks.baseColorFactor, glass = about.alphaMode === "BLEND";
    const material = new THREE.MeshLambertMaterial({
      map, vertexColors: at.COLOR_0 !== undefined, side: THREE.DoubleSide, opacity: glass ? opacity : 1,
      transparent: glass, depthWrite: !glass, alphaTest: about.alphaMode === "MASK" ? about.alphaCutoff : 0,
    });
    material.color.setRGB(r, g, b);          // linear, as in glTF
    return new THREE.Mesh(shape, material);
  }
  const coloured = !!map || at.COLOR_0 !== undefined;
  const material = coloured
    ? new THREE.MeshBasicMaterial({ map, vertexColors: !map, side: THREE.DoubleSide })
    : new THREE.MeshLambertMaterial({ color: 0xb8bcc4, side: THREE.DoubleSide });
  return new THREE.Mesh(shape, material);
}

function free(mesh) {
  mesh.geometry.dispose();
  if (mesh.material.map) {
    mesh.material.map.image.close?.();
    mesh.material.map.dispose();
  }
  mesh.material.dispose();
}

// `meshes`: the model's meshes from views.py; `floor`: the ground height, which vertical exaggeration keeps;
// `lit`: the scene has a light already, that of the placed models.
export function meshLayer(scene, camera, meshes, floor, lit) {
  const lift = new THREE.Group();         // z up: offset and vertical exaggeration
  const upright = new THREE.Group();      // y up to z up
  upright.rotation.x = Math.PI / 2;
  lift.add(upright);
  scene.add(lift);
  const light = new THREE.HemisphereLight(0xffffff, 0x404048, 2.2);   // only meshes without colour use it
  light.position.set(0, 0, 1);
  if (!lit) scene.add(light);
  const offset = new THREE.Vector3(...(meshes[0].offset || [0, 0, 0]));
  const tiles = meshes.flatMap(m => m.tiles.filter(t => t.url).map(t => ({
    ...t, middle: t.box ? new THREE.Vector3(...t.box[0]).add(new THREE.Vector3(...t.box[1])).multiplyScalar(0.5).add(offset) : offset.clone(),
    mesh: null, loading: false, failed: false,
  })));
  let closed = false, loading = 0, wire = false, stretch = 1, last = 0;
  const where = new THREE.Vector3();

  function place() {
    lift.position.set(offset.x, offset.y, offset.z + floor * (1 - stretch));
    lift.scale.set(1, 1, stretch);
  }
  place();

  async function load(tile) {
    tile.loading = true;
    loading++;
    try {
      const reply = await fetch(tile.url);
      if (!reply.ok) throw new Error(reply.statusText);
      const [mesh] = await readGlb(await reply.arrayBuffer());
      if (closed || !tile.wanted) { free(mesh); return; }
      mesh.material.wireframe = wire;
      tile.mesh = mesh;
      upright.add(mesh);
    } catch (error) {
      tile.failed = true;
      console.warn("mesh tile", tile.name, error);
    } finally {
      tile.loading = false;
      loading--;
    }
  }

  // Twice a second: the nearest tiles wanted, the others let go.
  function update(now) {
    if (closed || !lift.visible || now - last < 500) return;
    last = now;
    camera.getWorldPosition(where);
    const order = [...tiles].sort((a, b) => a.middle.distanceToSquared(where) - b.middle.distanceToSquared(where));
    order.forEach((tile, k) => {
      tile.wanted = k < MAX_TILES && !tile.failed;
      if (!tile.wanted && tile.mesh) {
        upright.remove(tile.mesh);
        free(tile.mesh);
        tile.mesh = null;
      }
    });
    for (const tile of order) {
      if (loading >= AT_ONCE) break;
      if (tile.wanted && !tile.mesh && !tile.loading) load(tile);
    }
  }

  return {
    group: lift,
    triangles: meshes.reduce((sum, m) => sum + (m.triangles || 0), 0),
    surface: meshes.every(m => m.method === "surface"),
    update,
    show(on) { lift.visible = on; last = 0; },
    wireframe(on) {
      wire = on;
      for (const t of tiles) if (t.mesh) t.mesh.material.wireframe = on;
    },
    exaggerate(by) { stretch = by; place(); },
    close() {
      closed = true;
      for (const t of tiles) if (t.mesh) free(t.mesh);
      scene.remove(lift, light);
    },
  };
}

// The models placed in the scene, for example a planned house: `placed` from views.py. Position and heading are the
// scene's, z up, the heading clockwise from above; `failed` is told the name of one that could not be loaded.
export function placedLayer(scene, placed, failed) {
  const all = new THREE.Group();
  const sky = new THREE.HemisphereLight(0xffffff, 0x9a9488, 2.0), sun = new THREE.DirectionalLight(0xffffff, 1.1);
  sky.position.set(0, 0, 1);
  sun.position.set(-0.5, -0.8, 1.2);       // from the south-west, so that no two walls look alike
  scene.add(all, sky, sun);
  const meshes = [];
  let closed = false;
  for (const p of placed) {
    const stand = new THREE.Group(), upright = new THREE.Group();
    stand.position.set(...p.position);
    stand.rotation.z = -p.heading_deg * Math.PI / 180;
    stand.scale.setScalar(p.scale);
    upright.rotation.x = Math.PI / 2;      // y up to z up
    stand.add(upright);
    all.add(stand);
    fetch(p.url).then(async reply => {
      if (!reply.ok) throw new Error(reply.statusText);
      for (const mesh of await readGlb(await reply.arrayBuffer())) {
        if (closed) { free(mesh); continue; }
        // Glass is drawn after the splats: they are seen through it. What is not glass hides the splats behind it.
        mesh.renderOrder = mesh.material.transparent ? 1 : 0;
        meshes.push(mesh);
        upright.add(mesh);
      }
    }).catch(error => {
      console.warn("placed model", p.name, error);
      if (!closed) failed(p.name);
    });
  }
  return {
    group: all,
    show(on) { all.visible = on; },
    close() {
      closed = true;
      meshes.forEach(free);
      scene.remove(all, sky, sun);
    },
  };
}
