// The mesh of a model in the 3D scene: the GLB tiles that mesh.json lists (views.py:meshes), the nearest
// first and at most MAX_TILES at once. The GLBs are Aertak's own (engine/mesh/files.py): one primitive of
// positions, normals, a texture or vertex colours, uint32 indices and the unlit material, so a small reader
// does instead of a full glTF loader. glTF is y up and stores (east, up, -north): a turn of +90 degrees about
// x puts it back in the scene's z up.

import * as THREE from "./vendor/three.module.min.js";

const MAX_TILES = 24;   // tiles kept loaded, the nearest to the camera
const AT_ONCE = 2;      // tiles loading at the same time
const TYPES = { 5121: Uint8Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array };
const SIZES = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 };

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
  const part = gltf.meshes[0].primitives[0], at = part.attributes;
  const shape = new THREE.BufferGeometry();
  shape.setAttribute("position", new THREE.BufferAttribute(array(at.POSITION), 3));
  if (at.NORMAL !== undefined) shape.setAttribute("normal", new THREE.BufferAttribute(array(at.NORMAL), 3));
  if (at.TEXCOORD_0 !== undefined) shape.setAttribute("uv", new THREE.BufferAttribute(array(at.TEXCOORD_0), 2));
  if (at.COLOR_0 !== undefined) shape.setAttribute("color", new THREE.BufferAttribute(array(at.COLOR_0), 4, true));
  if (part.indices !== undefined) shape.setIndex(new THREE.BufferAttribute(array(part.indices), 1));
  if (at.NORMAL === undefined) shape.computeVertexNormals();
  shape.computeBoundingSphere();
  let map = null;
  const image = (gltf.images || [])[0];
  if (image) {
    const picture = await createImageBitmap(new Blob([bytes(image.bufferView)], { type: image.mimeType }));
    map = new THREE.Texture(picture);
    map.flipY = false;           // glTF's v runs down the picture
    map.colorSpace = THREE.SRGBColorSpace;
    map.anisotropy = 4;
    map.needsUpdate = true;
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

// `meshes`: the model's meshes from views.py; `floor`: the ground height, which vertical exaggeration keeps.
export function meshLayer(scene, camera, meshes, floor) {
  const lift = new THREE.Group();         // z up: offset and vertical exaggeration
  const upright = new THREE.Group();      // y up to z up
  upright.rotation.x = Math.PI / 2;
  lift.add(upright);
  scene.add(lift);
  const light = new THREE.HemisphereLight(0xffffff, 0x404048, 2.2);   // only meshes without colour use it
  light.position.set(0, 0, 1);
  scene.add(light);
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
      const mesh = await readGlb(await reply.arrayBuffer());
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
