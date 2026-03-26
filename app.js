/* FindMyPet prototype v1
 * - Pure frontend; stores reports in localStorage on this browser/device.
 * - Map uses free Leaflet + OpenStreetMap tiles (requires network for tiles).
 */

const STORAGE_KEY = "findmypet_posts_v1";

const els = {
  map: document.getElementById("map"),
  form: document.getElementById("formReport"),
  tabMissing: document.getElementById("tabMissing"),
  tabSighting: document.getElementById("tabSighting"),
  inputTitle: document.getElementById("inputTitle"),
  inputDesc: document.getElementById("inputDesc"),
  inputPhoto: document.getElementById("inputPhoto"),
  photoPreviewWrap: document.getElementById("photoPreviewWrap"),
  photoPreview: document.getElementById("photoPreview"),
  photoHint: document.getElementById("photoHint"),
  inputLat: document.getElementById("inputLat"),
  inputLng: document.getElementById("inputLng"),
  btnUseMyLocation: document.getElementById("btnUseMyLocation"),
  btnLocateHere: document.getElementById("btnLocateHere"),
  selectMissing: document.getElementById("selectMissing"),
  inputRadius: document.getElementById("inputRadius"),
  radiusValue: document.getElementById("radiusValue"),
  nearbySummary: document.getElementById("nearbySummary"),
  chkV2: document.getElementById("chkV2"),
  btnLoadV2: document.getElementById("btnLoadV2"),
  v2Status: document.getElementById("v2Status"),

  feedList: document.getElementById("feedList"),
  btnPost: document.getElementById("btnPost"),
  btnExport: document.getElementById("btnExport"),
  btnImport: document.getElementById("btnImport"),
  fileImport: document.getElementById("fileImport"),
  btnClear: document.getElementById("btnClear"),
};

function uid() {
  // Simple unique id for local prototype
  return Math.random().toString(16).slice(2) + "-" + Date.now().toString(16);
}

function readPosts() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const data = JSON.parse(raw);
    if (!Array.isArray(data)) return [];
    return data;
  } catch {
    return [];
  }
}

function writePosts(posts) {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(posts));
}

function haversineMeters(lat1, lng1, lat2, lng2) {
  const R = 6371000; // meters
  const toRad = (x) => (x * Math.PI) / 180;
  const dLat = toRad(lat2 - lat1);
  const dLng = toRad(lng2 - lng1);
  const a =
    Math.sin(dLat / 2) * Math.sin(dLat / 2) +
    Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dLng / 2) * Math.sin(dLng / 2);
  const c = 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
  return R * c;
}

function clampNumber(n, min, max) {
  return Math.min(max, Math.max(min, n));
}

async function fileToResizedDataUrl(file, { maxSize = 800, quality = 0.82 } = {}) {
  // Resize to reduce localStorage footprint (prevents most browser quota issues).
  const dataUrl = await new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onerror = () => reject(new Error("Failed to read file"));
    r.onload = () => resolve(r.result);
    r.readAsDataURL(file);
  });

  // Some image formats may not be decodable into a canvas in all browsers.
  // If resizing fails, we fall back to storing the original data URL.
  const img = await new Promise((resolve) => {
    const i = new Image();
    i.onload = () => resolve(i);
    i.onerror = () => resolve(null);
    i.src = dataUrl;
  });

  if (!img) return dataUrl;

  const w = img.naturalWidth || img.width;
  const h = img.naturalHeight || img.height;
  if (!w || !h) return dataUrl; // fallback

  const scale = Math.min(1, maxSize / Math.max(w, h));
  const outW = Math.max(1, Math.round(w * scale));
  const outH = Math.max(1, Math.round(h * scale));

  const canvas = document.createElement("canvas");
  canvas.width = outW;
  canvas.height = outH;
  const ctx = canvas.getContext("2d");
  if (!ctx) return dataUrl;

  try {
    ctx.drawImage(img, 0, 0, outW, outH);
  } catch {
    return dataUrl;
  }

  // Prefer JPEG for smaller size; browsers handle png too.
  try {
    return canvas.toDataURL("image/jpeg", quality);
  } catch {
    return dataUrl;
  }
}

function getSelectedFeedType() {
  const checked = document.querySelector('input[name="feedType"]:checked');
  return checked ? checked.value : "all";
}

let reportType = "missing";
function setReportType(type) {
  reportType = type;
  els.tabMissing.classList.toggle("active", type === "missing");
  els.tabSighting.classList.toggle("active", type === "sighting");
}

const state = {
  map: null,
  pinMarker: null,
  markers: new Map(), // postId -> Leaflet marker
};

// v2: lightweight local image similarity
let v2Model = null;
let v2ModelLoading = null;
const embeddingCache = new Map(); // postId -> number[]
let nearbyRenderToken = 0;

function setV2Status(text) {
  if (!els.v2Status) return;
  els.v2Status.textContent = text || "";
}

async function ensureV2Model() {
  if (v2Model) return v2Model;
  if (v2ModelLoading) return v2ModelLoading;

  if (!window.mobilenet || !window.tf) {
    throw new Error("TensorFlow.js / MobileNet scripts not loaded.");
  }

  setV2Status("Loading model...");
  v2ModelLoading = window.mobilenet.load().then((m) => {
    v2Model = m;
    setV2Status("");
    return v2Model;
  });
  return v2ModelLoading;
}

function cosineSimilarity(a, b) {
  // Cosine similarity: dot(a,b) / (||a||*||b||)
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i];
    const y = b[i];
    dot += x * y;
    normA += x * x;
    normB += y * y;
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB) + 1e-8;
  return dot / denom;
}

async function dataUrlToImage(dataUrl) {
  const img = new Image();
  // eslint-disable-next-line no-underscore-dangle
  img.crossOrigin = "anonymous";
  img.src = dataUrl;
  await new Promise((resolve, reject) => {
    img.onload = () => resolve();
    img.onerror = () => reject(new Error("Failed to load image."));
  });
  return img;
}

async function getEmbeddingFromDataUrl(dataUrl, token = 0) {
  if (!dataUrl) throw new Error("Missing photoDataUrl.");
  const model = await ensureV2Model();

  const img = await dataUrlToImage(dataUrl);

  // MobileNet's infer(img, true) returns embeddings from an intermediate layer.
  const embeddingTensor = model.infer(img, true);
  const embedding = await embeddingTensor.data();
  embeddingTensor.dispose();
  return Array.from(embedding);
}

function ensureMap() {
  if (state.map) return state.map;
  const map = L.map(els.map, { zoomControl: true });

  // Free tiles; needs internet connection.
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19,
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
  }).addTo(map);

  map.setView([0, 0], 2);
  map.on("click", (e) => {
    const { lat, lng } = e.latlng;
    els.inputLat.value = lat.toFixed(6);
    els.inputLng.value = lng.toFixed(6);
    movePin(lat, lng);
  });

  state.map = map;
  return map;
}

function movePin(lat, lng) {
  const map = ensureMap();
  const clampedLat = clampNumber(lat, -90, 90);
  const clampedLng = clampNumber(lng, -180, 180);

  if (!state.pinMarker) {
    state.pinMarker = L.marker([clampedLat, clampedLng], { draggable: false }).addTo(map);
  } else {
    state.pinMarker.setLatLng([clampedLat, clampedLng]);
  }
}

function markerForPost(post) {
  const map = ensureMap();
  // Use Leaflet's default marker icon (prototype-friendly; avoids icon asset issues).
  const marker = L.marker([post.lat, post.lng]).addTo(map);

  const title = escapeHtml(post.title || "");
  const kind = post.type === "missing" ? "Missing pet" : "Sighting";
  const desc = post.desc ? `<div style="color: #222; font-size: 12px; margin-top: 6px;">${escapeHtml(post.desc)}</div>` : "";
  const img = post.photoDataUrl
    ? `<img alt="photo" src="${post.photoDataUrl}" style="width: 160px; height: 120px; object-fit: cover; border-radius: 10px; margin-top: 8px;" />`
    : "";

  marker.bindPopup(
    `<div style="max-width: 260px;">
      <div style="font-weight: 700; margin-bottom: 6px;">${kind}: ${title}</div>
      <div style="color: #444; font-size: 12px;">${new Date(post.createdAt).toLocaleString()}</div>
      ${img}
      ${desc}
    </div>`,
    { maxWidth: 280 }
  );

  marker.on("click", () => {
    // Keep feed selection roughly in sync with marker selection.
    // (Optional for prototype; no scroll yet.)
  });

  return marker;
}

function escapeHtml(s) {
  return String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function upsertMarkers() {
  const posts = readPosts();
  const map = ensureMap();

  // Remove markers that no longer exist
  for (const [postId, marker] of state.markers.entries()) {
    if (!posts.some((p) => p.id === postId)) {
      marker.remove();
      state.markers.delete(postId);
    }
  }

  // Add markers missing
  for (const post of posts) {
    if (!state.markers.has(post.id)) {
      const marker = markerForPost(post);
      state.markers.set(post.id, marker);
    }
  }
}

function renderFeed() {
  const posts = readPosts().sort((a, b) => b.createdAt - a.createdAt);
  const filter = getSelectedFeedType();
  const visible = filter === "all" ? posts : posts.filter((p) => p.type === filter);

  els.feedList.innerHTML = "";

  if (visible.length === 0) {
    els.feedList.innerHTML = `<div class="hint">No reports yet. Create the first one on the left.</div>`;
    return;
  }

  for (const post of visible) {
    const card = document.createElement("div");
    card.className = "card";
    const tagClass = post.type === "missing" ? "missing" : "sighting";
    const tagText = post.type === "missing" ? "Missing" : "Sighting";
    const thumbSrc = post.photoDataUrl || "";

    card.innerHTML = `
      <div class="card-inner">
        ${thumbSrc ? `<img class="thumb" alt="thumbnail" src="${thumbSrc}" />` : `<div class="thumb-placeholder">No photo</div>`}
        <div class="meta">
          <div class="row">
            <div class="tag ${tagClass}">${tagText}</div>
            <div class="coords">${post.lat.toFixed(5)}, ${post.lng.toFixed(5)}</div>
          </div>
          <div class="title">${escapeHtml(post.title || "")}</div>
          ${post.desc ? `<div class="desc">${escapeHtml(post.desc)}</div>` : `<div class="desc" style="opacity:0.7;">(No description)</div>`}
          <div class="coords">${new Date(post.createdAt).toLocaleDateString()} • ${new Date(post.createdAt).toLocaleTimeString([], {hour: "2-digit", minute:"2-digit"})}</div>
        </div>
      </div>
      <div class="card-actions">
        <button type="button" data-action="focus" data-id="${post.id}">Show on map</button>
        <button type="button" data-action="delete" data-id="${post.id}" class="danger">Delete</button>
      </div>
    `;

    card.querySelector('[data-action="focus"]').addEventListener("click", () => {
      const marker = state.markers.get(post.id);
      if (marker && state.map) {
        marker.openPopup();
        state.map.setView([post.lat, post.lng], 15, { animate: true });
      }
    });
    card.querySelector('[data-action="delete"]').addEventListener("click", () => {
      const ok = confirm("Delete this report? (Only affects this browser/device)");
      if (!ok) return;
      const next = readPosts().filter((p) => p.id !== post.id);
      writePosts(next);
      upsertMarkers();
      renderFeed();
      renderMissingSelect();
      renderNearbySummary();
    });

    els.feedList.appendChild(card);
  }
}

function renderMissingSelect() {
  const posts = readPosts().filter((p) => p.type === "missing").sort((a, b) => b.createdAt - a.createdAt);

  els.selectMissing.innerHTML = "";
  if (posts.length === 0) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "No missing pet reports yet";
    els.selectMissing.appendChild(opt);
    els.selectMissing.disabled = true;
    return;
  }
  els.selectMissing.disabled = false;

  for (const p of posts) {
    const opt = document.createElement("option");
    opt.value = p.id;
    opt.textContent = `${p.title} (${new Date(p.createdAt).toLocaleDateString()})`;
    els.selectMissing.appendChild(opt);
  }

  // Keep selection if possible
  if (!els.selectMissing.value) {
    els.selectMissing.value = posts[0].id;
  }
}

async function renderNearbySummary() {
  const token = ++nearbyRenderToken;
  const posts = readPosts();
  const missingId = els.selectMissing.value;
  const missing = posts.find((p) => p.id === missingId && p.type === "missing");
  const radiusMeters = Number(els.inputRadius.value);

  if (!missing) {
    els.nearbySummary.textContent = "Create a missing pet report to see nearby sightings.";
    setV2Status("");
    return;
  }

  const sightings = posts
    .filter((p) => p.type === "sighting")
    .map((s) => ({
      post: s,
      dist: haversineMeters(missing.lat, missing.lng, s.lat, s.lng),
    }))
    .filter((x) => x.dist <= radiusMeters)
    .sort((a, b) => a.dist - b.dist);

  if (sightings.length === 0) {
    els.nearbySummary.textContent = `No sightings within ${Math.round(radiusMeters)}m yet.`;
    setV2Status("");
    return;
  }

  // v1 behavior (distance-only)
  const useV2 = !!els.chkV2?.checked;
  if (!useV2) {
    const top = sightings.slice(0, 3);
    const lines = top.map((x, i) => `${i + 1}. ${x.post.title} (${Math.round(x.dist)}m away)`);
    els.nearbySummary.innerHTML = `Found ${sightings.length} sightings within ${Math.round(radiusMeters)}m:<br/>${lines.join("<br/>")}`;

    const closest = sightings[0]?.post;
    if (closest && state.map) {
      state.map.setView([closest.lat, closest.lng], 15, { animate: false });
    }
    setV2Status("");
    return;
  }

  // v2 behavior (distance gate + image similarity ranking)
  try {
    els.nearbySummary.textContent = `Running image similarity ranking...`;
    setV2Status("Ensuring model is ready...");
    const missingEmb = await getEmbeddingFromDataUrl(missing.photoDataUrl);
    if (token !== nearbyRenderToken) return;

    setV2Status("Comparing images...");

    const scored = [];
    for (const x of sightings) {
      if (token !== nearbyRenderToken) return;
      const s = x.post;

      if (!s.photoDataUrl) continue;
      let emb = embeddingCache.get(s.id);
      if (!emb) {
        emb = await getEmbeddingFromDataUrl(s.photoDataUrl);
        embeddingCache.set(s.id, emb);
      }

      const sim = cosineSimilarity(missingEmb, emb);
      // Map similarity to a stable display score (cosine is [-1..1] usually).
      const displayScore = Math.round(((sim + 1) / 2) * 100);
      scored.push({ post: s, dist: x.dist, sim, displayScore });
    }

    if (token !== nearbyRenderToken) return;

    if (scored.length === 0) {
      els.nearbySummary.textContent = "No sighting photos available to compare.";
      setV2Status("");
      return;
    }

    // Prefer higher similarity; if tied, prefer closer.
    scored.sort((a, b) => b.sim - a.sim || a.dist - b.dist);

    const top = scored.slice(0, 3);
    const lines = top.map(
      (x, i) =>
        `${i + 1}. ${x.post.title} (${Math.round(x.dist)}m away, similarity ${x.displayScore}%)`
    );
    els.nearbySummary.innerHTML = `Found ${scored.length} candidate sightings within ${Math.round(radiusMeters)}m:<br/>${lines.join(
      "<br/>"
    )}`;

    const best = scored[0]?.post;
    if (best && state.map) {
      state.map.setView([best.lat, best.lng], 15, { animate: false });
    }
    setV2Status("Done.");
    // Clear after a moment to keep UI tidy.
    setTimeout(() => {
      if (token === nearbyRenderToken) setV2Status("");
    }, 1200);
  } catch (err) {
    console.error(err);
    setV2Status("");
    els.nearbySummary.textContent =
      "Image similarity ranking failed. Falling back to distance-only results.";
    // Fallback to v1 ordering by distance
    const top = sightings.slice(0, 3);
    const lines = top.map((x, i) => `${i + 1}. ${x.post.title} (${Math.round(x.dist)}m away)`);
    els.nearbySummary.innerHTML = `Found ${sightings.length} sightings within ${Math.round(radiusMeters)}m:<br/>${lines.join(
      "<br/>"
    )}`;
  }
}

async function tryGeolocate() {
  if (!navigator.geolocation) {
    alert("Geolocation not supported by this browser.");
    return;
  }
  const pos = await new Promise((resolve, reject) => {
    navigator.geolocation.getCurrentPosition(resolve, reject, { enableHighAccuracy: true, timeout: 10000 });
  });
  const lat = pos.coords.latitude;
  const lng = pos.coords.longitude;
  els.inputLat.value = lat.toFixed(6);
  els.inputLng.value = lng.toFixed(6);
  movePin(lat, lng);
  if (state.map) state.map.setView([lat, lng], 14, { animate: true });
}

function validateReportInputs() {
  const title = els.inputTitle.value.trim();
  const desc = els.inputDesc.value.trim();
  const lat = Number(els.inputLat.value);
  const lng = Number(els.inputLng.value);
  const photoFile = els.inputPhoto.files?.[0] || null;

  if (!title) return { ok: false, error: "Please enter a title." };
  if (!Number.isFinite(lat) || lat < -90 || lat > 90) return { ok: false, error: "Latitude is invalid." };
  if (!Number.isFinite(lng) || lng < -180 || lng > 180) return { ok: false, error: "Longitude is invalid." };
  if (!photoFile) return { ok: false, error: "Please select a photo." };
  if (photoFile.size > 10_000_000) return { ok: false, error: "Photo is too large. Please choose a smaller image." };

  return { ok: true, title, desc, lat, lng, photoFile };
}

async function onPostSubmit(e) {
  e.preventDefault();

  const v = validateReportInputs();
  if (!v.ok) {
    alert(v.error);
    return;
  }

  const { title, desc, lat, lng, photoFile } = v;
  els.btnPost.disabled = true;
  const oldText = els.btnPost.textContent;
  els.btnPost.textContent = "Posting...";

  try {
    const photoDataUrl = await fileToResizedDataUrl(photoFile);
    const newPost = {
      id: uid(),
      type: reportType,
      title,
      desc: desc || "",
      lat,
      lng,
      createdAt: Date.now(),
      photoDataUrl,
    };

    const posts = readPosts();
    posts.push(newPost);
    writePosts(posts);

    upsertMarkers();
    renderFeed();
    renderMissingSelect();
    renderNearbySummary();

    // Reset photo preview but keep lat/lng + inputs
    els.inputPhoto.value = "";
    els.photoPreviewWrap.hidden = true;
    els.photoPreview.src = "";
    els.photoHint.textContent = "Photos are resized to keep storage small.";

    alert("Report saved locally on this device.");
  } catch (err) {
    console.error(err);
    const msg = String(err && err.name ? err.name : err);
    const isQuota =
      msg.toLowerCase().includes("quota") ||
      msg.toLowerCase().includes("exceeded") ||
      msg.toLowerCase().includes("storage");
    if (isQuota) {
      alert(
        "Local storage is full. Click “Clear” (top-right) to remove old reports, then try again with a smaller photo."
      );
    } else {
      alert("Failed to save report. Try a different photo (some formats may not be supported).");
    }
  } finally {
    els.btnPost.disabled = false;
    els.btnPost.textContent = oldText;
  }
}

function setupImagePreview() {
  els.inputPhoto.addEventListener("change", async () => {
    const file = els.inputPhoto.files?.[0];
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      alert("Please select an image file.");
      els.inputPhoto.value = "";
      return;
    }
    try {
      const dataUrl = await fileToResizedDataUrl(file);
      els.photoPreviewWrap.hidden = false;
      els.photoPreview.src = dataUrl;
      // We don't store until submit; preview helps users verify the image.
    } catch (err) {
      console.error(err);
      alert("Could not preview image. Please try a different one.");
    }
  });
}

function setupFeedFilters() {
  document.querySelectorAll('input[name="feedType"]').forEach((r) => {
    r.addEventListener("change", () => {
      renderFeed();
    });
  });
}

function setupMissingFilter() {
  els.selectMissing.addEventListener("change", renderNearbySummary);
  els.inputRadius.addEventListener("input", () => {
    els.radiusValue.textContent = String(els.inputRadius.value);
    renderNearbySummary();
  });
  els.radiusValue.textContent = String(els.inputRadius.value);
}

function setupExportImport() {
  els.btnExport.addEventListener("click", () => {
    const posts = readPosts();
    const blob = new Blob([JSON.stringify(posts, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "findmypet_posts_v1.json";
    document.body.appendChild(a);
    a.click();
    a.remove();
  });

  els.btnImport.addEventListener("click", () => els.fileImport.click());

  els.fileImport.addEventListener("change", async () => {
    const file = els.fileImport.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const data = JSON.parse(text);
      if (!Array.isArray(data)) throw new Error("Invalid file");
      // Basic shape validation
      const cleaned = data
        .filter((p) => p && typeof p === "object")
        .map((p) => ({
          id: p.id || uid(),
          type: p.type === "sighting" ? "sighting" : "missing",
          title: String(p.title || ""),
          desc: String(p.desc || ""),
          lat: Number(p.lat),
          lng: Number(p.lng),
          createdAt: Number(p.createdAt || Date.now()),
          photoDataUrl: p.photoDataUrl || "",
        }))
        .filter((p) => Number.isFinite(p.lat) && Number.isFinite(p.lng) && p.title.length > 0);

      writePosts(cleaned);
      upsertMarkers();
      renderFeed();
      renderMissingSelect();
      renderNearbySummary();
      alert("Imported posts. They are now stored locally on this device.");
    } catch (err) {
      console.error(err);
      alert("Import failed. Please use a valid JSON export from this prototype.");
    } finally {
      els.fileImport.value = "";
    }
  });

  els.btnClear.addEventListener("click", () => {
    const ok = confirm("Clear all local posts from this device?");
    if (!ok) return;
    localStorage.removeItem(STORAGE_KEY);
    upsertMarkers();
    renderFeed();
    renderMissingSelect();
    renderNearbySummary();
  });
}

function setupUIActions() {
  els.tabMissing.addEventListener("click", () => setReportType("missing"));
  els.tabSighting.addEventListener("click", () => setReportType("sighting"));

  els.btnUseMyLocation.addEventListener("click", tryGeolocate);
  els.btnLocateHere.addEventListener("click", () => {
    const lat = Number(els.inputLat.value);
    const lng = Number(els.inputLng.value);
    if (!Number.isFinite(lat) || !Number.isFinite(lng)) {
      alert("Please enter valid latitude/longitude.");
      return;
    }
    movePin(lat, lng);
    state.map?.setView([lat, lng], 15, { animate: true });
  });

  els.form.addEventListener("submit", onPostSubmit);
}

function init() {
  ensureMap();
  upsertMarkers();
  renderFeed();
  renderMissingSelect();
  renderNearbySummary();

  setupUIActions();
  setupImagePreview();
  setupFeedFilters();
  setupMissingFilter();
  setupExportImport();

  // v2 UI hooks
  els.chkV2?.addEventListener("change", () => {
    // In case model is mid-load, let renderNearbySummary handle status.
    renderNearbySummary();
  });
  els.btnLoadV2?.addEventListener("click", async () => {
    try {
      await ensureV2Model();
      els.chkV2.checked = true;
      renderNearbySummary();
    } catch (err) {
      console.error(err);
      alert("Failed to load v2 model. Check your internet connection.");
      setV2Status("");
    }
  });

  // Friendly default: set pin if inputs already have something
  if (els.inputLat.value && els.inputLng.value) {
    const lat = Number(els.inputLat.value);
    const lng = Number(els.inputLng.value);
    if (Number.isFinite(lat) && Number.isFinite(lng)) movePin(lat, lng);
  }

  // If there are posts, fly map to the newest one.
  const posts = readPosts();
  if (posts.length > 0) {
    const newest = posts.reduce((a, b) => (a.createdAt > b.createdAt ? a : b));
    state.map.setView([newest.lat, newest.lng], 14, { animate: false });
  } else {
    // Otherwise: show a reasonable zoomed out view.
    state.map.setView([20, 0], 2, { animate: false });
  }
}

document.addEventListener("DOMContentLoaded", init);

