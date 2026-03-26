# FindMyPet Prototype (v1)

Local-only prototype intended for quick demos.

## Run it locally (no setup)
1. Make sure you have internet access (needed for the free map tiles).
2. Open `index.html` in your browser (double-click is fine).
3. Click the map to choose a location (or use “Use my location”).
4. Create either a **Missing pet** report or a **Sighting** report (photo + lat/lng).
5. Pick a **Missing pet** report in “Find nearby sightings” to see sightings within the selected radius.

## Notes / limitations
- Data is stored in your browser’s `localStorage` only. Other devices won’t see your posts.
- Photos are resized to keep storage size manageable.
- For v2, you can enable image similarity ranking (uses a lightweight pretrained model in the browser) to rank nearby sightings that look visually similar.

## Next step ideas (v2)
- Use CLIP-like embeddings (open-source) to compare images.
- Combine embedding similarity with distance gating (ex: within 2–5 km).
- Move storage to a simple backend (or Firebase) for multi-user demo.

