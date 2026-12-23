// Detection on the Flask server. The GitHub Pages build swaps this file for
// web/detector.js, which offers the same two functions but runs in the browser.

/** Nothing to prepare: the models are on the server. */
export async function load() {}

export async function detect(frame, { conf, model, hideFaces, emotion, zone }) {
  const blob = await new Promise((done) => frame.toBlob(done, "image/jpeg", 0.85));
  const form = new FormData();
  form.append("image", blob, "frame.jpg");
  form.append("conf", conf);
  form.append("model", model);
  form.append("hide_faces", hideFaces);
  form.append("emotion", emotion);
  if (zone) form.append("zone", JSON.stringify(zone));

  const res = await fetch("/api/detect", { method: "POST", body: form });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const error = new Error(body.error || `The server returned an error (${res.status}).`);
    error.status = res.status;
    throw error;
  }
  return body;
}
