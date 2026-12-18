"use strict";
(() => {
  const get = id => document.getElementById("v38-" + id);
  const selector = get("example");
  const reference = get("reference");
  const status = get("status");
  let actor = null;
  let truth = null;
  let routes = null;
  let openCount = 0;
  const paint = () => {
    const i = Number(selector.value);
    const item = actor?.examples[i];
    if (!item) {
      status.textContent = "No eligible cortical examples.";
      return;
    }
    const truthItem = reference.checked ? truth?.[i] : null;
    status.textContent = truthItem?.title ?? "Registered cortical proposal";
    get("images").replaceChildren(...item.frames.map((f, j) => {
      const figure = document.createElement("figure");
      const canvas = document.createElement("canvas");
      const caption = document.createElement("figcaption");
      const annotation = truthItem?.frames[j];
      canvas.width = 150;
      canvas.height = 200;
      canvas.style.width = "180px";
      const image = new Image();
      image.onload = () => {
        const ctx = canvas.getContext("2d");
        ctx.drawImage(image, 0, 0);
        ctx.fillStyle = "#79d1ff";
        f.vertices.forEach(([y, x]) => ctx.fillRect(x - 1, y - 1, 3, 3));
        ctx.fillStyle = "#ffb776";
        annotation?.reference.forEach(([y, x]) => ctx.fillRect(x - 2, y - 2, 5, 5));
        canvas.dataset.ready = "true";
      };
      image.src = f.path;
      caption.textContent = "Frame " + f.frame + " · " +
        (f.cluster >= 0 ? "Cluster " + f.cluster : "Unresolved cluster") +
        (annotation ? " · Provisional " + annotation.subregion + " · L" + annotation.level : "");
      figure.append(canvas, caption);
      return figure;
    }));
  };
  get("open").addEventListener("click", async () => {
    const caseId = document.getElementById("case-id").textContent;
    routes = window.SONO_V38_CASES[caseId];
    if (!routes) return;
    const opened = ++openCount;
    const loaded = await fileScript(routes.actor, "SONO_V38_CASE");
    if (openCount !== opened) return;
    actor = loaded;
    truth = null;
    reference.checked = false;
    selector.replaceChildren(...actor.examples.map((_, i) => new Option("Example " + (i + 1), i)));
    const panel = get("shape");
    panel.hidden = !actor.shapeImage;
    if (actor.shapeImage) get("shape-image").src = actor.shapeImage;
    get("evidence").showModal();
    paint();
  });
  selector.addEventListener("change", paint);
  reference.addEventListener("change", async () => {
    const opened = openCount;
    if (reference.checked && !truth) {
      const loaded = await fileScript(routes.evaluator, "SONO_V38_REFERENCE");
      if (openCount !== opened) return;
      truth = loaded;
    }
    paint();
  });
})();
