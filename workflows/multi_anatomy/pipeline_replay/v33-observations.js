"use strict";

{
  const dialog = document.querySelector("#v33-observations");
  const sample = document.querySelector("#v33-sample");
  const cases = document.querySelector("#v33-case");
  const content = window.SONO_V33_OBSERVATIONS;
  const descriptions = {transition: "Longitudinal transition", transverse: "Transverse", articular: "Oblique"};
  const degrees = x => Number.isFinite(x) ? `${x.toFixed(1)}°` : "Unavailable";
  const update = () => {
    const pair = content[cases.value].pairs[Number(sample.value)];
    for (const [i, frame] of [pair.original, pair.alternate, pair.robot].entries()) {
      const img = dialog.querySelectorAll("img")[i];
      const caption = dialog.querySelectorAll("figcaption .v33-pose")[i];
      img.hidden = !frame;
      if (!frame) {
        img.removeAttribute("src");
        caption.textContent = i === 2 ? "No robot frame shown for this virtual waypoint. Select a transverse pair to inspect the separate rotation test." : "Unavailable";
        continue;
      }
      img.src = frame.path;
      const xyz = frame.contact.map(v => v.toFixed(1)).join(", ");
      caption.textContent = `Image-plane offset ${degrees(frame.angle)} · Robot-base contact (${xyz}) mm · 0.5 mm per pixel`;
    }
  };
  const fill = () => {
    sample.replaceChildren(...content[cases.value].pairs.map((p, i) =>
      new Option(`${descriptions[p.view]} · waypoint ${p.id}`, i)));
    update();
  };
  cases.replaceChildren(...Object.keys(content).map(id => new Option(id, id)));
  cases.addEventListener("change", fill);
  sample.addEventListener("change", update);
  document.querySelector("#v33-open").addEventListener("click", () => {
    const current = document.querySelector("#case-id").textContent;
    if (content[current]) cases.value = current;
    fill();
    dialog.showModal();
  });
}
