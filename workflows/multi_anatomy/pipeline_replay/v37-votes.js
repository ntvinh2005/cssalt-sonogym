"use strict";
(() => {
  const open = document.getElementById("v37-vote-open");
  const method = document.getElementById("method");
  const canvas = document.getElementById("v37-vote-canvas");
  const dialog = document.getElementById("v37-vote-dialog");
  const colors = ["#83d4ff", "#6fe4b0", "#ffb97e", "#c3a1ef", "#f78ca8", "#e6d88f"];
  const data = () => state.data?.v37Votes?.[method.value];
  const update = () => { open.hidden = !data(); };
  new MutationObserver(update).observe(method, {childList: true});
  method.addEventListener("change", update);
  open.addEventListener("click", () => {
    const votes = data();
    if (!votes?.origin.length) return;
    const ctx = canvas.getContext("2d");
    const points = [...votes.origin, ...votes.virtual];
    const bounds = [0, 1].map(axis => {
      const v = points.map(p => p[axis]);
      return [Math.min(...v), Math.max(...v)];
    });
    const at = p => [
      30 + (canvas.width - 60) * (p[0] - bounds[0][0]) / Math.max(1, bounds[0][1] - bounds[0][0]),
      canvas.height - 30 - (canvas.height - 68) * (p[1] - bounds[1][0]) / Math.max(1, bounds[1][1] - bounds[1][0]),
    ];
    ctx.fillStyle = "#111e29";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    for (let i = 0; i < votes.origin.length; i++) {
      const [x, y] = at(votes.origin[i]);
      const [qx, qy] = at(votes.virtual[i]);
      ctx.strokeStyle = ctx.fillStyle = colors[votes.group[i] % colors.length] ?? "#8796a0";
      ctx.globalAlpha = .35;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(qx, qy);
      ctx.stroke();
      ctx.globalAlpha = .9;
      ctx.fillRect(qx - 1, qy - 1, 3, 3);
      ctx.fillStyle = "#e2eaf2";
      ctx.fillRect(x, y, 1, 1);
    }
    ctx.globalAlpha = 1;
    ctx.fillStyle = "#e2eaf2";
    ctx.fillText("Cranial direction →", 24, 20);
    ctx.fillText("Lateral position ↑", 24, canvas.height - 8);
    canvas.dataset.votes = String(votes.origin.length);
    dialog.showModal();
  });
})();
