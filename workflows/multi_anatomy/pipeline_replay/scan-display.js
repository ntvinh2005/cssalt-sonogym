"use strict";

const scanCalibration = window.SONO_SCAN_CALIBRATION;
const scanRaster = document.getElementById("ultrasound");
const scanOverlay = document.getElementById("scan-overlay");
const scanRuler = document.getElementById("depth-ruler");
const tilePixels = document.createElement("canvas");
tilePixels.width = scanCalibration.width;
tilePixels.height = scanCalibration.height;

function installScanCalibration() {
  const {width, height, lateralSpacingMm, axialSpacingMm, firstRowDepthMm, depthReference} = scanCalibration;
  scanRaster.parentElement.style.aspectRatio = (width*lateralSpacingMm) + " / " + (height*axialSpacingMm);
  const last = firstRowDepthMm+(height-1)*axialSpacingMm;
  document.getElementById("scan-range").textContent =
    (firstRowDepthMm/10).toFixed(2)+"–"+(last/10).toFixed(2)+" cm";
  document.getElementById("scan-range").title = "First to last sample center · "+depthReference;
  for (let mm=Math.ceil(firstRowDepthMm/10)*10; mm<=last; mm+=10) {
    addTick(mm, mm%20===0 ? String(mm/10) : "");
  }
  addTick(firstRowDepthMm, String(firstRowDepthMm/10));
  addTick(last, "");

  function addTick(mm,label) {
    // Pixel centers are half a sample from the outside boundary.
    const row = (mm-firstRowDepthMm)/axialSpacingMm;
    const tick = document.createElement("span");
    tick.className = "tick"+(label ? "" : " minor");
    tick.dataset.depthMm = mm;
    tick.style.setProperty("--depth",(100*(row+.5)/height)+"%");
    tick.title = (mm/10).toFixed(2)+" cm from calibrated contact";
    tick.textContent = label;
    scanRuler.append(tick);
  }
}

function drawScanRaster(image, tileColumn, tileRow, trapezoid) {
  const {width,height} = scanCalibration;
  const outputWidth = trapezoid ? 2*width : width;
  if (scanRaster.width!==outputWidth || scanRaster.height!==height) {
    scanRaster.width = scanOverlay.width = outputWidth;
    scanRaster.height = scanOverlay.height = height;
  }
  const out = scanRaster.getContext("2d");
  const sx = tileColumn*width, sy = tileRow*height;
  if (trapezoid) {
    tilePixels.getContext("2d").drawImage(image,sx,sy,width,height,0,0,width,height);
    out.fillStyle = "#000";
    out.fillRect(0,0,outputWidth,height);
    for (let row=0; row<height; row++) {
      const [left, span] = scanRow(row,outputWidth,true);
      out.drawImage(tilePixels,0,row,width,1,left,row,span,1);
    }
  } else {
    out.drawImage(image,sx,sy,width,height,0,0,width,height);
  }
}

function scanRow(row, width, trapezoid) {
  const span = trapezoid ? width*(.68+.32*row/(scanCalibration.height-1)) : width;
  return [(width-span)/2,span];
}

function drawScanOverlay(columns, rows, start, end, trapezoid, enabled) {
  const {width,height} = scanOverlay;
  const ctx = scanOverlay.getContext("2d");
  ctx.clearRect(0,0,width,height);
  if (!enabled) return;
  ctx.fillStyle = "rgba(109, 255, 218, .83)";
  ctx.beginPath();
  for (let i=start; i<end; i++) {
    const row = rows[i], [left, span] = scanRow(row,width,trapezoid);
    const x = left+(columns[i]+.5)*span/scanCalibration.width;
    const radius = .85*width/scanCalibration.width;
    ctx.moveTo(x+radius,row+.5);
    ctx.ellipse(x,row+.5,radius,.85,0,0,Math.PI*2);
  }
  ctx.fill();
}

installScanCalibration();
