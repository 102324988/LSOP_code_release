const canvas = document.querySelector("#cloud");
const status = document.querySelector("#status");
const context = canvas.getContext("2d");
let points = [];
let yaw = 0.55;
let pitch = -0.24;
let pointer = null;

function parseCloud(buffer) {
  const header = new TextDecoder().decode(buffer.slice(0, 2048));
  const end = header.indexOf("end_header\n");
  const size = Number(header.match(/element vertex (\d+)/)?.[1]);
  if (end < 0 || !size || !header.startsWith("ply\nformat binary_little_endian 1.0")
      || buffer.byteLength !== end + 11 + 12 * size) {
    throw new Error("Unexpected example PLY");
  }
  const data = new DataView(buffer, end + 11);
  const rows = [];
  const center = [0, 0, 0];
  for (let i = 0; i < size; i++) {
    const point = center.map((_, axis) => data.getFloat32(12 * i + 4 * axis, true));
    point.forEach((value, axis) => { center[axis] += value / size; });
    rows.push(point);
  }
  return rows.map(row => [row[0] - center[0], row[1] - center[1], row[2] - center[2]]);
}

function render() {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  const scale = 3.5 * Math.min(width, height);
  const rotated = points.map(([x, y, z]) => {
    const u = x * Math.cos(yaw) - y * Math.sin(yaw);
    const v = x * Math.sin(yaw) + y * Math.cos(yaw);
    return [u, z * Math.cos(pitch) - v * Math.sin(pitch), v * Math.cos(pitch) + z * Math.sin(pitch)];
  }).sort((a, b) => a[2] - b[2]);
  for (const [x, y, depth] of rotated) {
    const brightness = Math.max(40, Math.min(80, 60 + depth * 230));
    context.fillStyle = `hsl(173 50% ${brightness}%)`;
    context.fillRect(width / 2 + scale * x, height / 2 - scale * y, 1.65, 1.65);
  }
}

canvas.addEventListener("pointerdown", event => {
  pointer = [event.clientX, event.clientY];
  canvas.setPointerCapture(event.pointerId);
});
canvas.addEventListener("pointermove", event => {
  if (!pointer) return;
  yaw += (event.clientX - pointer[0]) * .01;
  pitch += (event.clientY - pointer[1]) * .01;
  pointer = [event.clientX, event.clientY];
  render();
});
canvas.addEventListener("lostpointercapture", () => { pointer = null; });
canvas.addEventListener("keydown", event => {
  const arrows = {ArrowLeft: [-.1, 0], ArrowRight: [.1, 0], ArrowUp: [0, -.1], ArrowDown: [0, .1]};
  if (!(event.key in arrows)) return;
  event.preventDefault();
  yaw += arrows[event.key][0];
  pitch += arrows[event.key][1];
  render();
});
new ResizeObserver(render).observe(canvas);

try {
  const response = await fetch("example.ply");
  if (!response.ok) throw new Error("Unavailable example");
  points = parseCloud(await response.arrayBuffer());
  status.textContent = `${points.length.toLocaleString()} reconstructed points. Drag or use the arrow keys to rotate.`;
  render();
} catch {
  status.textContent = "The example did not load. Check that the PLY is next to this page.";
}
