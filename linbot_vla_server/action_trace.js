// Each table row compares the same joint on both arms, using one action snapshot.
const meta = document.getElementById('traceMeta');
const message = document.getElementById('traceMessage');
const plot = document.getElementById('tracePlot');
const rows = document.getElementById('traceRows');
const joints = [
  ['腰', 'waist'], ['肩', 'shoulder'], ['肘', 'elbow'], ['前臂旋转', 'forearm_roll'],
  ['腕俯仰', 'wrist_angle'], ['腕旋转', 'wrist_rotate'], ['夹爪', 'gripper'],
];
const charts = [];
for (const [joint, [label, name]] of joints.entries()) {
  const row = rows.insertRow();
  const heading = document.createElement('th');
  heading.scope = 'row';
  const english = document.createElement('small');
  english.className = 'joint-name';
  english.textContent = name;
  const unit = document.createElement('small');
  unit.textContent = joint === 6 ? '标签值' : 'rad';
  heading.append(label, english, unit);
  row.append(heading);
  for (const [arm, side] of ['左臂', '右臂'].entries()) {
    const column = arm * 7 + joint;
    const canvas = document.createElement('canvas');
    const stats = document.createElement('small');
    stats.id = `traceStats${column}`;
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', `${side}${label}原始与返回曲线（${unit.textContent}）`);
    canvas.setAttribute('aria-describedby', stats.id);
    row.insertCell().append(canvas, stats);
    charts.push({column, canvas, stats});
  }
}

let trace = null;
let currentRevision = null;
let loadingRevision = null;

function maxStep(values) {
  let maximum = 0;
  for (let i = 1; i < values.length; i++) {
    maximum = Math.max(maximum, Math.abs(values[i] - values[i - 1]));
  }
  return Number(maximum.toPrecision(4));
}

function drawChart(canvas, raw, filtered, colors) {
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (!width || !height) return;
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.font = '11px system-ui, sans-serif';
  const low = Math.min(...raw, ...filtered), high = Math.max(...raw, ...filtered);
  const pad = high === low ? Math.max(Math.abs(high) * 0.01, 0.001) : (high - low) * 0.08;
  const min = low - pad, max = high + pad;
  const ticks = [min, (min + max) / 2, max];
  const digits = Math.max(0, Math.min(9, Math.ceil(-Math.log10((max - min) / 2)) + 1));
  const labels = ticks.map(value => value.toFixed(digits));
  const left = Math.max(...labels.map(label => ctx.measureText(label).width)) + 5;
  const right = width - 9, top = 9, bottom = height - 18;
  const x = step => left + step / (raw.length - 1) * (right - left);
  const y = value => bottom - (value - min) / (max - min) * (bottom - top);

  ctx.fillStyle = '#56677c';
  ctx.textAlign = 'right';
  ctx.strokeStyle = '#dce3eb';
  ticks.forEach((value, i) => {
    ctx.fillText(labels[i], left - 4, y(value) + 3);
    ctx.beginPath();
    ctx.moveTo(left, y(value));
    ctx.lineTo(right, y(value));
    ctx.stroke();
  });
  ctx.textAlign = 'center';
  const intervals = width < 280 ? 2 : 4;
  for (let i = 0; i <= intervals; i++) {
    const step = Math.round((raw.length - 1) * i / intervals);
    ctx.fillText(step, x(step), bottom + 14);
  }

  function line(values, color, lineWidth, dash) {
    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.setLineDash(dash);
    ctx.beginPath();
    ctx.moveTo(x(0), y(values[0]));
    for (let i = 1; i < values.length; i++) ctx.lineTo(x(i), y(values[i]));
    ctx.stroke();
  }
  // Leave the solid line visible through the gaps even when the two coincide.
  line(filtered, colors.getPropertyValue('--filtered').trim(), 3, []);
  line(raw, colors.getPropertyValue('--raw').trim(), 2, [6, 4]);
}

function drawCharts() {
  if (!trace) return;
  const colors = getComputedStyle(plot);
  for (const {column, canvas, stats} of charts) {
    const raw = trace.raw.map(row => row[column]);
    const filtered = trace.filtered.map(row => row[column]);
    stats.textContent = `${maxStep(raw)} → ${maxStep(filtered)}`;
    drawChart(canvas, raw, filtered, colors);
  }
}

new ResizeObserver(drawCharts).observe(plot);

export async function updateActionTrace({revision, predictions, stage, video_frames}) {
  if (currentRevision !== revision) {
    currentRevision = revision;
    trace = null;
    plot.hidden = true;
    meta.textContent = '';
    message.hidden = false;
  }
  if (video_frames || !predictions) {
    if (video_frames) message.textContent = '视频预览模式仅提供画面，动作曲线在模型推理时显示。';
    else if (stage === 'ready') message.textContent = '目标已确认，等待客户端的首次成功预测。';
    else message.textContent = '冻结画面并确认目标后，发送一次推理请求即可查看曲线。';
    return;
  }
  if (loadingRevision === revision || (trace && trace.chunk >= predictions)) return;
  loadingRevision = revision;
  if (!trace) message.textContent = '正在读取动作曲线…';
  try {
    const response = await fetch('/v1/action-trace?revision=' + encodeURIComponent(revision));
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const next = await response.json();
    if (currentRevision !== revision || next.revision !== revision) return;
    trace = next;
    meta.textContent = `Chunk #${trace.chunk} · ${trace.raw.length} 步 · ${trace.fps} Hz · α = ${trace.action_lowpass_alpha}`;
    const armMode = trace.arm_seed === 'guarded-median5' ? '机械臂首步按条件取前 5 步中值' :
      (trace.action_lowpass_alpha === 1 ? '机械臂原样返回' : '机械臂保留原始首步');
    const gripMode = trace.gripper_median3 ? '夹爪 3 步中值滤波' : '夹爪原样返回';
    document.getElementById('traceMode').textContent = `${armMode} · ${gripMode}`;
    plot.hidden = false;
    message.hidden = true;
    drawCharts();
  } catch {
    if (currentRevision === revision) {
      message.hidden = false;
      message.textContent = '动作曲线读取失败，正在重试。';
    }
  } finally {
    if (loadingRevision === revision) loadingRevision = null;
  }
}
