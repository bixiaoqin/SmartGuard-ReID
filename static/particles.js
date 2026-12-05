// SmartGuard-ReID 粒子背景：快速漂浮 + 粒子连线 + 鼠标连线吸引
(function () {
  const canvas = document.getElementById("particles");
  const ctx = canvas.getContext("2d");

  let W, H, particles = [];
  const mouse = { x: null, y: null };

  const LINK_DIST = 70;       // 粒子间连线距离（拉长，远一点也连）
  const MOUSE_RADIUS = 220;    // 鼠标影响半径
  const PULL = 0.05;           // 吸引力强度
  const BASE_SPEED = 1.6;      // 基础漂浮速度（比旧版快）

  // 悬停在这些交互元素上时，切断鼠标与粒子的联动
  const BLOCK_SELECTOR = ".card, .entry-card, button, a, select, input, .file-picker, #status";

  function resize() {
    W = canvas.width = window.innerWidth;
    H = canvas.height = window.innerHeight;
    init();
  }

  function init() {
    const count = Math.min(140, Math.floor((W * H) / 10000));
    particles = [];
    for (let i = 0; i < count; i++) {
      particles.push({
        x: Math.random() * W,
        y: Math.random() * H,
        vx: (Math.random() - 0.5) * BASE_SPEED,
        vy: (Math.random() - 0.5) * BASE_SPEED,
        r: Math.random() * 1.6 + 1.0
      });
    }
  }

  function tick() {
    ctx.clearRect(0, 0, W, H);

    // 更新与绘制粒子
    for (const p of particles) {
      // 鼠标连线吸引：靠近鼠标的粒子被拉向光标
      if (mouse.x !== null) {
        const dx = mouse.x - p.x;
        const dy = mouse.y - p.y;
        const dist = Math.hypot(dx, dy);
        if (dist < MOUSE_RADIUS && dist > 1) {
          const force = PULL * (1 - dist / MOUSE_RADIUS);
          p.vx += (dx / dist) * force;
          p.vy += (dy / dist) * force;
        }
      }

      // 弱阻尼，保持灵动感
      p.vx *= 0.99;
      p.vy *= 0.99;

      // 保底漂移速度，防止静止
      if (Math.abs(p.vx) < 0.15) p.vx += (Math.random() - 0.5) * 0.15;
      if (Math.abs(p.vy) < 0.15) p.vy += (Math.random() - 0.5) * 0.15;

      // 限速
      const speed = Math.hypot(p.vx, p.vy);
      if (speed > 4) { p.vx = (p.vx / speed) * 4; p.vy = (p.vy / speed) * 4; }

      p.x += p.vx;
      p.y += p.vy;

      // 边界回绕
      if (p.x < -10) p.x = W + 10;
      if (p.x > W + 10) p.x = -10;
      if (p.y < -10) p.y = H + 10;
      if (p.y > H + 10) p.y = -10;

      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(56, 189, 248, 0.85)";
      ctx.fill();
    }

    // 粒子间连线（距离越近越亮）
    for (let i = 0; i < particles.length; i++) {
      for (let j = i + 1; j < particles.length; j++) {
        const a = particles[i], b = particles[j];
        const d = Math.hypot(a.x - b.x, a.y - b.y);
        if (d < LINK_DIST) {
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(b.x, b.y);
          ctx.strokeStyle = "rgba(96, 165, 250, " + (0.32 * (1 - d / LINK_DIST)) + ")";
          ctx.lineWidth = 0.7;
          ctx.stroke();
        }
      }
    }

    // 鼠标与附近粒子连线（高亮，强化"被吸引过来"的视觉）
    if (mouse.x !== null) {
      for (const p of particles) {
        const d = Math.hypot(p.x - mouse.x, p.y - mouse.y);
        if (d < MOUSE_RADIUS) {
          ctx.beginPath();
          ctx.moveTo(p.x, p.y);
          ctx.lineTo(mouse.x, mouse.y);
          ctx.strokeStyle = "rgba(56, 189, 248, " + (0.5 * (1 - d / MOUSE_RADIUS)) + ")";
          ctx.lineWidth = 0.9;
          ctx.stroke();
        }
      }
      // 鼠标中心亮点
      ctx.beginPath();
      ctx.arc(mouse.x, mouse.y, 2.5, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(186, 230, 253, 0.95)";
      ctx.fill();
    }

    requestAnimationFrame(tick);
  }

  window.addEventListener("mousemove", e => {
    // 鼠标在卡片/按钮等交互区内时，粒子不受鼠标影响
    if (e.target && e.target.closest && e.target.closest(BLOCK_SELECTOR)) {
      mouse.x = null;
      mouse.y = null;
      return;
    }
    mouse.x = e.clientX;
    mouse.y = e.clientY;
  });
  window.addEventListener("mouseleave", () => { mouse.x = null; mouse.y = null; });
  window.addEventListener("resize", resize);

  resize();
  tick();
})();
