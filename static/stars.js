// 星空粒子背景：缓慢漂移 + 闪烁
(function () {
  const cv = document.getElementById("starfield");
  if (!cv) return;
  const ctx = cv.getContext("2d");
  let W, H, stars = [];

  function resize() {
    W = cv.width = window.innerWidth;
    H = cv.height = window.innerHeight;
    const n = Math.min(160, Math.round(W * H / 9000));
    stars = Array.from({ length: n }, () => ({
      x: Math.random() * W,
      y: Math.random() * H,
      r: Math.random() * 1.4 + 0.3,
      vy: Math.random() * 0.08 + 0.02,          // 缓慢下漂
      tw: Math.random() * Math.PI * 2,          // 闪烁相位
      ts: Math.random() * 0.02 + 0.006,         // 闪烁速度
      hue: Math.random() < 0.25 ? "79,195,247" : "220,235,250"  // 少量青蓝星
    }));
  }

  function tick() {
    ctx.clearRect(0, 0, W, H);
    for (const s of stars) {
      s.tw += s.ts;
      s.y += s.vy;
      if (s.y > H + 2) { s.y = -2; s.x = Math.random() * W; }
      const a = 0.25 + 0.55 * Math.abs(Math.sin(s.tw));
      ctx.beginPath();
      ctx.arc(s.x, s.y, s.r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(${s.hue},${a.toFixed(3)})`;
      ctx.fill();
    }
    requestAnimationFrame(tick);
  }

  window.addEventListener("resize", resize);
  resize();
  tick();
})();
