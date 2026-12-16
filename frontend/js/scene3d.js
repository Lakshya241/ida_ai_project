import * as THREE from '../vendor/three.module.js';

export function initAgri3DScene() {
  const canvas = document.getElementById('bg-3d-canvas');
  if (!canvas) return;

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: 'high-performance' });
  } catch (err) {
    initFallback2DCanvas(canvas);
    return;
  }

  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(window.innerWidth, window.innerHeight, false);

  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0xf7f7f2, 0.019);

  const camera = new THREE.PerspectiveCamera(48, window.innerWidth / window.innerHeight, 0.1, 180);
  camera.position.set(0, 11, 26);

  // Soft natural overcast daylight
  scene.add(new THREE.AmbientLight(0xfefdf8, 1.1));
  const sunLight = new THREE.DirectionalLight(0xfff4d8, 1.0);
  sunLight.position.set(16, 28, 14);
  scene.add(sunLight);

  const hemiLight = new THREE.HemisphereLight(0xf4f6f0, 0xd8e6d6, 0.85);
  scene.add(hemiLight);

  const segs = 68;
  const terrainGeo = new THREE.PlaneGeometry(62, 62, segs, segs);
  terrainGeo.rotateX(-Math.PI / 2);

  const posAttr = terrainGeo.attributes.position;
  const baseHeights = new Float32Array(posAttr.count);
  for (let i = 0; i < posAttr.count; i++) {
    const x = posAttr.getX(i);
    const z = posAttr.getZ(i);
    const h =
      Math.sin(x * 0.15) * Math.cos(z * 0.14) * 2.0 +
      Math.sin(x * 0.34 + z * 0.21) * 0.55 +
      Math.cos((x - z) * 0.09) * 1.05;
    baseHeights[i] = h;
    posAttr.setY(i, h - 3.6);
  }
  terrainGeo.computeVertexNormals();

  // Calm topographic sage terrain
  const terrainMat = new THREE.MeshStandardMaterial({
    color: 0xdce7d8,
    roughness: 0.92,
    metalness: 0.02,
    flatShading: true,
    transparent: true,
    opacity: 0.78,
  });
  scene.add(new THREE.Mesh(terrainGeo, terrainMat));

  // Delicate surveyor wireframe grid
  const wireMat = new THREE.MeshBasicMaterial({
    color: 0x6f9478,
    wireframe: true,
    transparent: true,
    opacity: 0.25,
  });
  const terrainWire = new THREE.Mesh(terrainGeo, wireMat);
  terrainWire.position.y = 0.04;
  scene.add(terrainWire);

  // Subtle ambient dust particles (toned down for editorial feel)
  const pCount = 520;
  const pGeo = new THREE.BufferGeometry();
  const pPositions = new Float32Array(pCount * 3);
  const pColors = new Float32Array(pCount * 3);
  const pSpeed = new Float32Array(pCount);

  const cSage = new THREE.Color(0x5d8566);
  const cOchre = new THREE.Color(0xb88b4a);
  const cMist = new THREE.Color(0x7c9eb2);

  for (let i = 0; i < pCount; i++) {
    pPositions[i * 3] = (Math.random() - 0.5) * 50;
    pPositions[i * 3 + 1] = Math.random() * 16 - 2;
    pPositions[i * 3 + 2] = (Math.random() - 0.5) * 50;
    pSpeed[i] = 0.25 + Math.random() * 0.45;
    const palettePick = i % 3 === 0 ? cSage : i % 3 === 1 ? cMist : cOchre;
    pColors[i * 3] = palettePick.r;
    pColors[i * 3 + 1] = palettePick.g;
    pColors[i * 3 + 2] = palettePick.b;
  }
  pGeo.setAttribute('position', new THREE.BufferAttribute(pPositions, 3));
  pGeo.setAttribute('color', new THREE.BufferAttribute(pColors, 3));

  const particles = new THREE.Points(
    pGeo,
    new THREE.PointsMaterial({ size: 0.13, vertexColors: true, transparent: true, opacity: 0.36 })
  );
  scene.add(particles);

  // Minimal topographic orbit rings
  const satGroup = new THREE.Group();
  satGroup.position.set(5, 7.2, -7);

  const outerRing = new THREE.Mesh(
    new THREE.TorusGeometry(6.4, 0.032, 12, 120),
    new THREE.MeshBasicMaterial({ color: 0x7c9eb2, transparent: true, opacity: 0.28 })
  );
  outerRing.rotation.x = Math.PI * 0.38;
  satGroup.add(outerRing);

  const ring2 = new THREE.Mesh(
    new THREE.TorusGeometry(4.4, 0.028, 12, 100),
    new THREE.MeshBasicMaterial({ color: 0xb88b4a, transparent: true, opacity: 0.24 })
  );
  ring2.rotation.y = Math.PI * 0.24;
  ring2.rotation.x = Math.PI * 0.5;
  satGroup.add(ring2);

  scene.add(satGroup);

  let scrollProgress = 0;
  let targetScroll = 0;
  let mouseX = 0;
  let mouseY = 0;

  const updateScroll = () => {
    const storyEl = document.querySelector('.story-wrapper');
    const maxScroll = storyEl ? Math.max(storyEl.offsetHeight - window.innerHeight * 0.3, 1) : 2000;
    targetScroll = storyEl ? Math.min(Math.max(window.scrollY / maxScroll, 0), 1) : 0.1;

    const chapters = document.querySelectorAll('.story-chapter');
    const dots = document.querySelectorAll('.rail-dot');
    chapters.forEach((ch, idx) => {
      const rect = ch.getBoundingClientRect();
      const visible = rect.top < window.innerHeight * 0.72 && rect.bottom > window.innerHeight * 0.24;
      ch.classList.toggle('in-view', visible);
      if (dots[idx]) dots[idx].classList.toggle('active', visible);
    });
  };

  window.addEventListener('scroll', updateScroll, { passive: true });
  window.addEventListener('mousemove', (e) => {
    mouseX = (e.clientX / window.innerWidth - 0.5) * 2;
    mouseY = (e.clientY / window.innerHeight - 0.5) * 2;
  }, { passive: true });
  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight, false);
  });

  document.querySelectorAll('.rail-dot').forEach((dot) => {
    dot.addEventListener('click', () => {
      const targetId = dot.getAttribute('data-target');
      const el = document.getElementById(targetId);
      if (el) el.scrollIntoView({ behavior: 'smooth' });
    });
  });

  updateScroll();

  const clock = new THREE.Clock();
  const colorSage = new THREE.Color(0x6f9478);
  const colorSlate = new THREE.Color(0x6c8ca1);
  const colorOchre = new THREE.Color(0xa6834c);

  function animate() {
    requestAnimationFrame(animate);
    const t = clock.getElapsedTime();
    scrollProgress += (targetScroll - scrollProgress) * 0.05;

    const pa = terrainGeo.attributes.position;
    for (let i = 0; i < pa.count; i++) {
      const x = pa.getX(i);
      const z = pa.getZ(i);
      const wave = Math.sin(x * 0.22 + t * 0.42) * 0.14 + Math.cos(z * 0.2 + t * 0.34) * 0.12;
      pa.setY(i, baseHeights[i] + wave - 3.6);
    }
    pa.needsUpdate = true;

    const camX = Math.sin(scrollProgress * Math.PI * 1.2) * 9.5 + mouseX * 1.0;
    const camY = 11.2 - Math.sin(scrollProgress * Math.PI) * 3.8 + scrollProgress * 2.5 - mouseY * 0.6;
    const camZ = 25.5 - scrollProgress * 10.0;
    camera.position.set(camX, camY, camZ);
    camera.lookAt(mouseX * 0.8, 0.2 - scrollProgress * 1.1, -scrollProgress * 5);

    if (scrollProgress < 0.5) {
      wireMat.color.lerpColors(colorSage, colorSlate, scrollProgress / 0.5);
    } else {
      wireMat.color.lerpColors(colorSlate, colorOchre, (scrollProgress - 0.5) / 0.5);
    }

    const pArr = pGeo.attributes.position.array;
    for (let i = 0; i < pCount; i++) {
      pArr[i * 3 + 1] += 0.009 * pSpeed[i];
      if (pArr[i * 3 + 1] > 14) pArr[i * 3 + 1] = -2;
    }
    pGeo.attributes.position.needsUpdate = true;
    particles.rotation.y = t * 0.015 + scrollProgress * 0.35;

    satGroup.rotation.y = t * 0.12 + scrollProgress * 1.4;
    satGroup.position.x = 5 - scrollProgress * 8;

    renderer.render(scene, camera);
  }

  animate();
}

function initFallback2DCanvas(canvas) {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const resize = () => {
    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;
  };
  resize();
  window.addEventListener('resize', resize);

  let frame = 0;
  function draw() {
    frame += 0.008;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const w = canvas.width;
    const h = canvas.height;
    ctx.strokeStyle = 'rgba(111, 148, 120, 0.22)';
    for (let row = 0; row < 16; row++) {
      ctx.beginPath();
      const yBase = h * 0.36 + row * 26;
      for (let x = 0; x <= w; x += 28) {
        const y = yBase + Math.sin(x * 0.007 + frame + row * 0.32) * 14;
        if (x === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
    requestAnimationFrame(draw);
  }
  draw();
}
