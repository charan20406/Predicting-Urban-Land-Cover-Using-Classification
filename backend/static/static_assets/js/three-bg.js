// Grab the canvas element
const canvas = document.getElementById('bg-canvas');
const scene = new THREE.Scene();

// Camera setup
const camera = new THREE.PerspectiveCamera(
    75,
    window.innerWidth / window.innerHeight,
    0.1,
    1000
);

// Renderer setup
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setClearColor(0x000000); // black background

// ============================
// STARS
// ============================
const starsGeometry = new THREE.BufferGeometry();
const starVertices = [];
for (let i = 0; i < 1500; i++) {
    starVertices.push((Math.random() - 0.5) * 3000); // x
    starVertices.push((Math.random() - 0.5) * 3000); // y
    starVertices.push((Math.random() - 0.5) * 3000); // z
}
starsGeometry.setAttribute('position', new THREE.Float32BufferAttribute(starVertices, 3));
const starsMaterial = new THREE.PointsMaterial({ color: 0xffffff, size: 0.5 });
const stars = new THREE.Points(starsGeometry, starsMaterial);
scene.add(stars);

// ============================
// GLOBE
// ============================
const globeTexture = new THREE.TextureLoader().load(
    '/static/static_assets/images/globe_texture.jpg'
);
const globe = new THREE.Mesh(
    new THREE.SphereGeometry(5, 64, 64),
    new THREE.MeshStandardMaterial({ map: globeTexture })
);
scene.add(globe);

// ============================
// SATELLITES
// ============================
const satellites = [];
const satGeometry = new THREE.BoxGeometry(0.2, 0.2, 0.5);
const satMaterial = new THREE.MeshStandardMaterial({ color: 0xff0000 });

for (let i = 0; i < 6; i++) {
    const sat = new THREE.Mesh(satGeometry, satMaterial);
    sat.userData.angle = (i * Math.PI) / 3;
    scene.add(sat);
    satellites.push(sat);
}

// ============================
// LIGHTING
// ============================
const ambientLight = new THREE.AmbientLight(0xffffff, 1);
scene.add(ambientLight);

camera.position.z = 15;

// ============================
// ANIMATION LOOP
// ============================
function animate() {
    requestAnimationFrame(animate);

    // Rotate globe
    globe.rotation.y += 0.001;

    // Orbit satellites
    const t = Date.now() * 0.001;
    satellites.forEach((sat, i) => {
        const r = 7;
        sat.position.x = r * Math.cos(t + i);
        sat.position.z = r * Math.sin(t + i);
        sat.position.y = 2 * Math.sin(t + i);
    });

    // Falling stars
    const positions = starsGeometry.attributes.position.array;
    for (let i = 1; i < positions.length; i += 3) {
        positions[i] -= 0.2;
        if (positions[i] < -1500) positions[i] = 1500;
    }
    starsGeometry.attributes.position.needsUpdate = true;

    renderer.render(scene, camera);
}
animate();

// ============================
// HANDLE RESIZE
// ============================
window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
});