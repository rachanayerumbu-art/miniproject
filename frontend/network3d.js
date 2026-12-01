(() => {
    const container = document.getElementById("network3d");
    const canvas = document.getElementById("networkCanvas");
    if (!container || !canvas || !window.THREE) return;

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x081624, 0.035);
    const camera = new THREE.PerspectiveCamera(55, 1, 0.1, 100);
    camera.position.set(0, 5.5, 12);
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setClearColor(0x081624, 0.2);
    scene.add(new THREE.AmbientLight(0x8abfff, 1.3));
    scene.add(new THREE.PointLight(0x229fff, 35, 30)).position.set(0, 5, 4);
    scene.add(new THREE.GridHelper(20, 30, 0x1b5b86, 0x17334b));

    const server = new THREE.Mesh(
        new THREE.IcosahedronGeometry(0.85, 2),
        new THREE.MeshStandardMaterial({ color: 0x35baff, emissive: 0x12679b, emissiveIntensity: 1.2 })
    );
    server.position.set(0, 0, 0);
    server.userData = { kind: "server", id: "aggregation-server" };
    scene.add(server);

    const security = new THREE.Mesh(
        new THREE.OctahedronGeometry(0.48),
        new THREE.MeshStandardMaterial({ color: 0x35dda0, emissive: 0x0d684e, emissiveIntensity: 1.4 })
    );
    security.position.set(0, -1.55, 0);
    security.userData = { kind: "security", id: "security-validation" };
    scene.add(security);

    const positions = [
        new THREE.Vector3(-5, 1.1, -1.2), new THREE.Vector3(-3.4, -0.4, -3),
        new THREE.Vector3(0, 2.5, -3.7), new THREE.Vector3(3.5, -0.2, -3),
        new THREE.Vector3(5, 1.2, -1.1)
    ];
    const nodes = {};
    const lines = {};

    function makeLabel(text) {
        const labelCanvas = document.createElement("canvas");
        labelCanvas.width = 256; labelCanvas.height = 64;
        const ctx = labelCanvas.getContext("2d");
        ctx.fillStyle = "#a9dfff"; ctx.font = "bold 25px Arial"; ctx.textAlign = "center";
        ctx.fillText(text.toUpperCase(), 128, 42);
        const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(labelCanvas), transparent: true }));
        sprite.position.set(0, 0.75, 0); sprite.scale.set(1.5, 0.38, 1);
        return sprite;
    }

    ["client1","client2","client3","client4","client5"].forEach((id, index) => {
        const node = new THREE.Mesh(
            new THREE.BoxGeometry(0.62, 0.62, 0.62),
            new THREE.MeshStandardMaterial({ color: 0x35baff, emissive: 0x12679b, emissiveIntensity: 1.2 })
        );
        node.position.copy(positions[index]);
        node.userData = { kind: "client", id };
        node.add(makeLabel(id));
        scene.add(node);
        nodes[id] = node;
        const line = new THREE.Line(
            new THREE.BufferGeometry().setFromPoints([positions[index], new THREE.Vector3(0, 0, 0)]),
            new THREE.LineBasicMaterial({ color: 0x2677a5, transparent: true, opacity: 0.55 })
        );
        scene.add(line);
        lines[id] = line;
    });

    let dragging = false, previous = { x: 0, y: 0 };
    canvas.addEventListener("pointerdown", event => { dragging = true; previous = { x: event.clientX, y: event.clientY }; });
    window.addEventListener("pointerup", () => { dragging = false; });
    canvas.addEventListener("pointermove", event => {
        if (!dragging) return;
        const dx = event.clientX - previous.x, dy = event.clientY - previous.y;
        const spherical = new THREE.Spherical().setFromVector3(camera.position);
        spherical.theta -= dx * 0.006; spherical.phi = Math.max(0.25, Math.min(Math.PI - 0.25, spherical.phi + dy * 0.006));
        camera.position.setFromSpherical(spherical); camera.lookAt(0, 0, 0);
        previous = { x: event.clientX, y: event.clientY };
    });
    canvas.addEventListener("wheel", event => {
        event.preventDefault();
        const distance = Math.max(6, Math.min(18, camera.position.length() + event.deltaY * 0.008));
        camera.position.setLength(distance);
    }, { passive: false });

    const raycaster = new THREE.Raycaster();
    canvas.addEventListener("click", event => {
        const rect = canvas.getBoundingClientRect();
        const pointer = new THREE.Vector2(((event.clientX - rect.left) / rect.width) * 2 - 1, -((event.clientY - rect.top) / rect.height) * 2 + 1);
        raycaster.setFromCamera(pointer, camera);
        const hit = raycaster.intersectObjects([...Object.values(nodes), server, security], false)[0];
        if (hit && window.selectTopologyObject) window.selectTopologyObject(hit.object.userData);
    });

    function resize() {
        const width = container.clientWidth, height = container.clientHeight;
        if (!width || !height) return;
        camera.aspect = width / height; camera.updateProjectionMatrix();
        renderer.setSize(width, height);
    }
    new ResizeObserver(resize).observe(container); resize();

    window.renderTopologyState = function (data) {
        const updates = data.client_updates || [];
        ["client1","client2","client3","client4","client5"].forEach(id => {
            const latest = updates.filter(row => row.client === id).slice(-1)[0];
            const node = nodes[id];
            if (!node) return;
            if (!latest) {
                node.material.color.setHex(0x35baff); node.material.emissive.setHex(0x12679b);
            } else if (latest.status === "Rejected") {
                node.material.color.setHex(0xff657b); node.material.emissive.setHex(0x801c32);
            } else {
                node.material.color.setHex(0x35dda0); node.material.emissive.setHex(0x116f51);
            }
        });
    };

    function animate() {
        requestAnimationFrame(animate);
        server.rotation.y += 0.004;
        security.rotation.y += 0.008;
        Object.values(nodes).forEach((node, index) => {
            node.position.y = positions[index].y;
            node.rotation.y += 0.004;
        });
        renderer.render(scene, camera);
    }
    animate();
})();
