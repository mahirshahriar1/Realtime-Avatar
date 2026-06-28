// Avatar Viseme Animator with GLB Support for Real-time Speech
class AvatarVisemeAnimator {
  constructor(containerId) {
    // DOM container
    this.container = document.getElementById(containerId);
    this.container.style.overflow = 'hidden';
    
    // Initialize baseHeadRotation with default values
    this.baseHeadRotation = { x: 0, y: 0, z: 0 };
    
    // Three.js components
    this.scene = null;
    this.camera = null;
    this.renderer = null;
    this.mixer = null;
    this.clock = new THREE.Clock();
    
    // Animation states
    this.animations = {
      idle: null,
      talking: null
    };
    
    // Current state
    this.isSpeaking = false;
    this.currentViseme = 'sil';
    this.transitioning = false;
    
    // Model and bones
    this.model = null;
    this.jaw = null;
    this.lips = null;
    
    // Viseme morph targets (will be populated on model load)
    this.morphTargets = {};
    
    // Viseme configurations
    // In the AvatarVisemeAnimator constructor, update viseme configurations
this.visemeConfigs = {
  'sil': { jawOpen: 0.0, lips: 0.0, morphs: { neutral: 1.0 }, mappedMorphs: [] },
  'p': { jawOpen: 0.15, lips: 0.9, morphs: { closed: 1.0 }, mappedMorphs: [] },  // More closed lips for P/B/M
  'f': { jawOpen: 0.25, lips: 0.4, morphs: { f: 1.0 }, mappedMorphs: [] },       // Slightly more open for F/V
  'th': { jawOpen: 0.35, lips: 0.5, morphs: { th: 1.0 }, mappedMorphs: [] },     // More pronounced TH
  't': { jawOpen: 0.3, lips: 0.25, morphs: { t: 1.0 }, mappedMorphs: [] },       // Slightly more noticeable T/D
  'k': { jawOpen: 0.6, lips: 0.15, morphs: { k: 1.0 }, mappedMorphs: [] },       // More open for K sounds
  'ch': { jawOpen: 0.35, lips: 0.7, morphs: { ch: 1.0 }, mappedMorphs: [] },     // More pronounced CH/SH
  's': { jawOpen: 0.25, lips: 0.35, morphs: { s: 1.0 }, mappedMorphs: [] },      // Slightly more for S/Z
  'r': { jawOpen: 0.35, lips: 0.5, morphs: { r: 1.0 }, mappedMorphs: [] },       // More pronounced R
  'l': { jawOpen: 0.45, lips: 0.25, morphs: { l: 1.0 }, mappedMorphs: [] },      // More open for L
  'w': { jawOpen: 0.15, lips: 0.8, morphs: { w: 1.0 }, mappedMorphs: [] },       // More puckered for W
  'ih': { jawOpen: 0.6, lips: 0.35, morphs: { ih: 1.0 }, mappedMorphs: [] },     // More open for IH/IY
  'eh': { jawOpen: 0.7, lips: 0.35, morphs: { eh: 1.0 }, mappedMorphs: [] },     // More open for EH/EY
  'ah': { jawOpen: 0.8, lips: 0.35, morphs: { ah: 1.0 }, mappedMorphs: [] },     // Much more open for AH/AA
  'oh': { jawOpen: 0.75, lips: 0.9, morphs: { oh: 1.0 }, mappedMorphs: [] },     // More rounded for OH/OW
  'uh': { jawOpen: 0.6, lips: 0.7, morphs: { uh: 1.0 }, mappedMorphs: [] },      // More rounded for UH/UW
  'er': { jawOpen: 0.65, lips: 0.45, morphs: { er: 1.0 }, mappedMorphs: [] }     // More pronounced ER
};
    
    // Initialize scene
    this.init();
  }
  
  init() {
    // Create scene
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x222222);
    
    // Create camera - position it to focus on the head
    this.camera = new THREE.PerspectiveCamera(
      45, 
      this.container.clientWidth / this.container.clientHeight, 
      0.01, 
      100
    );
    // Position camera to focus higher up for the head
    this.camera.position.set(0, 2.5, 1.8); // Higher camera position
    this.camera.lookAt(0, 2.5, 0); // Look higher
    
    // Create renderer
    this.renderer = new THREE.WebGLRenderer({ 
      antialias: true,
      alpha: true
    });
    this.renderer.setSize(this.container.clientWidth, this.container.clientHeight);
    this.renderer.setPixelRatio(window.devicePixelRatio);
    if (this.renderer.outputEncoding !== undefined) {
      this.renderer.outputEncoding = THREE.sRGBEncoding;
    }
    this.renderer.shadowMap.enabled = true;
    this.container.appendChild(this.renderer.domElement);
    
    // Add orbit controls for interactive viewing - centered on head
    this.controls = new THREE.OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(0, 2.5, 0); // Target higher up for the head
    this.controls.enableDamping = true; // Add smooth damping
    this.controls.dampingFactor = 0.05;
    this.controls.minDistance = 0.5; // Don't allow camera too close
    this.controls.maxDistance = 5; // Don't allow camera too far
    this.controls.maxPolarAngle = Math.PI * 0.9; // Limit how far below model user can go
    this.controls.update();
    
    // Add lights
    const hemiLight = new THREE.HemisphereLight(0xffffff, 0x444444, 0.6);
    hemiLight.position.set(0, 20, 0);
    this.scene.add(hemiLight);
    
    const dirLight = new THREE.DirectionalLight(0xffffff, 1);
    dirLight.position.set(3, 10, 10);
    dirLight.castShadow = true;
    dirLight.shadow.camera.top = 2;
    dirLight.shadow.camera.bottom = -2;
    dirLight.shadow.camera.left = -2;
    dirLight.shadow.camera.right = 2;
    dirLight.shadow.camera.near = 0.1;
    dirLight.shadow.camera.far = 40;
    this.scene.add(dirLight);
    
    // Add a ground plane
    const groundGeometry = new THREE.PlaneGeometry(10, 10);
    const groundMaterial = new THREE.MeshStandardMaterial({ 
      color: 0x999999,
      roughness: 0.8, 
      metalness: 0.2 
    });
    const ground = new THREE.Mesh(groundGeometry, groundMaterial);
    ground.rotation.x = -Math.PI / 2;
    ground.receiveShadow = true;
    this.scene.add(ground);
    
    // Load avatar model
    this.loadAvatarModel();
    
    // Start animation loop
    this.animate();
    
    // Handle window resize
    window.addEventListener('resize', () => {
      this.camera.aspect = this.container.clientWidth / this.container.clientHeight;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(this.container.clientWidth, this.container.clientHeight);
    });
  }
  
  loadAvatarModel() {
    // Create a loading manager to track progress
    const loadingManager = new THREE.LoadingManager();
    
    // Update progress bar
    loadingManager.onProgress = (url, itemsLoaded, itemsTotal) => {
      const progress = Math.round(itemsLoaded / itemsTotal * 100);
      console.log(`Loading model: ${progress}% loaded`);
      
      // Update loading screen progress bar if it exists
      const progressBar = document.getElementById('progressBar');
      if (progressBar) {
        progressBar.style.width = progress + '%';
      }
    };
    
    // When all loading is complete, hide the loading screen
    loadingManager.onLoad = () => {
      console.log('Model loaded successfully');
      const loadingScreen = document.getElementById('loading-screen');
      if (loadingScreen) {
        loadingScreen.style.display = 'none';
      }
    };
    
    // Create loader with the loading manager
    const loader = new THREE.GLTFLoader(loadingManager);
    
    loader.load(
      'avatar.glb', 
      // Success callback
      (gltf) => {
        this.model = gltf.scene;
        
        console.log('Avatar loaded:', gltf);
        
        // Store animations directly on the model for easier access
        this.model.animations = gltf.animations || [];
        console.log('Found animations:', this.model.animations.map(a => a.name || 'unnamed'));
        
        // Center the model properly
        // First, compute the bounding box
        let boundingBox = new THREE.Box3();
        boundingBox.setFromObject(this.model);
        let center = new THREE.Vector3();
        boundingBox.getCenter(center);
        let size = new THREE.Vector3();
        boundingBox.getSize(size);
        
        // Get the height of the model
        const height = size.y;
        
        // Calculate scale to normalize the model
        const scale = 1.7 / height; // Target height of 1.7 units (typical human height)
        
        // Set model position to center it on the floor and shift it up
        this.model.position.x = -center.x;
        this.model.position.z = -center.z;
        this.model.position.y = -boundingBox.min.y * scale + 0.8; // Shift the model up by 0.8 units
        
        // Scale the model appropriately
        this.model.scale.set(scale, scale, scale);
        
        this.scene.add(this.model);
        
        // Make shadows
        this.model.traverse((node) => {
          if (node.isMesh) {
            node.castShadow = true;
            node.receiveShadow = true;
            
            // Store morph targets if available (for visemes)
            if (node.morphTargetDictionary && node.morphTargetInfluences) {
              this.morphTargets[node.name] = {
                dictionary: node.morphTargetDictionary,
                influences: node.morphTargetInfluences,
                node: node
              };
              console.log('Found morph targets for: ' + node.name, node.morphTargetDictionary);
            }
          }
        });
        
        // Find jaw bone if it exists
        this.findJawBone(this.model);
        
        // Set up animations
        this.mixer = new THREE.AnimationMixer(this.model);
        
        // Process and store animations
        if (gltf.animations && gltf.animations.length > 0) {
          gltf.animations.forEach((animation, index) => {
            // Store animations based on their names
            const name = (animation.name || '').toLowerCase();
            
            console.log(`Animation ${index}: ${name || 'unnamed'}`);
            
            if (name.includes('idle') || index === 0) {
              this.animations.idle = animation;
              console.log('Assigned idle animation: ' + (animation.name || 'unnamed'));
            } else if (name.includes('talk') || name.includes('speaking') || index === 1) {
              this.animations.talking = animation;
              console.log('Assigned talking animation: ' + (animation.name || 'unnamed'));
            }
          });
          
          // If still no idle animation, use the first one
          if (!this.animations.idle && gltf.animations.length > 0) {
            this.animations.idle = gltf.animations[0];
            console.log('Assigned default idle animation');
          }
          
          // If still no talking animation, use the second one or the first one again
          if (!this.animations.talking) {
            if (gltf.animations.length > 1) {
              this.animations.talking = gltf.animations[1];
              console.log('Assigned default talking animation');
            } else if (gltf.animations.length > 0) {
              this.animations.talking = gltf.animations[0];
              console.log('Using idle animation for talking as well');
            }
          }
        }
        
        // Auto-map viseme morph targets if they exist
        this.autoMapVisemeMorphTargets();
        
        // Force stronger mouth movements
        this.enhanceMouthMovements();
        
        // Start idle animation
        this.startIdleAnimation();
        
        // Update camera to focus on the head
        const headPosition = new THREE.Vector3(0, 2.5, 0); // Higher estimated head position
        this.camera.lookAt(headPosition);
        this.controls.target.copy(headPosition);
        this.controls.update();
      }, 
      // Progress callback
      (xhr) => {
        console.log((xhr.loaded / xhr.total * 100) + '% loaded');
        const progressBar = document.getElementById('progressBar');
        if (progressBar) {
          progressBar.style.width = (xhr.loaded / xhr.total * 100) + '%';
        }
      },
      // Error callback
      (error) => {
        console.error('An error happened during model loading:', error);
      }
    );
  }
  
  findJawBone(model) {
    // Common jaw bone names in 3D models
    const jawBoneNames = ['jaw', 'Jaw', 'JAW', 'mouth', 'Mouth', 'MOUTH', 'mandible'];
    
    model.traverse((node) => {
      if (node.isBone) {
        const nodeName = node.name.toLowerCase();
        
        // Check for jaw bones
        if (jawBoneNames.some(name => nodeName.includes(name.toLowerCase()))) {
          console.log('Found jaw bone: ' + node.name);
          this.jaw = node;
        }
        
        // Check for lip bones
        if (nodeName.includes('lip') || nodeName.includes('mouth')) {
          console.log('Found lip bone: ' + node.name);
          this.lips = node;
        }
      }
    });
  }
  
  autoMapVisemeMorphTargets() {
    // Look for common viseme naming patterns in the morph targets
    const visemeNames = [
      'viseme_sil', 'viseme_pp', 'viseme_ff', 'viseme_th', 'viseme_dd', 
      'viseme_kk', 'viseme_ch', 'viseme_ss', 'viseme_nn', 'viseme_rr', 
      'viseme_aa', 'viseme_e', 'viseme_ih', 'viseme_oh', 'viseme_ou'
    ];
    
    // Check all morph targets for viseme patterns
    for (const [meshName, morphData] of Object.entries(this.morphTargets)) {
      const dictionary = morphData.dictionary;
      
      // For each potential viseme name/pattern
      for (const visemeName of visemeNames) {
        // Find matching morph targets
        for (const [morphName, morphIndex] of Object.entries(dictionary)) {
          const lowerMorphName = morphName.toLowerCase();
          
          // If the morph name matches a viseme pattern
          if (lowerMorphName.includes('viseme') || 
              lowerMorphName.includes('mouth') || 
              lowerMorphName.includes('lip')) {
            
            console.log(`Potential viseme morph found: ${morphName} (${morphIndex})`);
            
            // Map common viseme names to our standard set
            if (lowerMorphName.includes('sil') || lowerMorphName.includes('neutral')) {
              this.mapMorphToViseme('sil', meshName, morphName, morphIndex);
            } else if (lowerMorphName.includes('pp') || lowerMorphName.includes('bilabial')) {
              this.mapMorphToViseme('p', meshName, morphName, morphIndex);
            } else if (lowerMorphName.includes('ff') || lowerMorphName.includes('labiodental')) {
              this.mapMorphToViseme('f', meshName, morphName, morphIndex);
            } else if (lowerMorphName.includes('th')) {
              this.mapMorphToViseme('th', meshName, morphName, morphIndex);
            } else if (lowerMorphName.includes('dd') || lowerMorphName.includes('dental')) {
              this.mapMorphToViseme('t', meshName, morphName, morphIndex);
            } else if (lowerMorphName.includes('kk') || lowerMorphName.includes('velar')) {
              this.mapMorphToViseme('k', meshName, morphName, morphIndex);
            } else if (lowerMorphName.includes('ch') || lowerMorphName.includes('postalveolar')) {
              this.mapMorphToViseme('ch', meshName, morphName, morphIndex);
            } else if (lowerMorphName.includes('ss') || lowerMorphName.includes('alveolar')) {
              this.mapMorphToViseme('s', meshName, morphName, morphIndex);
            } else if (lowerMorphName.includes('rr')) {
              this.mapMorphToViseme('r', meshName, morphName, morphIndex);
            } else if (lowerMorphName.includes('aa') || lowerMorphName.includes('open')) {
              this.mapMorphToViseme('ah', meshName, morphName, morphIndex);
            } else if (lowerMorphName.includes('ih') || lowerMorphName.includes('close_front')) {
              this.mapMorphToViseme('ih', meshName, morphName, morphIndex);
            } else if (lowerMorphName.includes('eh') || lowerMorphName.includes('mid_front')) {
              this.mapMorphToViseme('eh', meshName, morphName, morphIndex);
            } else if (lowerMorphName.includes('oh') || lowerMorphName.includes('mid_back')) {
              this.mapMorphToViseme('oh', meshName, morphName, morphIndex);
            } else if (lowerMorphName.includes('uh') || lowerMorphName.includes('close_back')) {
              this.mapMorphToViseme('uh', meshName, morphName, morphIndex);
            }
          }
        }
      }
    }
  }
  
  mapMorphToViseme(viseme, meshName, morphName, morphIndex) {
    // Create a mapping entry for this viseme
    if (!this.visemeConfigs[viseme].mappedMorphs) {
      this.visemeConfigs[viseme].mappedMorphs = [];
    }
    
    // Add the morph target to the mapping
    this.visemeConfigs[viseme].mappedMorphs.push({
      meshName: meshName,
      morphName: morphName,
      morphIndex: morphIndex
    });
    
    console.log(`Mapped '${morphName}' to viseme '${viseme}'`);
  }
  
// Replace your startIdleAnimation method with this fixed version:
startIdleAnimation() {
  if (this.mixer && this.animations.idle) {
    // Reset any existing animations
    this.mixer.stopAllAction();
    
    // Find head bone if we haven't already
    if (!this.headBone && this.model) {
      this.model.traverse((node) => {
        if (node.isBone) {
          const name = node.name.toLowerCase();
          if (name.includes('head')) {
            this.headBone = node;
          }
        }
      });
    }
    
    // Save base head rotation if head bone found
    if (this.headBone) {
      this.baseHeadRotation = {
        x: this.headBone.rotation.x || 0,
        y: this.headBone.rotation.y || 0,
        z: this.headBone.rotation.z || 0
      };
    } else {
      // Default values if head bone not found
      this.baseHeadRotation = { x: 0, y: 0, z: 0 };
    }
    
    // If no idle animation found, use the first animation
    if (!this.animations.idle && this.model) {
      // Try to find any animation
      this.model.animations = this.model.animations || [];
      if (this.model.animations.length > 0) {
        this.animations.idle = this.model.animations[0];
      }
    }
    
    // Play idle animation
    if (this.animations.idle) {
      const idleAction = this.mixer.clipAction(this.animations.idle);
      idleAction.play();
      console.log('Started idle animation with micro-movements');
    }
    
    this.isSpeaking = false;
  } else {
    console.warn('No mixer or idle animation available');
  }
}
  
  startTalkingAnimation() {
    if (this.mixer) {
      // Reset any existing animations
      this.mixer.stopAllAction();
      
      // If no talking animation found, try to use a different animation
      if (!this.animations.talking && this.model) {
        // Try to use the second animation if available
        this.model.animations = this.model.animations || [];
        if (this.model.animations.length > 1) {
          this.animations.talking = this.model.animations[1];
        } else if (this.model.animations.length > 0) {
          // If only one animation, use it for talking too
          this.animations.talking = this.model.animations[0];
        }
      }
      
      // Play talking animation
      if (this.animations.talking) {
        const talkAction = this.mixer.clipAction(this.animations.talking);
        talkAction.play();
        console.log('Started talking animation');
      }
      
      this.isSpeaking = true;
    } else {
      console.warn('No mixer or talking animation available');
    }
  }
  
animate() {
  // Continue animation loop
  requestAnimationFrame(() => this.animate());
  
  try {
    // Update animation mixer with precise timing
    const delta = this.clock.getDelta();
    if (this.mixer) {
      this.mixer.update(delta);
    }
     
    // Update physics-based animations - wrap in try-catch to prevent errors
    try {
      this.updatePhysics(delta);
    } catch (err) {
      console.error("Error in updatePhysics:", err);
    }
    
    // Update controls
    if (this.controls) {
      this.controls.update();
    }
    
    // Add more realistic idle movements when not speaking
    if (!this.isSpeaking && this.model) {
      const t = Date.now() * 0.001; // Time in seconds
      
      try {
        // Find head and neck bones if available
        if (!this.headBone && !this.neckBone && this.model) {
          try {
            this.model.traverse((node) => {
              if (node && node.isBone) {
                const name = node.name ? node.name.toLowerCase() : '';
                if (name.includes('head')) {
                  this.headBone = node;
                } else if (name.includes('neck')) {
                  this.neckBone = node;
                }
              }
            });
          } catch (err) {
            console.error("Error traversing model:", err);
          }
        }
        
        // Initialize baseHeadRotation if needed
        if (this.headBone && (!this.baseHeadRotation || typeof this.baseHeadRotation !== 'object')) {
          this.baseHeadRotation = {
            x: 0,
            y: 0,
            z: 0
          };
        }
        
        // Apply natural micro-movements to create lifelike idle
        if (this.headBone && this.baseHeadRotation && 
            typeof this.baseHeadRotation === 'object') {
          
          // Ensure baseHeadRotation has x, y and z properties
          if (typeof this.baseHeadRotation.x !== 'number') this.baseHeadRotation.x = 0;
          if (typeof this.baseHeadRotation.y !== 'number') this.baseHeadRotation.y = 0;
          if (typeof this.baseHeadRotation.z !== 'number') this.baseHeadRotation.z = 0;
          
          // Natural head movement - combine multiple frequencies
          // Use Perlin-like approach with different frequencies
          const breathingMovement = Math.sin(t * 0.5) * 0.01; // Slow breathing
          const microMovement = Math.sin(t * 2.0) * 0.003; // Micro adjustments
          const randomJitter = (Math.sin(t * 7.3) + Math.sin(t * 9.1)) * 0.001; // Tiny random movements
          
          // Safely apply movements
          try {
            // Make sure headBone and rotation properties exist
            if (this.headBone && this.headBone.rotation) {
              this.headBone.rotation.x = this.baseHeadRotation.x + breathingMovement + microMovement + randomJitter;
              this.headBone.rotation.y = this.baseHeadRotation.y + Math.sin(t * 0.7) * 0.02 + Math.sin(t * 3.1) * 0.005;
              this.headBone.rotation.z = this.baseHeadRotation.z + Math.sin(t * 1.1) * 0.01;
            }
          } catch (err) {
            console.error("Error applying head movements:", err);
            // Reset the properties to avoid future errors
            this.headBone = null;
            this.baseHeadRotation = null;
          }
        }
        
        // Add occasional blinks
        try {
          if (this.blinkTime === undefined) {
            this.blinkTime = 0;
            this.blinkInterval = 5.0 + Math.random() * 3.0; // Random blink interval
            this.blinking = false;
            this.blinkDuration = 0.15; // Duration of a blink in seconds
          }
          
          // Handle blinking
          if (!this.blinking && t > this.blinkTime) {
            this.blinking = true;
            this.blinkStart = t;
            this.blinkTime = t + this.blinkInterval + Math.random() * 3.0; // Next blink time
          }
          
          // Execute blink animation
          if (this.blinking) {
            const blinkProgress = (t - this.blinkStart) / this.blinkDuration;
            
            if (blinkProgress <= 0.5) {
              // Closing eyes
              this.setEyesClosed(blinkProgress * 2.0);
            } else if (blinkProgress <= 1.0) {
              // Opening eyes
              this.setEyesClosed(2.0 - blinkProgress * 2.0);
            } else {
              // Blink complete
              this.blinking = false;
              this.setEyesClosed(0.0);
            }
          }
        } catch (err) {
          console.error("Error in blink animation:", err);
          // Reset properties
          this.blinking = false;
          this.blinkTime = undefined;
        }
      } catch (err) {
        console.error("Error in idle animations:", err);
      }
    }
    
    // Render the scene
    if (this.renderer && this.scene && this.camera) {
      this.renderer.render(this.scene, this.camera);
    }
  } catch (err) {
    console.error("Animation loop error:", err);
    // Don't stop the animation loop - just log the error
  }
}
// Helper method to set eye closure (using morph targets if available)
setEyesClosed(factor) {
  // Search for eye morph targets if not already found
  if (!this.eyeMorphs) {
    this.eyeMorphs = [];
    
    for (const meshName in this.morphTargets) {
      if (this.morphTargets.hasOwnProperty(meshName)) {
        const morphData = this.morphTargets[meshName];
        const dictionary = morphData.dictionary;
        
        for (const morphName in dictionary) {
          if (dictionary.hasOwnProperty(morphName)) {
            const morphIndex = dictionary[morphName];
            if (morphName.toLowerCase().includes('blink') || 
                morphName.toLowerCase().includes('eye_closed')) {
              this.eyeMorphs.push({ 
                mesh: this.morphTargets[meshName].node, 
                index: morphIndex 
              });
            }
          }
        }
      }
    }
  }
  
  // Apply blink to all eye morph targets found
  if (this.eyeMorphs && this.eyeMorphs.length > 0) {
    for (const eyeMorph of this.eyeMorphs) {
      if (eyeMorph && eyeMorph.mesh && eyeMorph.mesh.morphTargetInfluences) {
        eyeMorph.mesh.morphTargetInfluences[eyeMorph.index] = factor;
      }
    }
  }
}
  
  // Enhance mouth movements by increasing morph influence values
  enhanceMouthMovements() {
    // Adjust for more exaggerated mouth shapes
    for (const viseme in this.visemeConfigs) {
      // More extreme jaw movements
      if (this.visemeConfigs[viseme].jawOpen !== undefined) {
        this.visemeConfigs[viseme].jawOpen *= 1.0; // 2.5x stronger jaw movement
      }
      
      // More extreme lip movements
      if (this.visemeConfigs[viseme].lips !== undefined) {
        this.visemeConfigs[viseme].lips *= 1.0; // 2x stronger lip movement
      }
    }
    
    // Log the enhanced configurations
    console.log('Enhanced mouth movements', this.visemeConfigs);
  }
  
  updateViseme(visemeData) {
  // Handle both string viseme format and transition object format
  let viseme = visemeData;
  let intensity = 1.0;
  let isStressed = false;
  
  // If we're receiving transition data from our enhanced viseme generator
  if (typeof visemeData === 'object') {
    viseme = visemeData.toViseme;
    intensity = visemeData.factor || 1.0;
    isStressed = visemeData.isStressed || false;
  }
  
  // Make sure viseme is a valid string
  if (!viseme) {
    console.warn("Received invalid viseme data:", visemeData);
    viseme = 'sil'; // Default to silence
  }
  
  // Only change animation state if we're transitioning between silent and talking
  if (!this.isSpeaking && viseme !== 'sil') {
    this.startTalkingAnimation();
  } else if (this.isSpeaking && viseme === 'sil' && !this.transitioning) {
    // Add a delay before switching back to idle
    this.transitioning = true;
    setTimeout(() => {
      // Only go back to idle if we're still in a silent viseme
      if (this.currentViseme === 'sil') {
        this.startIdleAnimation();
      }
      this.transitioning = false;
    }, 800);  // 800ms delay before switching back to idle
  }
  
  this.currentViseme = viseme;
  
  // Check if viseme config exists
  const config = this.visemeConfigs[viseme];
  if (!config) {
    console.warn(`No viseme configuration found for viseme: ${viseme}`);
    return; // Exit early if config doesn't exist
  }
  
  // Apply jaw movement if jaw bone was found
  if (this.jaw && config.jawOpen !== undefined) {
    // Enhanced jaw movement based on viseme and intensity
    const baseRotation = config.jawOpen * Math.PI / 4; // Base jaw rotation
    
    // Add emphasis for stressed syllables
    const stressBonus = isStressed ? 0.2 : 0.0;
    
    // Calculate jaw target with stress bonus
    const jawTarget = baseRotation * (1.0 + stressBonus);
    
    // Use spring physics for more natural movement
    if (!this.jawPhysics) {
      this.jawPhysics = {
        current: 0,
        velocity: 0,
        target: 0,
        springStrength: 15.0,
        damping: 0.5
      };
    }
    
    // Update jaw target position with physics
    this.jawPhysics.target = jawTarget;
    
    // Apply the jaw position with intensity factor 
    // (partial transition when intensity < 1.0)
    this.jaw.rotation.x = this.jawPhysics.current * intensity;
  }
  
  // Apply lip movement if lip bones were found - with enhanced dynamics
  if (this.lips && config.lips !== undefined) {
    // Similar physics-based approach for lips
    if (!this.lipsPhysics) {
      this.lipsPhysics = {
        current: 0,
        velocity: 0,
        target: 0,
        springStrength: 20.0,  // Lips move slightly faster than jaw
        damping: 0.4
      };
    }
    
    // Calculate lip target with stress consideration
    const lipTarget = config.lips * 0.03 * (isStressed ? 1.3 : 1.0);
    this.lipsPhysics.target = lipTarget;
    
    // Apply the lips position with intensity factor
    this.lips.position.y = this.lipsPhysics.current * intensity;
  }
  
  // THIS IS WHERE THE ERROR OCCURS: Add a check for mappedMorphs existence
  if (config.mappedMorphs) {
    // For each morph target mapped to this viseme
    for (const mapping of config.mappedMorphs) {
      const morphTarget = this.morphTargets[mapping.meshName];
      if (morphTarget) {
        // Apply morph target with intensity factor and stress bonus
        const morphInfluence = 1.5 * intensity * (isStressed ? 1.4 : 1.0);
        morphTarget.influences[mapping.morphIndex] = morphInfluence;
      }
    }
  }
  
  // Add expressive head movements during speech
  this.addExpressiveHeadMovements(viseme, isStressed, intensity);
}
// Then modify the addExpressiveHeadMovements method
// Replace your addExpressiveHeadMovements method with this fixed version:
addExpressiveHeadMovements(viseme, isStressed, intensity) {
  // Find head bone if we haven't already
  if (!this.headBone) {
    if (this.jaw && this.jaw.parent) {
      this.headBone = this.jaw.parent;
    } else if (this.model) {
      this.model.traverse((node) => {
        if (node.isBone) {
          const name = node.name.toLowerCase();
          if (name.includes('head')) {
            this.headBone = node;
          }
        }
      });
    }
  }
  
  // Initialize baseHeadRotation if we have headBone but no baseHeadRotation yet
  if (this.headBone && (!this.baseHeadRotation || typeof this.baseHeadRotation.x === 'undefined')) {
    this.baseHeadRotation = {
      x: this.headBone.rotation.x || 0,
      y: this.headBone.rotation.y || 0,
      z: this.headBone.rotation.z || 0
    };
  }
  
  // If we have a head bone and baseHeadRotation, add subtle movements during speech
  if (this.headBone && this.baseHeadRotation && typeof this.baseHeadRotation.x !== 'undefined') {
    // Only add expressive movements for stressed syllables and specific visemes
    if (isStressed && ['ah', 'oh', 'eh'].includes(viseme)) {
      // Create subtle nod for stressed syllables
      const nodAmount = 0.05 * intensity;
      
      // Use spring physics for head movement too
      if (!this.headPhysics) {
        this.headPhysics = {
          currentX: this.headBone.rotation.x || 0,
          currentY: this.headBone.rotation.y || 0,
          velocityX: 0,
          velocityY: 0,
          targetX: this.baseHeadRotation.x,
          targetY: this.baseHeadRotation.y,
          springStrength: 8.0,  // Slower than mouth for more natural effect
          damping: 0.7
        };
      }
      
      // Different head movements for different vowels
      if (viseme === 'ah') {
        // Slight downward nod for 'ah'
        this.headPhysics.targetX = this.baseHeadRotation.x - nodAmount;
      } else if (viseme === 'oh') {
        // Slight sideways movement for 'oh'
        this.headPhysics.targetY = this.baseHeadRotation.y + nodAmount * 0.7;
      } else if (viseme === 'eh') {
        // Small upward movement for 'eh'
        this.headPhysics.targetX = this.baseHeadRotation.x + nodAmount * 0.5;
      }
    }
  }
}
  
// Add this method to update physics-based movements in the animation loop
// Replace your updatePhysics method with this fixed version:
updatePhysics(delta) {
  try {
    // Update jaw physics
    if (this.jawPhysics && this.jaw && this.jaw.rotation) {
      // Calculate spring force
      const displacement = this.jawPhysics.target - this.jawPhysics.current;
      const springForce = displacement * this.jawPhysics.springStrength;
      
      // Apply damping
      const dampingForce = -this.jawPhysics.velocity * this.jawPhysics.damping;
      
      // Calculate acceleration
      const acceleration = springForce + dampingForce;
      
      // Update velocity
      this.jawPhysics.velocity += acceleration * delta;
      
      // Update position
      this.jawPhysics.current += this.jawPhysics.velocity * delta;
      
      // Apply to jaw bone
      this.jaw.rotation.x = this.jawPhysics.current;
    }
    
    // Update lips physics
    if (this.lipsPhysics && this.lips && this.lips.position) {
      // Similar physics calculation for lips
      const displacement = this.lipsPhysics.target - this.lipsPhysics.current;
      const springForce = displacement * this.lipsPhysics.springStrength;
      const dampingForce = -this.lipsPhysics.velocity * this.lipsPhysics.damping;
      const acceleration = springForce + dampingForce;
      
      this.lipsPhysics.velocity += acceleration * delta;
      this.lipsPhysics.current += this.lipsPhysics.velocity * delta;
      
      this.lips.position.y = this.lipsPhysics.current;
    }
    
    // Initialize headPhysics if it's undefined but headBone exists
    if (!this.headPhysics && this.headBone && this.headBone.rotation) {
      this.headPhysics = {
        currentX: this.headBone.rotation.x || 0,
        currentY: this.headBone.rotation.y || 0,
        velocityX: 0,
        velocityY: 0,
        targetX: this.headBone.rotation.x || 0,
        targetY: this.headBone.rotation.y || 0,
        springStrength: 8.0,
        damping: 0.7
      };
    }
    
    // Update head physics
    if (this.headPhysics && this.headBone && this.headBone.rotation) {
      // Update X rotation (nodding)
      const displacementX = this.headPhysics.targetX - this.headPhysics.currentX;
      const springForceX = displacementX * this.headPhysics.springStrength;
      const dampingForceX = -this.headPhysics.velocityX * this.headPhysics.damping;
      const accelerationX = springForceX + dampingForceX;
      
      this.headPhysics.velocityX += accelerationX * delta;
      this.headPhysics.currentX += this.headPhysics.velocityX * delta;
      
      // Update Y rotation (side to side)
      const displacementY = this.headPhysics.targetY - this.headPhysics.currentY;
      const springForceY = displacementY * this.headPhysics.springStrength;
      const dampingForceY = -this.headPhysics.velocityY * this.headPhysics.damping;
      const accelerationY = springForceY + dampingForceY;
      
      this.headPhysics.velocityY += accelerationY * delta;
      this.headPhysics.currentY += this.headPhysics.velocityY * delta;
      
      // Apply to head bone
      this.headBone.rotation.x = this.headPhysics.currentX;
      this.headBone.rotation.y = this.headPhysics.currentY;
    }
  } catch (err) {
    console.error("Error in updatePhysics:", err);
    // Reset problematic properties to avoid cascading errors
    if (err.message.includes("Cannot read properties of undefined")) {
      if (err.message.includes("jawPhysics")) this.jawPhysics = null;
      if (err.message.includes("lipsPhysics")) this.lipsPhysics = null;
      if (err.message.includes("headPhysics")) this.headPhysics = null;
      if (err.message.includes("headBone")) this.headBone = null;
      if (err.message.includes("jaw")) this.jaw = null;
      if (err.message.includes("lips")) this.lips = null;
    }
  }
}
  
  
  // Reset camera to focus on head
  resetCamera() {
    if (this.camera && this.controls) {
      this.camera.position.set(0, 2.5, 1.8); // Higher position
      this.controls.target.set(0, 2.5, 0); // Target higher for the head
      this.controls.update();
    }
  }
  
  // Helper method to rotate the avatar
  rotateAvatar(y) {
    if (this.model) {
      this.model.rotation.y = y;
    }
  }
}

export default AvatarVisemeAnimator;