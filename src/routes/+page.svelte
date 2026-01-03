<script lang="ts">
	import { onMount, onDestroy } from 'svelte';
	import { browser } from '$app/environment';

	import { SnatchStateMachine, type SnatchMetrics, type PoseData, type BellData } from '$lib/machines/SnatchStateMachine';
	import { BellDetector, type BellDetection } from '$lib/detection/BellDetector';
	import { KalmanBellTracker, type TrackedBell } from '$lib/filters/KalmanBellTracker';
	import { VideoCalibrationSystem, type CalibrationResult } from '$lib/calibration/VideoCalibrationSystem';
	import { PoseProcessor, type ProcessedPose } from '$lib/pose/PoseProcessor';

	// State
	let isLoading = true;
	let loadingMessage = 'Initializing...';
	let errorMessage = '';

	// Session state
	type SessionState = 'IDLE' | 'COUNTDOWN' | 'CALIBRATING' | 'READY' | 'TRACKING' | 'SET_COMPLETE';
	let sessionState: SessionState = 'IDLE';
	let countdownValue = 3;

	// Settings
	let showSettings = false;
	let bellMassKg = 16;
	let showTrail = true;
	let userHeightCm = 175;

	// Metrics
	let metrics: SnatchMetrics = {
		phase: 'IDLE',
		repCount: 0,
		currentVelocity: 0,
		peakVelocity: 0,
		averagePower: 0,
		peakPower: 0,
		workDone: 0,
		isConcentric: false,
		bellDetectionEnabled: false
	};

	// Session data for export
	interface RepData {
		rep: number;
		peakVelocity: number;
		averagePower: number;
		peakPower: number;
		workDone: number;
		timestamp: number;
	}
	let sessionReps: RepData[] = [];
	let lastRepCount = 0;

	// Components
	let videoElement: HTMLVideoElement;
	let canvasElement: HTMLCanvasElement;
	let ctx: CanvasRenderingContext2D;

	let poseProcessor: PoseProcessor;
	let bellDetector: BellDetector;
	let bellTracker: KalmanBellTracker;
	let calibrationSystem: VideoCalibrationSystem;
	let stateMachine: SnatchStateMachine;

	// Animation loop
	let animationId: number;
	let frameCount = 0;
	let lastFrameTime = 0;

	// Trail history for visualization
	let trailPoints: Array<{ x: number; y: number; age: number }> = [];

	onMount(async () => {
		if (!browser) return;

		try {
			await initializeApp();
		} catch (error) {
			console.error('Initialization error:', error);
			errorMessage = error instanceof Error ? error.message : 'Failed to initialize';
			isLoading = false;
		}
	});

	onDestroy(() => {
		stopLoop();
		cleanup();
	});

	async function initializeApp() {
		loadingMessage = 'Requesting camera access...';

		// Initialize video
		const stream = await navigator.mediaDevices.getUserMedia({
			video: {
				facingMode: 'user',
				width: { ideal: 640 },
				height: { ideal: 480 },
				frameRate: { ideal: 30 }
			},
			audio: false
		});

		videoElement.srcObject = stream;
		await videoElement.play();

		// Wait for video dimensions
		await new Promise<void>((resolve) => {
			if (videoElement.videoWidth > 0) {
				resolve();
			} else {
				videoElement.onloadedmetadata = () => resolve();
			}
		});

		// Setup canvas
		canvasElement.width = videoElement.videoWidth;
		canvasElement.height = videoElement.videoHeight;
		ctx = canvasElement.getContext('2d')!;

		loadingMessage = 'Loading pose detection...';

		// Initialize components
		poseProcessor = new PoseProcessor();
		await poseProcessor.initialize();

		loadingMessage = 'Loading kettlebell detector...';

		bellDetector = new BellDetector('/models/rtdetr_kettlebell.onnx');
		// Don't fail if model not found - we'll use wrist fallback
		try {
			await bellDetector.initialize();
		} catch (e) {
			console.warn('Bell detector not available, using wrist fallback');
		}

		bellTracker = new KalmanBellTracker();
		calibrationSystem = new VideoCalibrationSystem();
		stateMachine = new SnatchStateMachine(bellMassKg);

		// Setup calibration callbacks
		calibrationSystem.setOnCountdownTick((remaining) => {
			countdownValue = remaining;
		});

		calibrationSystem.setOnComplete((result) => {
			if (result.success) {
				stateMachine.setCalibration(result.floorY, result.overheadY, result.heightMeters);
				sessionState = 'READY';
				stateMachine.startSession();
			} else {
				sessionState = 'IDLE';
				errorMessage = result.error || 'Calibration failed';
			}
		});

		calibrationSystem.setOnStateChange((state) => {
			if (state === 'COUNTDOWN') {
				sessionState = 'COUNTDOWN';
			} else if (state === 'CAPTURING') {
				sessionState = 'CALIBRATING';
			}
		});

		isLoading = false;
		startLoop();
	}

	function startLoop() {
		lastFrameTime = performance.now();
		animationId = requestAnimationFrame(processFrame);
	}

	function stopLoop() {
		if (animationId) {
			cancelAnimationFrame(animationId);
		}
	}

	function processFrame(timestamp: number) {
		if (!videoElement || !poseProcessor?.isReady()) {
			animationId = requestAnimationFrame(processFrame);
			return;
		}

		frameCount++;
		const deltaTime = timestamp - lastFrameTime;
		lastFrameTime = timestamp;

		// Clear canvas
		ctx.clearRect(0, 0, canvasElement.width, canvasElement.height);

		// Process pose
		const pose = poseProcessor.process(videoElement, timestamp);

		if (pose) {
			// Handle calibration
			if (sessionState === 'COUNTDOWN' || sessionState === 'CALIBRATING') {
				const calibPose = poseProcessor.toCalibrationPose(pose);
				calibrationSystem.update(calibPose);
			}

			// Handle tracking
			if (sessionState === 'READY' || sessionState === 'TRACKING') {
				processTracking(pose, timestamp);
			}

			// Draw visualization
			if (showTrail && trailPoints.length > 0) {
				drawTrail();
			}
		}

		animationId = requestAnimationFrame(processFrame);
	}

	function processTracking(pose: ProcessedPose, timestamp: number) {
		const poseData = poseProcessor.toPoseData(pose);
		const wrist = poseProcessor.getDominantWrist(pose);

		// Get bell detection (throttled)
		let bellDetection: BellDetection | null = null;
		if (metrics.bellDetectionEnabled && bellDetector?.isReady()) {
			// Only detect every 3-5 frames
			if (frameCount % 4 === 0) {
				bellDetector.detect(videoElement).then((det) => {
					bellDetection = det;
				});
			} else {
				bellDetection = bellDetector.getLastDetection();
			}
		}

		// Update Kalman tracker
		let tracked: TrackedBell;
		if (bellDetection?.valid) {
			tracked = bellTracker.updateWithDetection(
				bellDetection.x,
				bellDetection.y,
				bellDetection.confidence,
				timestamp
			);
		} else {
			tracked = bellTracker.updateWithWrist(wrist.x, wrist.y, timestamp);
		}

		// Update trail
		if (showTrail) {
			trailPoints = bellTracker.getTrail();
		}

		// Create bell data for state machine
		const calibResult = calibrationSystem.getResult();
		const metersPerNorm = calibResult?.metersPerNorm || 1.7;

		const bellData: BellData = {
			x: tracked.x,
			y: tracked.y,
			velocityY: tracked.velocityY * metersPerNorm,
			confidence: tracked.confidence,
			isFromWrist: tracked.isFromWrist
		};

		// Update state machine
		metrics = stateMachine.update(poseData, bellData, timestamp);

		// Check for set start
		if (sessionState === 'READY' && metrics.phase !== 'FOUNDATIONAL_START' && metrics.phase !== 'IDLE') {
			sessionState = 'TRACKING';
		}

		// Check for rep completion
		if (metrics.repCount > lastRepCount) {
			sessionReps.push({
				rep: metrics.repCount,
				peakVelocity: metrics.peakVelocity,
				averagePower: metrics.averagePower,
				peakPower: metrics.peakPower,
				workDone: metrics.workDone,
				timestamp: Date.now()
			});
			lastRepCount = metrics.repCount;
		}

		// Check for set end (bell static on ground after reps)
		if (sessionState === 'TRACKING' &&
			stateMachine.isBellStatic() &&
			metrics.repCount > 0 &&
			(metrics.phase === 'FOUNDATIONAL_START' || metrics.phase === 'REDIRECT')) {
			endSet();
		}
	}

	function drawTrail() {
		const w = canvasElement.width;
		const h = canvasElement.height;

		ctx.save();

		for (let i = 0; i < trailPoints.length; i++) {
			const point = trailPoints[i];
			const alpha = Math.max(0, 1 - point.age * 2); // Fade over 0.5 seconds
			const radius = 4 + (1 - point.age) * 4;

			ctx.beginPath();
			ctx.arc(point.x * w, point.y * h, radius, 0, Math.PI * 2);
			ctx.fillStyle = `rgba(114, 47, 55, ${alpha * 0.7})`;
			ctx.fill();
		}

		ctx.restore();
	}

	function startSession() {
		if (!calibrationSystem) return;

		sessionReps = [];
		lastRepCount = 0;
		bellTracker?.reset();
		stateMachine?.resetMetrics();

		// Start calibration with countdown
		calibrationSystem.startCalibration(3);
	}

	function recalibrate() {
		if (!stateMachine?.isBellStatic()) return;

		calibrationSystem.reset();
		calibrationSystem.startCalibration(3);
	}

	function endSet() {
		sessionState = 'SET_COMPLETE';
		stateMachine.endSession();

		// Post to Notion (silent)
		postToNotion();
	}

	function resetSession() {
		sessionState = 'IDLE';
		metrics = {
			phase: 'IDLE',
			repCount: 0,
			currentVelocity: 0,
			peakVelocity: 0,
			averagePower: 0,
			peakPower: 0,
			workDone: 0,
			isConcentric: false,
			bellDetectionEnabled: false
		};
		sessionReps = [];
		lastRepCount = 0;
		calibrationSystem?.reset();
		bellTracker?.reset();
	}

	async function postToNotion() {
		const token = import.meta.env.VITE_NOTION_TOKEN;
		const dbId = import.meta.env.VITE_NOTION_DB_ID;

		if (!token || !dbId) {
			console.log('Notion not configured, skipping post');
			return;
		}

		try {
			const response = await fetch('/api/notion', {
				method: 'POST',
				headers: { 'Content-Type': 'application/json' },
				body: JSON.stringify({
					reps: sessionReps,
					bellMass: bellMassKg,
					timestamp: Date.now()
				})
			});

			if (!response.ok) {
				console.warn('Failed to post to Notion');
			}
		} catch (error) {
			console.warn('Notion post error:', error);
		}
	}

	function exportCSV() {
		if (sessionReps.length === 0) return;

		const headers = ['Rep', 'Peak Velocity (m/s)', 'Avg Power (W)', 'Peak Power (W)', 'Work (J)', 'Timestamp'];
		const rows = sessionReps.map(r => [
			r.rep,
			r.peakVelocity.toFixed(2),
			r.averagePower.toFixed(1),
			r.peakPower.toFixed(1),
			r.workDone.toFixed(1),
			new Date(r.timestamp).toISOString()
		]);

		const csv = [headers.join(','), ...rows.map(r => r.join(','))].join('\n');
		const blob = new Blob([csv], { type: 'text/csv' });
		const url = URL.createObjectURL(blob);

		const a = document.createElement('a');
		a.href = url;
		a.download = `iron-eye-session-${Date.now()}.csv`;
		a.click();

		URL.revokeObjectURL(url);
	}

	function updateBellMass(mass: number) {
		bellMassKg = mass;
		stateMachine?.setBellMass(mass);
	}

	function cleanup() {
		poseProcessor?.dispose();
		bellDetector?.dispose();

		if (videoElement?.srcObject) {
			const tracks = (videoElement.srcObject as MediaStream).getTracks();
			tracks.forEach(track => track.stop());
		}
	}

	// Format helpers
	function formatVelocity(v: number): string {
		return v.toFixed(2);
	}

	function formatPower(p: number): string {
		return Math.round(p).toString();
	}

	function getPhaseDisplay(phase: string): string {
		const displays: Record<string, string> = {
			'IDLE': 'Idle',
			'FOUNDATIONAL_START': 'Ready',
			'HIKE_PASS': 'Hike',
			'ACCELERATION': 'Accel',
			'PUNCH_THROUGH': 'Punch',
			'LOCKOUT': 'Lockout',
			'DROP': 'Drop',
			'BACKSWING': 'Backswing',
			'REDIRECT': 'Redirect'
		};
		return displays[phase] || phase;
	}
</script>

<svelte:head>
	<title>Iron Eye - Kettlebell VBT</title>
</svelte:head>

<div class="app-container">
	<!-- Video layer -->
	<div class="video-container">
		<video
			bind:this={videoElement}
			class="video-feed"
			playsinline
			muted
		></video>
		<canvas
			bind:this={canvasElement}
			class="overlay-canvas"
		></canvas>
	</div>

	<!-- Loading overlay -->
	{#if isLoading}
		<div class="loading-overlay">
			<div class="loading-spinner"></div>
			<p class="loading-text">{loadingMessage}</p>
		</div>
	{/if}

	<!-- Error display -->
	{#if errorMessage}
		<div class="loading-overlay">
			<p class="loading-text" style="color: var(--color-error)">{errorMessage}</p>
			<button class="btn-primary" style="margin-top: 20px" on:click={() => location.reload()}>
				Retry
			</button>
		</div>
	{/if}

	<!-- Countdown overlay -->
	{#if sessionState === 'COUNTDOWN'}
		<div class="countdown-overlay">
			<span class="countdown-number">{countdownValue}</span>
			<p class="countdown-text">Stand tall for calibration</p>
		</div>
	{/if}

	<!-- Main UI overlay -->
	{#if !isLoading && !errorMessage}
		<div class="ui-overlay">
			<!-- Header -->
			<header class="header">
				<span class="logo">IRON EYE</span>
				<button class="settings-btn" on:click={() => showSettings = true}>
					⚙ {bellMassKg}kg
				</button>
			</header>

			<!-- Status bar -->
			<div class="status-bar">
				{#if sessionState === 'IDLE'}
					<p class="status-text">Ready to begin</p>
				{:else if sessionState === 'CALIBRATING'}
					<p class="status-text active">Calibrating...</p>
				{:else if sessionState === 'READY'}
					<p class="status-text active">Lift to start set</p>
				{:else if sessionState === 'TRACKING'}
					<p class="status-text active">Tracking</p>
					<span class="phase-indicator" class:concentric={metrics.isConcentric}>
						{getPhaseDisplay(metrics.phase)}
					</span>
				{:else if sessionState === 'SET_COMPLETE'}
					<p class="status-text">Set complete</p>
				{/if}
			</div>

			<!-- Metrics panel (left side) -->
			{#if sessionState === 'TRACKING' || sessionState === 'SET_COMPLETE'}
				<div class="metrics-panel">
					<div class="metric-card">
						<div class="metric-label">Velocity</div>
						<div class="metric-value" class:highlight={metrics.isConcentric}>
							{formatVelocity(metrics.currentVelocity)}
							<span class="metric-unit">m/s</span>
						</div>
					</div>

					<div class="metric-card">
						<div class="metric-label">Peak Vel</div>
						<div class="metric-value">
							{formatVelocity(metrics.peakVelocity)}
							<span class="metric-unit">m/s</span>
						</div>
					</div>

					<div class="metric-card">
						<div class="metric-label">Power</div>
						<div class="metric-value">
							{formatPower(metrics.averagePower)}
							<span class="metric-unit">W</span>
						</div>
					</div>
				</div>

				<!-- Rep counter (right side) -->
				<div class="rep-counter">
					<div class="rep-count">{metrics.repCount}</div>
					<div class="rep-label">Reps</div>
				</div>
			{/if}

			<!-- Control panel -->
			<div class="control-panel">
				{#if sessionState === 'IDLE'}
					<button class="btn-primary" on:click={startSession}>
						Start Session
					</button>
				{:else if sessionState === 'SET_COMPLETE'}
					<button class="btn-primary" on:click={startSession}>
						New Set
					</button>
					<button class="btn-secondary" on:click={exportCSV}>
						Export CSV
					</button>
					<button class="btn-secondary" on:click={resetSession}>
						End Session
					</button>
				{:else if sessionState === 'READY' && stateMachine?.isBellStatic()}
					<button class="btn-secondary" on:click={recalibrate}>
						Recalibrate
					</button>
				{/if}
			</div>
		</div>
	{/if}

	<!-- Settings modal -->
	{#if showSettings}
		<!-- svelte-ignore a11y_interactive_supports_focus -->
		<div class="modal-backdrop" role="dialog" aria-modal="true" aria-label="Settings" on:click={() => showSettings = false} on:keydown={(e) => e.key === 'Escape' && (showSettings = false)}>
			<!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
			<div class="modal" role="document" on:click|stopPropagation on:keydown|stopPropagation>
				<h2 class="modal-title">Settings</h2>

				<div class="form-group">
					<label class="form-label" for="bellMass">Kettlebell Mass (kg)</label>
					<input
						id="bellMass"
						type="number"
						class="form-input"
						value={bellMassKg}
						min="4"
						max="48"
						step="2"
						on:change={(e) => updateBellMass(parseInt(e.currentTarget.value))}
					/>
				</div>

				<div class="form-group">
					<label class="form-label" for="userHeight">Your Height (cm)</label>
					<input
						id="userHeight"
						type="number"
						class="form-input"
						bind:value={userHeightCm}
						min="120"
						max="220"
					/>
				</div>

				<div class="form-group">
					<div class="toggle-container">
						<span class="form-label" id="trail-label">Show Bell Trail</span>
						<button
							class="toggle"
							class:active={showTrail}
							on:click={() => showTrail = !showTrail}
							aria-labelledby="trail-label"
							aria-pressed={showTrail}
						></button>
					</div>
				</div>

				<div class="modal-actions">
					<button class="btn-primary" on:click={() => showSettings = false}>
						Done
					</button>
				</div>
			</div>
		</div>
	{/if}
</div>

<style>
	/* Component-specific styles that override global */
</style>
