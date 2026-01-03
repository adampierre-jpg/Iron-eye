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

	// Debug mode
	let debugMode = false;

	// Current pose for debug drawing
	let currentPose: ProcessedPose | null = null;

	// Debug conditions
	interface DebugConditions {
		nearFloor: boolean;
		elbowStraight: boolean;
		hipsHinged: boolean;
		movingUp: boolean;
		lockoutHold: boolean;
		elbowAngle: number;
		hipAngle: number;
	}
	let debugConditions: DebugConditions = {
		nearFloor: false,
		elbowStraight: false,
		hipsHinged: false,
		movingUp: false,
		lockoutHold: false,
		elbowAngle: 0,
		hipAngle: 0
	};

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

	// Oxblood color for canvas drawing
	const OXBLOOD = '#991b1b'; // Tailwind red-800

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

		await new Promise<void>((resolve) => {
			if (videoElement.videoWidth > 0) {
				resolve();
			} else {
				videoElement.onloadedmetadata = () => resolve();
			}
		});

		canvasElement.width = videoElement.videoWidth;
		canvasElement.height = videoElement.videoHeight;
		ctx = canvasElement.getContext('2d')!;

		loadingMessage = 'Loading pose detection...';

		poseProcessor = new PoseProcessor();
		await poseProcessor.initialize();

		loadingMessage = 'Loading kettlebell detector...';

		bellDetector = new BellDetector('/models/rtdetr_kettlebell.onnx');
		try {
			await bellDetector.initialize();
		} catch (e) {
			console.warn('Bell detector not available, using wrist fallback');
		}

		bellTracker = new KalmanBellTracker();
		calibrationSystem = new VideoCalibrationSystem();
		stateMachine = new SnatchStateMachine(bellMassKg);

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

	// Calculate angle between three points (in degrees)
	function calculateAngle(
		p1: { x: number; y: number },
		p2: { x: number; y: number },
		p3: { x: number; y: number }
	): number {
		const v1 = { x: p1.x - p2.x, y: p1.y - p2.y };
		const v2 = { x: p3.x - p2.x, y: p3.y - p2.y };
		const dot = v1.x * v2.x + v1.y * v2.y;
		const cross = v1.x * v2.y - v1.y * v2.x;
		const angle = Math.atan2(Math.abs(cross), dot);
		return angle * (180 / Math.PI);
	}

	function processFrame(timestamp: number) {
		if (!videoElement || !poseProcessor?.isReady()) {
			animationId = requestAnimationFrame(processFrame);
			return;
		}

		frameCount++;
		const deltaTime = timestamp - lastFrameTime;
		lastFrameTime = timestamp;

		ctx.clearRect(0, 0, canvasElement.width, canvasElement.height);

		const pose = poseProcessor.process(videoElement, timestamp);
		currentPose = pose;

		if (pose) {
			// Update debug conditions
			updateDebugConditions(pose);

			if (sessionState === 'COUNTDOWN' || sessionState === 'CALIBRATING') {
				const calibPose = poseProcessor.toCalibrationPose(pose);
				calibrationSystem.update(calibPose);
			}

			if (sessionState === 'READY' || sessionState === 'TRACKING') {
				processTracking(pose, timestamp);
			}

			// Draw debug overlay if enabled
			if (debugMode) {
				drawDebugSkeleton(pose);
				drawAngleLabels(pose);
			}

			// Draw bell trail
			if (showTrail && trailPoints.length > 0) {
				drawTrail();
			}
		}

		animationId = requestAnimationFrame(processFrame);
	}

	function updateDebugConditions(pose: ProcessedPose) {
		const calibResult = calibrationSystem.getResult();
		const floorY = calibResult?.floorY || 0.95;

		// Calculate elbow angle (shoulder-elbow-wrist)
		const dominantWrist = poseProcessor.getDominantWrist(pose);
		const isLeft = dominantWrist.isLeft;

		const shoulder = isLeft ? pose.leftShoulder : pose.rightShoulder;
		const elbow = isLeft ? pose.leftElbow : pose.rightElbow;
		const wrist = isLeft ? pose.leftWrist : pose.rightWrist;

		const elbowAngle = calculateAngle(shoulder, elbow, wrist);

		// Hip angle approximation using torso angle
		const hipAngle = 180 - Math.abs(pose.torsoAngle);

		debugConditions = {
			nearFloor: wrist.y > floorY - 0.15,
			elbowStraight: elbowAngle > 160,
			hipsHinged: Math.abs(pose.torsoAngle) > 20,
			movingUp: metrics.currentVelocity > 0.3,
			lockoutHold: metrics.phase === 'LOCKOUT',
			elbowAngle: Math.round(180 - elbowAngle), // Show bend angle
			hipAngle: Math.round(hipAngle)
		};
	}

	function drawDebugSkeleton(pose: ProcessedPose) {
		const w = canvasElement.width;
		const h = canvasElement.height;

		ctx.save();
		ctx.strokeStyle = OXBLOOD;
		ctx.lineWidth = 4;
		ctx.lineCap = 'round';
		ctx.lineJoin = 'round';

		// Helper to draw line between landmarks
		const drawLine = (
			p1: { x: number; y: number },
			p2: { x: number; y: number }
		) => {
			ctx.beginPath();
			ctx.moveTo(p1.x * w, p1.y * h);
			ctx.lineTo(p2.x * w, p2.y * h);
			ctx.stroke();
		};

		// Draw joint circles
		const drawJoint = (p: { x: number; y: number }, radius: number = 6) => {
			ctx.beginPath();
			ctx.arc(p.x * w, p.y * h, radius, 0, Math.PI * 2);
			ctx.fillStyle = OXBLOOD;
			ctx.fill();
		};

		// Left arm: shoulder -> elbow -> wrist
		drawLine(pose.leftShoulder, pose.leftElbow);
		drawLine(pose.leftElbow, pose.leftWrist);

		// Right arm: shoulder -> elbow -> wrist
		drawLine(pose.rightShoulder, pose.rightElbow);
		drawLine(pose.rightElbow, pose.rightWrist);

		// Shoulders
		drawLine(pose.leftShoulder, pose.rightShoulder);

		// Torso: shoulders to hips
		drawLine(pose.leftShoulder, pose.leftHip);
		drawLine(pose.rightShoulder, pose.rightHip);

		// Hips
		drawLine(pose.leftHip, pose.rightHip);

		// Legs: hip -> ankle (simplified)
		drawLine(pose.leftHip, pose.leftAnkle);
		drawLine(pose.rightHip, pose.rightAnkle);

		// Draw joints
		drawJoint(pose.leftShoulder);
		drawJoint(pose.rightShoulder);
		drawJoint(pose.leftElbow, 5);
		drawJoint(pose.rightElbow, 5);
		drawJoint(pose.leftWrist, 4);
		drawJoint(pose.rightWrist, 4);
		drawJoint(pose.leftHip);
		drawJoint(pose.rightHip);
		drawJoint(pose.leftAnkle, 5);
		drawJoint(pose.rightAnkle, 5);

		ctx.restore();
	}

	function drawAngleLabels(pose: ProcessedPose) {
		const w = canvasElement.width;
		const h = canvasElement.height;

		ctx.save();
		ctx.font = 'bold 14px monospace';
		ctx.fillStyle = OXBLOOD;
		ctx.textAlign = 'center';

		// Draw elbow angle label at dominant elbow
		const dominantWrist = poseProcessor.getDominantWrist(pose);
		const isLeft = dominantWrist.isLeft;

		const elbow = isLeft ? pose.leftElbow : pose.rightElbow;
		const hip = { x: (pose.leftHip.x + pose.rightHip.x) / 2, y: (pose.leftHip.y + pose.rightHip.y) / 2 };

		// Elbow angle
		ctx.fillText(
			`${debugConditions.elbowAngle}°`,
			elbow.x * w + (isLeft ? -25 : 25),
			elbow.y * h - 10
		);

		// Hip angle (torso angle from vertical)
		ctx.fillText(
			`${debugConditions.hipAngle}°`,
			hip.x * w + 30,
			hip.y * h
		);

		ctx.restore();
	}

	function processTracking(pose: ProcessedPose, timestamp: number) {
		const poseData = poseProcessor.toPoseData(pose);
		const wrist = poseProcessor.getDominantWrist(pose);

		let bellDetection: BellDetection | null = null;
		if (metrics.bellDetectionEnabled && bellDetector?.isReady()) {
			if (frameCount % 4 === 0) {
				bellDetector.detect(videoElement).then((det) => {
					bellDetection = det;
				});
			} else {
				bellDetection = bellDetector.getLastDetection();
			}
		}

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

		if (showTrail) {
			trailPoints = bellTracker.getTrail();
		}

		const calibResult = calibrationSystem.getResult();
		const metersPerNorm = calibResult?.metersPerNorm || 1.7;

		const bellData: BellData = {
			x: tracked.x,
			y: tracked.y,
			velocityY: tracked.velocityY * metersPerNorm,
			confidence: tracked.confidence,
			isFromWrist: tracked.isFromWrist
		};

		metrics = stateMachine.update(poseData, bellData, timestamp);

		if (sessionState === 'READY' && metrics.phase !== 'FOUNDATIONAL_START' && metrics.phase !== 'IDLE') {
			sessionState = 'TRACKING';
		}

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

		for (let i = 1; i < trailPoints.length; i++) {
			const prev = trailPoints[i - 1];
			const curr = trailPoints[i];
			const alpha = Math.max(0, 1 - curr.age * 2);

			ctx.beginPath();
			ctx.moveTo(prev.x * w, prev.y * h);
			ctx.lineTo(curr.x * w, curr.y * h);
			ctx.strokeStyle = `rgba(153, 27, 27, ${alpha * 0.6})`;
			ctx.lineWidth = 3;
			ctx.stroke();
		}

		// Draw current position
		if (trailPoints.length > 0) {
			const last = trailPoints[trailPoints.length - 1];
			ctx.beginPath();
			ctx.arc(last.x * w, last.y * h, 8, 0, Math.PI * 2);
			ctx.fillStyle = OXBLOOD;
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

		if (!token || !dbId) return;

		try {
			await fetch('/api/notion', {
				method: 'POST',
				headers: { 'Content-Type': 'application/json' },
				body: JSON.stringify({
					reps: sessionReps,
					bellMass: bellMassKg,
					timestamp: Date.now()
				})
			});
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

<div class="fixed inset-0 flex flex-col bg-black">
	<!-- Video layer -->
	<div class="absolute inset-0 flex items-center justify-center bg-black">
		<video
			bind:this={videoElement}
			class="w-full h-full object-cover scale-x-[-1]"
			playsinline
			muted
		></video>
		<canvas
			bind:this={canvasElement}
			class="absolute inset-0 pointer-events-none scale-x-[-1]"
		></canvas>
	</div>

	<!-- Loading overlay -->
	{#if isLoading}
		<div class="absolute inset-0 flex flex-col items-center justify-center bg-black z-50">
			<div class="w-12 h-12 border-4 border-gray-800 border-t-red-800 rounded-full animate-spin"></div>
			<p class="mt-6 text-gray-500 font-mono">{loadingMessage}</p>
		</div>
	{/if}

	<!-- Error display -->
	{#if errorMessage}
		<div class="absolute inset-0 flex flex-col items-center justify-center bg-black z-50">
			<p class="text-red-600 font-mono">{errorMessage}</p>
			<button
				class="mt-5 px-6 py-3 bg-red-900 hover:bg-red-800 text-gray-200 font-mono uppercase tracking-wider rounded-lg transition-colors"
				on:click={() => location.reload()}
			>
				Retry
			</button>
		</div>
	{/if}

	<!-- Countdown overlay -->
	{#if sessionState === 'COUNTDOWN'}
		<div class="absolute inset-0 flex flex-col items-center justify-center bg-black/80 z-40">
			<span class="font-mono text-[10rem] sm:text-[12rem] font-bold text-red-800 animate-pulse-glow drop-shadow-[0_0_60px_rgba(153,27,27,0.5)]">
				{countdownValue}
			</span>
			<p class="absolute bottom-[30%] text-gray-500 uppercase tracking-[3px] text-lg">
				Stand tall for calibration
			</p>
		</div>
	{/if}

	<!-- Main UI overlay -->
	{#if !isLoading && !errorMessage}
		<div class="absolute inset-0 flex flex-col pointer-events-none">
			<!-- Header -->
			<header class="flex justify-between items-center p-4 pt-safe bg-gradient-to-b from-black/70 to-transparent pointer-events-auto">
				<span class="font-mono text-xl font-bold text-red-800 tracking-[2px]">IRON EYE</span>
				<div class="flex gap-2">
					<!-- Debug toggle -->
					<button
						class="px-3 py-2 bg-transparent border border-red-900 hover:bg-red-900/20 text-gray-400 hover:text-gray-200 text-sm font-mono rounded-lg transition-all {debugMode ? 'bg-red-900/30 text-gray-200' : ''}"
						on:click={() => debugMode = !debugMode}
					>
						DBG
					</button>
					<!-- Settings -->
					<button
						class="px-3 py-2 bg-white/10 border border-gray-700 hover:border-gray-500 text-gray-400 hover:text-gray-200 text-sm rounded-lg transition-all"
						on:click={() => showSettings = true}
					>
						⚙ {bellMassKg}kg
					</button>
				</div>
			</header>

			<!-- Status bar -->
			<div class="text-center py-2 pointer-events-auto">
				{#if sessionState === 'IDLE'}
					<p class="font-mono text-gray-500 uppercase tracking-wider">Ready to begin</p>
				{:else if sessionState === 'CALIBRATING'}
					<p class="font-mono text-red-800 uppercase tracking-wider">Calibrating...</p>
				{:else if sessionState === 'READY'}
					<p class="font-mono text-red-800 uppercase tracking-wider">Lift to start set</p>
				{:else if sessionState === 'TRACKING'}
					<p class="font-mono text-red-800 uppercase tracking-wider">Tracking</p>
					<span class="inline-block mt-1 px-2 py-1 font-mono text-sm rounded {metrics.isConcentric ? 'bg-red-900 text-gray-200' : 'bg-gray-800 text-gray-400'}">
						{getPhaseDisplay(metrics.phase)}
					</span>
				{:else if sessionState === 'SET_COMPLETE'}
					<p class="font-mono text-gray-500 uppercase tracking-wider">Set complete</p>
				{/if}
			</div>

			<!-- Spacer -->
			<div class="flex-1"></div>

			<!-- Main HUD (centered at bottom) -->
			{#if sessionState === 'TRACKING' || sessionState === 'SET_COMPLETE'}
				<div class="pointer-events-auto pb-4">
					<!-- Metrics row -->
					<div class="flex justify-center items-end gap-4 px-4">
						<!-- Velocity -->
						<div class="bg-black/75 backdrop-blur border border-gray-800 rounded-xl p-3 min-w-[90px] text-center">
							<div class="text-[10px] text-gray-500 uppercase tracking-wider mb-1">Velocity</div>
							<div class="font-mono text-2xl font-bold {metrics.isConcentric ? 'text-red-800' : 'text-gray-200'}">
								{formatVelocity(metrics.currentVelocity)}
								<span class="text-sm text-gray-600">m/s</span>
							</div>
						</div>

						<!-- Rep counter (larger, center) -->
						<div class="bg-black/75 backdrop-blur border border-gray-800 rounded-xl p-4 min-w-[100px] text-center">
							<div class="font-mono text-5xl font-bold text-gray-200 leading-none">{metrics.repCount}</div>
							<div class="text-[10px] text-gray-500 uppercase tracking-[2px] mt-1">Reps</div>
						</div>

						<!-- Peak velocity -->
						<div class="bg-black/75 backdrop-blur border border-gray-800 rounded-xl p-3 min-w-[90px] text-center">
							<div class="text-[10px] text-gray-500 uppercase tracking-wider mb-1">Peak</div>
							<div class="font-mono text-2xl font-bold text-gray-200">
								{formatVelocity(metrics.peakVelocity)}
								<span class="text-sm text-gray-600">m/s</span>
							</div>
						</div>
					</div>

					<!-- Power row -->
					<div class="flex justify-center gap-4 mt-2 px-4">
						<div class="bg-black/75 backdrop-blur border border-gray-800 rounded-lg px-3 py-2 text-center">
							<span class="text-[10px] text-gray-500 uppercase tracking-wider">Power</span>
							<span class="font-mono text-lg font-bold text-gray-300 ml-2">{formatPower(metrics.averagePower)}W</span>
						</div>
					</div>
				</div>
			{/if}

			<!-- Debug dashboard (fixed bottom) -->
			{#if debugMode && (sessionState === 'TRACKING' || sessionState === 'READY')}
				<div class="pointer-events-auto mx-4 mb-2 bg-gray-900/90 border border-red-900 rounded-lg p-3">
					<div class="font-mono text-xs text-gray-500 uppercase tracking-wider mb-2">Debug Conditions</div>
					<div class="grid grid-cols-2 sm:grid-cols-5 gap-2 font-mono text-sm">
						<!-- Near Floor -->
						<div class="flex items-center gap-2">
							<span class="{debugConditions.nearFloor ? 'text-green-500' : 'text-red-600'}">
								{debugConditions.nearFloor ? '✓' : '✗'}
							</span>
							<span class="text-gray-400">Near Floor</span>
						</div>

						<!-- Elbow Straight -->
						<div class="flex items-center gap-2">
							<span class="{debugConditions.elbowStraight ? 'text-green-500' : 'text-red-600'}">
								{debugConditions.elbowStraight ? '✓' : '✗'}
							</span>
							<span class="text-gray-400">Elbow &lt;20°</span>
						</div>

						<!-- Hips Hinged -->
						<div class="flex items-center gap-2">
							<span class="{debugConditions.hipsHinged ? 'text-green-500' : 'text-red-600'}">
								{debugConditions.hipsHinged ? '✓' : '✗'}
							</span>
							<span class="text-gray-400">Hips Hinged</span>
						</div>

						<!-- Moving Up -->
						<div class="flex items-center gap-2">
							<span class="{debugConditions.movingUp ? 'text-green-500' : 'text-red-600'}">
								{debugConditions.movingUp ? '✓' : '✗'}
							</span>
							<span class="text-gray-400">Moving Up</span>
						</div>

						<!-- Lockout -->
						<div class="flex items-center gap-2">
							<span class="{debugConditions.lockoutHold ? 'text-green-500' : 'text-red-600'}">
								{debugConditions.lockoutHold ? '✓' : '✗'}
							</span>
							<span class="text-gray-400">Lockout</span>
						</div>
					</div>

					<!-- Angle values -->
					<div class="flex gap-6 mt-2 pt-2 border-t border-gray-800 font-mono text-sm">
						<div class="text-gray-400">
							Elbow: <span class="text-red-800 font-bold">{debugConditions.elbowAngle}°</span>
						</div>
						<div class="text-gray-400">
							Hip: <span class="text-red-800 font-bold">{debugConditions.hipAngle}°</span>
						</div>
						<div class="text-gray-400">
							Vel: <span class="text-red-800 font-bold">{formatVelocity(metrics.currentVelocity)} m/s</span>
						</div>
					</div>
				</div>
			{/if}

			<!-- Control panel -->
			<div class="p-6 pb-safe bg-gradient-to-t from-black/80 to-transparent flex flex-col items-center gap-4 pointer-events-auto">
				{#if sessionState === 'IDLE'}
					<button
						class="px-8 py-4 bg-red-900 hover:bg-red-800 active:scale-95 text-gray-200 font-mono text-lg font-semibold uppercase tracking-[2px] rounded-xl transition-all min-w-[200px]"
						on:click={startSession}
					>
						Start Session
					</button>
				{:else if sessionState === 'SET_COMPLETE'}
					<button
						class="px-8 py-4 bg-red-900 hover:bg-red-800 active:scale-95 text-gray-200 font-mono text-lg font-semibold uppercase tracking-[2px] rounded-xl transition-all min-w-[200px]"
						on:click={startSession}
					>
						New Set
					</button>
					<div class="flex gap-3">
						<button
							class="px-4 py-2 bg-transparent border border-gray-700 hover:border-gray-500 text-gray-500 hover:text-gray-300 font-mono rounded-lg transition-all"
							on:click={exportCSV}
						>
							Export CSV
						</button>
						<button
							class="px-4 py-2 bg-transparent border border-gray-700 hover:border-gray-500 text-gray-500 hover:text-gray-300 font-mono rounded-lg transition-all"
							on:click={resetSession}
						>
							End Session
						</button>
					</div>
				{:else if sessionState === 'READY' && stateMachine?.isBellStatic()}
					<button
						class="px-4 py-2 bg-transparent border border-gray-700 hover:border-gray-500 text-gray-500 hover:text-gray-300 font-mono rounded-lg transition-all"
						on:click={recalibrate}
					>
						Recalibrate
					</button>
				{/if}
			</div>
		</div>
	{/if}

	<!-- Settings modal -->
	{#if showSettings}
		<!-- svelte-ignore a11y_interactive_supports_focus -->
		<div
			class="fixed inset-0 bg-black/90 flex items-center justify-center z-50"
			role="dialog"
			aria-modal="true"
			aria-label="Settings"
			on:click={() => showSettings = false}
			on:keydown={(e) => e.key === 'Escape' && (showSettings = false)}
		>
			<!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
			<div
				class="bg-gray-900 border border-gray-800 rounded-xl p-6 max-w-[400px] w-[90%]"
				role="document"
				on:click|stopPropagation
				on:keydown|stopPropagation
			>
				<h2 class="text-xl font-semibold text-gray-200 mb-6">Settings</h2>

				<div class="mb-4">
					<label class="block text-sm text-gray-500 mb-1" for="bellMass">Kettlebell Mass (kg)</label>
					<input
						id="bellMass"
						type="number"
						class="w-full bg-gray-800 border border-gray-700 focus:border-red-800 rounded-lg px-3 py-2 text-gray-200 outline-none transition-colors"
						value={bellMassKg}
						min="4"
						max="48"
						step="2"
						on:change={(e) => updateBellMass(parseInt(e.currentTarget.value))}
					/>
				</div>

				<div class="mb-4">
					<label class="block text-sm text-gray-500 mb-1" for="userHeight">Your Height (cm)</label>
					<input
						id="userHeight"
						type="number"
						class="w-full bg-gray-800 border border-gray-700 focus:border-red-800 rounded-lg px-3 py-2 text-gray-200 outline-none transition-colors"
						bind:value={userHeightCm}
						min="120"
						max="220"
					/>
				</div>

				<div class="mb-4">
					<div class="flex items-center justify-between">
						<span class="text-sm text-gray-500" id="trail-label">Show Bell Trail</span>
						<button
							class="relative w-12 h-6 rounded-full transition-colors {showTrail ? 'bg-red-900' : 'bg-gray-700'}"
							aria-labelledby="trail-label"
							aria-pressed={showTrail}
							on:click={() => showTrail = !showTrail}
						>
							<span
								class="absolute top-1 left-1 w-4 h-4 bg-gray-200 rounded-full transition-transform {showTrail ? 'translate-x-6' : ''}"
							></span>
						</button>
					</div>
				</div>

				<div class="mb-4">
					<div class="flex items-center justify-between">
						<span class="text-sm text-gray-500" id="debug-label">Debug Mode</span>
						<button
							class="relative w-12 h-6 rounded-full transition-colors {debugMode ? 'bg-red-900' : 'bg-gray-700'}"
							aria-labelledby="debug-label"
							aria-pressed={debugMode}
							on:click={() => debugMode = !debugMode}
						>
							<span
								class="absolute top-1 left-1 w-4 h-4 bg-gray-200 rounded-full transition-transform {debugMode ? 'translate-x-6' : ''}"
							></span>
						</button>
					</div>
				</div>

				<div class="mt-6">
					<button
						class="w-full px-6 py-3 bg-red-900 hover:bg-red-800 text-gray-200 font-mono uppercase tracking-wider rounded-lg transition-colors"
						on:click={() => showSettings = false}
					>
						Done
					</button>
				</div>
			</div>
		</div>
	{/if}
</div>

<style>
	/* Safe area utilities */
	.pt-safe {
		padding-top: env(safe-area-inset-top, 0);
	}
	.pb-safe {
		padding-bottom: env(safe-area-inset-bottom, 0);
	}
</style>
