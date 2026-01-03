/**
 * SnatchStateMachine - Kettlebell Snatch Phase Detection
 *
 * Phases in order:
 * IDLE → FOUNDATIONAL_START → HIKE_PASS → ACCELERATION → PUNCH_THROUGH → LOCKOUT → DROP → BACKSWING → REDIRECT → (repeat from HIKE_PASS)
 *
 * Physics:
 * - Concentric phases: HIKE_PASS → ACCELERATION → PUNCH_THROUGH → LOCKOUT
 * - Eccentric phases: DROP → BACKSWING → REDIRECT
 */

export type SnatchPhase =
	| 'IDLE'
	| 'FOUNDATIONAL_START'
	| 'HIKE_PASS'
	| 'ACCELERATION'
	| 'PUNCH_THROUGH'
	| 'LOCKOUT'
	| 'DROP'
	| 'BACKSWING'
	| 'REDIRECT';

export interface PoseData {
	// Normalized landmarks (0-1 range)
	wristY: number;
	wristX: number;
	shoulderY: number;
	shoulderX: number;
	hipY: number;
	hipX: number;
	ankleY: number;
	elbowY: number;
	elbowX: number;
	noseY: number;
	// Derived
	torsoAngle: number; // degrees from vertical
	armAngle: number;   // degrees from vertical
}

export interface BellData {
	y: number;          // normalized Y (0=top, 1=bottom)
	x: number;          // normalized X
	velocityY: number;  // m/s (negative = upward)
	confidence: number; // 0-1
	isFromWrist: boolean;
}

export interface PhaseTransition {
	from: SnatchPhase;
	to: SnatchPhase;
	timestamp: number;
}

export interface SnatchMetrics {
	phase: SnatchPhase;
	repCount: number;
	currentVelocity: number;      // m/s
	peakVelocity: number;         // m/s for current rep
	averagePower: number;         // watts
	peakPower: number;            // watts
	workDone: number;             // joules
	isConcentric: boolean;
	bellDetectionEnabled: boolean;
}

interface PhaseThresholds {
	// Heights relative to calibrated range (0=floor, 1=overhead)
	hikePassMinHeight: number;
	accelerationMinHeight: number;
	punchThroughMinHeight: number;
	lockoutMinHeight: number;
	// Velocity thresholds (m/s, negative = upward)
	accelerationMinVelocity: number;
	lockoutVelocityThreshold: number;
	dropVelocityThreshold: number;
	// Torso angle thresholds (degrees from vertical)
	hikePassTorsoAngle: number;
	// Timing
	staticTimeMs: number;
}

const DEFAULT_THRESHOLDS: PhaseThresholds = {
	hikePassMinHeight: 0.15,
	accelerationMinHeight: 0.35,
	punchThroughMinHeight: 0.65,
	lockoutMinHeight: 0.85,
	accelerationMinVelocity: -1.0,  // moving up at 1 m/s
	lockoutVelocityThreshold: -0.3, // slowing down near top
	dropVelocityThreshold: 0.5,     // moving down
	hikePassTorsoAngle: 30,         // forward hinge
	staticTimeMs: 500
};

export class SnatchStateMachine {
	private phase: SnatchPhase = 'IDLE';
	private repCount: number = 0;
	private phaseStartTime: number = 0;
	private lastTransitionTime: number = 0;

	// Velocity tracking
	private currentVelocity: number = 0;
	private peakVelocityThisRep: number = 0;
	private velocityHistory: number[] = [];

	// Power/work tracking (concentric only)
	private concentricStartTime: number = 0;
	private concentricWorkAccumulator: number = 0;
	private peakPowerThisRep: number = 0;
	private powerSamples: number[] = [];

	// Position tracking
	private lastBellY: number = 0;
	private lastBellTime: number = 0;
	private staticStartTime: number = 0;
	private isStatic: boolean = false;

	// Calibration reference
	private floorY: number = 1.0;  // normalized Y at floor
	private overheadY: number = 0.0;  // normalized Y overhead
	private metersPerNorm: number = 1.7;  // meters per normalized unit (calibrated height)

	// Configuration
	private bellMassKg: number = 16;
	private thresholds: PhaseThresholds = DEFAULT_THRESHOLDS;

	// Transition history for debugging
	private transitionHistory: PhaseTransition[] = [];

	constructor(bellMassKg: number = 16) {
		this.bellMassKg = bellMassKg;
	}

	/**
	 * Set calibration values from VideoCalibrationSystem
	 */
	setCalibration(floorY: number, overheadY: number, heightMeters: number): void {
		this.floorY = floorY;
		this.overheadY = overheadY;
		this.metersPerNorm = heightMeters / Math.abs(floorY - overheadY);
	}

	setBellMass(massKg: number): void {
		this.bellMassKg = massKg;
	}

	/**
	 * Convert normalized Y to height ratio (0=floor, 1=overhead)
	 */
	private normToHeightRatio(normY: number): number {
		const range = this.floorY - this.overheadY;
		if (Math.abs(range) < 0.01) return 0;
		return (this.floorY - normY) / range;
	}

	/**
	 * Calculate instantaneous power (watts)
	 * P = F * v = m * g * v (for vertical lift)
	 */
	private calculatePower(velocityMps: number): number {
		const g = 9.81;
		// Only count upward motion (negative velocity in our coord system)
		const upwardVelocity = Math.max(0, -velocityMps);
		return this.bellMassKg * g * upwardVelocity;
	}

	/**
	 * Check if bell is static (not moving)
	 */
	private checkStatic(bellY: number, timestamp: number): boolean {
		const deltaY = Math.abs(bellY - this.lastBellY);
		const threshold = 0.02; // normalized units

		if (deltaY < threshold) {
			if (this.staticStartTime === 0) {
				this.staticStartTime = timestamp;
			}
			return (timestamp - this.staticStartTime) > this.thresholds.staticTimeMs;
		} else {
			this.staticStartTime = 0;
			return false;
		}
	}

	/**
	 * Main update function - call every frame with pose and bell data
	 */
	update(pose: PoseData, bell: BellData, timestamp: number): SnatchMetrics {
		// Calculate velocity from bell position change
		const deltaTime = (timestamp - this.lastBellTime) / 1000; // seconds
		if (deltaTime > 0 && deltaTime < 0.5) { // sanity check
			const deltaY = bell.y - this.lastBellY;
			const velocityNorm = deltaY / deltaTime;
			this.currentVelocity = velocityNorm * this.metersPerNorm;
			this.velocityHistory.push(this.currentVelocity);
			if (this.velocityHistory.length > 10) this.velocityHistory.shift();
		}

		// Update static detection
		this.isStatic = this.checkStatic(bell.y, timestamp);

		// Store for next frame
		this.lastBellY = bell.y;
		this.lastBellTime = timestamp;

		// Get height ratio
		const heightRatio = this.normToHeightRatio(bell.y);

		// Phase-specific update logic
		const previousPhase = this.phase;
		this.updatePhase(pose, bell, heightRatio, timestamp);

		// Track transitions
		if (this.phase !== previousPhase) {
			this.transitionHistory.push({
				from: previousPhase,
				to: this.phase,
				timestamp
			});
			this.lastTransitionTime = timestamp;
			this.phaseStartTime = timestamp;
		}

		// Update power/work during concentric phases
		if (this.isConcentric()) {
			const power = this.calculatePower(this.currentVelocity);
			this.powerSamples.push(power);
			this.peakPowerThisRep = Math.max(this.peakPowerThisRep, power);

			// Accumulate work (W = P * dt)
			if (deltaTime > 0 && deltaTime < 0.5) {
				this.concentricWorkAccumulator += power * deltaTime;
			}

			// Track peak velocity (most negative = fastest upward)
			if (this.currentVelocity < this.peakVelocityThisRep) {
				this.peakVelocityThisRep = this.currentVelocity;
			}
		}

		return this.getMetrics();
	}

	/**
	 * Core phase transition logic
	 */
	private updatePhase(pose: PoseData, bell: BellData, heightRatio: number, timestamp: number): void {
		const velocity = this.currentVelocity;
		const timeInPhase = timestamp - this.phaseStartTime;

		switch (this.phase) {
			case 'IDLE':
				// Wait for session start - handled externally
				// Transition to FOUNDATIONAL_START when calibrated
				break;

			case 'FOUNDATIONAL_START':
				// Bell is on ground, waiting to start
				// Transition when bell lifts significantly
				if (heightRatio > this.thresholds.hikePassMinHeight && velocity < -0.3) {
					this.transitionTo('HIKE_PASS', timestamp);
				}
				break;

			case 'HIKE_PASS':
				// Bell passing between legs, torso hinged forward
				// Transition to acceleration when height increases and torso opens
				if (heightRatio > this.thresholds.accelerationMinHeight &&
					velocity < this.thresholds.accelerationMinVelocity) {
					this.transitionTo('ACCELERATION', timestamp);
				}
				// Fallback: if we're high enough, transition anyway
				if (heightRatio > this.thresholds.punchThroughMinHeight) {
					this.transitionTo('ACCELERATION', timestamp);
				}
				break;

			case 'ACCELERATION':
				// Explosive hip extension, bell accelerating upward
				// Transition to punch-through when elbow starts to bend
				if (heightRatio > this.thresholds.punchThroughMinHeight) {
					this.transitionTo('PUNCH_THROUGH', timestamp);
				}
				break;

			case 'PUNCH_THROUGH':
				// Hand punching through the handle, flipping the bell
				// Transition to lockout when arm is overhead and velocity slows
				if (heightRatio > this.thresholds.lockoutMinHeight &&
					velocity > this.thresholds.lockoutVelocityThreshold) {
					this.transitionTo('LOCKOUT', timestamp);
				}
				break;

			case 'LOCKOUT':
				// Full overhead lockout
				// Transition to drop when bell starts descending
				if (velocity > this.thresholds.dropVelocityThreshold) {
					this.repCount++;
					this.transitionTo('DROP', timestamp);
				}
				// Timeout protection
				if (timeInPhase > 2000) {
					this.repCount++;
					this.transitionTo('DROP', timestamp);
				}
				break;

			case 'DROP':
				// Bell falling from lockout
				// Transition to backswing when passing shoulder height
				if (heightRatio < this.thresholds.punchThroughMinHeight) {
					this.transitionTo('BACKSWING', timestamp);
				}
				break;

			case 'BACKSWING':
				// Bell swinging behind, preparing for next rep
				// Transition to redirect at bottom of swing
				if (heightRatio < this.thresholds.accelerationMinHeight) {
					this.transitionTo('REDIRECT', timestamp);
				}
				break;

			case 'REDIRECT':
				// Redirecting bell for next rep
				// Transition to hike pass when bell starts moving forward/up
				if (velocity < -0.3 && heightRatio > this.thresholds.hikePassMinHeight) {
					// Reset rep metrics
					this.peakVelocityThisRep = 0;
					this.peakPowerThisRep = 0;
					this.powerSamples = [];
					this.concentricWorkAccumulator = 0;
					this.transitionTo('HIKE_PASS', timestamp);
				}
				// If bell comes to rest, return to foundational start
				if (this.isStatic && heightRatio < this.thresholds.hikePassMinHeight) {
					this.transitionTo('FOUNDATIONAL_START', timestamp);
				}
				break;
		}
	}

	private transitionTo(newPhase: SnatchPhase, timestamp: number): void {
		// Handle concentric start
		if (this.isConcentricPhase(newPhase) && !this.isConcentricPhase(this.phase)) {
			this.concentricStartTime = timestamp;
			this.peakVelocityThisRep = 0;
			this.peakPowerThisRep = 0;
			this.powerSamples = [];
			this.concentricWorkAccumulator = 0;
		}
		this.phase = newPhase;
	}

	private isConcentricPhase(phase: SnatchPhase): boolean {
		return ['HIKE_PASS', 'ACCELERATION', 'PUNCH_THROUGH', 'LOCKOUT'].includes(phase);
	}

	isConcentric(): boolean {
		return this.isConcentricPhase(this.phase);
	}

	/**
	 * Should bell detection be active?
	 * On in FOUNDATIONAL_START, off in REDIRECT for battery savings
	 */
	shouldDetectBell(): boolean {
		return this.phase !== 'REDIRECT' && this.phase !== 'IDLE';
	}

	/**
	 * Start a new session - transition from IDLE
	 */
	startSession(): void {
		this.phase = 'FOUNDATIONAL_START';
		this.phaseStartTime = Date.now();
		this.repCount = 0;
		this.resetMetrics();
	}

	/**
	 * End session - return to IDLE
	 */
	endSession(): void {
		this.phase = 'IDLE';
	}

	/**
	 * Reset all metrics
	 */
	resetMetrics(): void {
		this.peakVelocityThisRep = 0;
		this.peakPowerThisRep = 0;
		this.powerSamples = [];
		this.concentricWorkAccumulator = 0;
		this.velocityHistory = [];
		this.transitionHistory = [];
	}

	/**
	 * Check if bell is currently static on ground
	 */
	isBellStatic(): boolean {
		return this.isStatic;
	}

	/**
	 * Get current metrics
	 */
	getMetrics(): SnatchMetrics {
		const avgPower = this.powerSamples.length > 0
			? this.powerSamples.reduce((a, b) => a + b, 0) / this.powerSamples.length
			: 0;

		return {
			phase: this.phase,
			repCount: this.repCount,
			currentVelocity: Math.abs(this.currentVelocity),
			peakVelocity: Math.abs(this.peakVelocityThisRep),
			averagePower: avgPower,
			peakPower: this.peakPowerThisRep,
			workDone: this.concentricWorkAccumulator,
			isConcentric: this.isConcentric(),
			bellDetectionEnabled: this.shouldDetectBell()
		};
	}

	getPhase(): SnatchPhase {
		return this.phase;
	}

	getRepCount(): number {
		return this.repCount;
	}

	getTransitionHistory(): PhaseTransition[] {
		return [...this.transitionHistory];
	}
}
