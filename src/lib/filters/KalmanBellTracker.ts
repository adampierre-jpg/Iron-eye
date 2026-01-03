/**
 * KalmanBellTracker - Kalman filter for smoothing bell position and velocity
 *
 * Provides:
 * - Smoothed position (x, y) from noisy detections
 * - Estimated velocity from position changes
 * - Automatic fallback to wrist position when bell detection fails
 * - Confidence-weighted measurement updates
 */

export interface TrackedBell {
	x: number;           // Smoothed X position (normalized)
	y: number;           // Smoothed Y position (normalized)
	velocityX: number;   // Estimated X velocity (normalized/sec)
	velocityY: number;   // Estimated Y velocity (normalized/sec, positive = downward)
	confidence: number;  // Tracking confidence 0-1
	isFromWrist: boolean; // True if using wrist fallback
}

interface KalmanState {
	x: number;    // position
	vx: number;   // velocity
}

/**
 * Simple 1D Kalman filter for position/velocity tracking
 */
class Kalman1D {
	// State [position, velocity]
	private x: number = 0;
	private v: number = 0;

	// State covariance
	private p_x: number = 1;
	private p_v: number = 1;
	private p_xv: number = 0;

	// Process noise
	private q_x: number;
	private q_v: number;

	// Measurement noise
	private r: number;

	constructor(processNoise: number = 0.01, measurementNoise: number = 0.1) {
		this.q_x = processNoise;
		this.q_v = processNoise * 4; // Velocity has more uncertainty
		this.r = measurementNoise;
	}

	/**
	 * Initialize state
	 */
	init(position: number, velocity: number = 0): void {
		this.x = position;
		this.v = velocity;
		this.p_x = 1;
		this.p_v = 1;
		this.p_xv = 0;
	}

	/**
	 * Predict step - advance state by dt
	 */
	predict(dt: number): void {
		// State prediction: x = x + v*dt
		this.x += this.v * dt;

		// Covariance prediction
		const p_x_new = this.p_x + 2 * dt * this.p_xv + dt * dt * this.p_v + this.q_x;
		const p_v_new = this.p_v + this.q_v;
		const p_xv_new = this.p_xv + dt * this.p_v;

		this.p_x = p_x_new;
		this.p_v = p_v_new;
		this.p_xv = p_xv_new;
	}

	/**
	 * Update step - incorporate measurement
	 */
	update(measurement: number, measurementNoise?: number): void {
		const r = measurementNoise ?? this.r;

		// Innovation
		const y = measurement - this.x;

		// Innovation covariance
		const s = this.p_x + r;

		// Kalman gains
		const k_x = this.p_x / s;
		const k_v = this.p_xv / s;

		// State update
		this.x += k_x * y;
		this.v += k_v * y;

		// Covariance update
		this.p_x = (1 - k_x) * this.p_x;
		this.p_v = this.p_v - k_v * this.p_xv;
		this.p_xv = (1 - k_x) * this.p_xv;
	}

	/**
	 * Get current state
	 */
	getState(): KalmanState {
		return { x: this.x, vx: this.v };
	}

	/**
	 * Get position
	 */
	getPosition(): number {
		return this.x;
	}

	/**
	 * Get velocity
	 */
	getVelocity(): number {
		return this.v;
	}

	/**
	 * Set measurement noise dynamically
	 */
	setMeasurementNoise(r: number): void {
		this.r = r;
	}
}

export class KalmanBellTracker {
	private filterX: Kalman1D;
	private filterY: Kalman1D;

	private lastUpdateTime: number = 0;
	private isInitialized: boolean = false;
	private confidence: number = 0;

	// Fallback tracking
	private consecutiveMisses: number = 0;
	private maxMisses: number = 5;
	private isUsingWristFallback: boolean = false;

	// Trail history for visualization
	private positionHistory: Array<{ x: number; y: number; time: number }> = [];
	private maxHistoryLength: number = 30;

	constructor(processNoise: number = 0.005, measurementNoise: number = 0.02) {
		this.filterX = new Kalman1D(processNoise, measurementNoise);
		this.filterY = new Kalman1D(processNoise, measurementNoise);
	}

	/**
	 * Initialize tracker with starting position
	 */
	init(x: number, y: number): void {
		this.filterX.init(x, 0);
		this.filterY.init(y, 0);
		this.lastUpdateTime = performance.now();
		this.isInitialized = true;
		this.confidence = 1.0;
		this.consecutiveMisses = 0;
		this.isUsingWristFallback = false;
		this.positionHistory = [{ x, y, time: this.lastUpdateTime }];
	}

	/**
	 * Update tracker with new bell detection
	 */
	updateWithDetection(
		bellX: number,
		bellY: number,
		detectionConfidence: number,
		timestamp?: number
	): TrackedBell {
		const now = timestamp ?? performance.now();
		const dt = this.isInitialized ? (now - this.lastUpdateTime) / 1000 : 0;

		if (!this.isInitialized) {
			this.init(bellX, bellY);
			return this.getTracked();
		}

		// Predict
		if (dt > 0 && dt < 1) {
			this.filterX.predict(dt);
			this.filterY.predict(dt);
		}

		// Update with detection
		// Higher confidence = lower measurement noise
		const measurementNoise = 0.01 + (1 - detectionConfidence) * 0.1;

		this.filterX.update(bellX, measurementNoise);
		this.filterY.update(bellY, measurementNoise);

		this.lastUpdateTime = now;
		this.consecutiveMisses = 0;
		this.isUsingWristFallback = false;
		this.confidence = Math.min(1, this.confidence + 0.1);

		// Store history
		this.addToHistory(this.filterX.getPosition(), this.filterY.getPosition(), now);

		return this.getTracked();
	}

	/**
	 * Update tracker with wrist position (fallback)
	 */
	updateWithWrist(
		wristX: number,
		wristY: number,
		timestamp?: number
	): TrackedBell {
		const now = timestamp ?? performance.now();
		const dt = this.isInitialized ? (now - this.lastUpdateTime) / 1000 : 0;

		if (!this.isInitialized) {
			this.init(wristX, wristY);
			this.isUsingWristFallback = true;
			return this.getTracked();
		}

		// Predict
		if (dt > 0 && dt < 1) {
			this.filterX.predict(dt);
			this.filterY.predict(dt);
		}

		// Update with wrist (higher noise)
		this.filterX.update(wristX, 0.15);
		this.filterY.update(wristY, 0.15);

		this.lastUpdateTime = now;
		this.consecutiveMisses++;
		this.isUsingWristFallback = true;
		this.confidence = Math.max(0.3, this.confidence - 0.05);

		this.addToHistory(this.filterX.getPosition(), this.filterY.getPosition(), now);

		return this.getTracked();
	}

	/**
	 * Update with no detection - predict only
	 */
	updateWithMiss(timestamp?: number): TrackedBell {
		const now = timestamp ?? performance.now();
		const dt = this.isInitialized ? (now - this.lastUpdateTime) / 1000 : 0;

		if (!this.isInitialized) {
			return {
				x: 0.5,
				y: 0.5,
				velocityX: 0,
				velocityY: 0,
				confidence: 0,
				isFromWrist: false
			};
		}

		// Predict only
		if (dt > 0 && dt < 1) {
			this.filterX.predict(dt);
			this.filterY.predict(dt);
		}

		this.lastUpdateTime = now;
		this.consecutiveMisses++;
		this.confidence = Math.max(0.1, this.confidence - 0.1);

		return this.getTracked();
	}

	/**
	 * Smart update - uses bell if valid, falls back to wrist
	 */
	update(
		bellX: number | null,
		bellY: number | null,
		bellConfidence: number,
		wristX: number,
		wristY: number,
		timestamp?: number
	): TrackedBell {
		const bellValid = bellX !== null && bellY !== null && bellConfidence > 0.3;

		if (bellValid) {
			return this.updateWithDetection(bellX!, bellY!, bellConfidence, timestamp);
		} else if (this.consecutiveMisses < this.maxMisses) {
			return this.updateWithWrist(wristX, wristY, timestamp);
		} else {
			return this.updateWithMiss(timestamp);
		}
	}

	/**
	 * Add position to history for trail
	 */
	private addToHistory(x: number, y: number, time: number): void {
		this.positionHistory.push({ x, y, time });
		if (this.positionHistory.length > this.maxHistoryLength) {
			this.positionHistory.shift();
		}
	}

	/**
	 * Get current tracked state
	 */
	getTracked(): TrackedBell {
		if (!this.isInitialized) {
			return {
				x: 0.5,
				y: 0.5,
				velocityX: 0,
				velocityY: 0,
				confidence: 0,
				isFromWrist: false
			};
		}

		return {
			x: this.filterX.getPosition(),
			y: this.filterY.getPosition(),
			velocityX: this.filterX.getVelocity(),
			velocityY: this.filterY.getVelocity(),
			confidence: this.confidence,
			isFromWrist: this.isUsingWristFallback
		};
	}

	/**
	 * Get position history for trail visualization
	 */
	getTrail(): Array<{ x: number; y: number; age: number }> {
		const now = performance.now();
		return this.positionHistory.map((p) => ({
			x: p.x,
			y: p.y,
			age: (now - p.time) / 1000 // Age in seconds
		}));
	}

	/**
	 * Get velocity in m/s (requires pixels-to-meters conversion factor)
	 */
	getVelocityMps(metersPerNorm: number): { vx: number; vy: number } {
		return {
			vx: this.filterX.getVelocity() * metersPerNorm,
			vy: this.filterY.getVelocity() * metersPerNorm
		};
	}

	/**
	 * Check if using wrist fallback
	 */
	isWristFallback(): boolean {
		return this.isUsingWristFallback;
	}

	/**
	 * Check if tracker has valid state
	 */
	isValid(): boolean {
		return this.isInitialized && this.confidence > 0.2;
	}

	/**
	 * Get tracking confidence
	 */
	getConfidence(): number {
		return this.confidence;
	}

	/**
	 * Reset tracker
	 */
	reset(): void {
		this.isInitialized = false;
		this.confidence = 0;
		this.consecutiveMisses = 0;
		this.isUsingWristFallback = false;
		this.positionHistory = [];
	}

	/**
	 * Clear trail history
	 */
	clearTrail(): void {
		this.positionHistory = [];
	}
}
